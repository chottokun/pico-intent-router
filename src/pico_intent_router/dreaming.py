import copy
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .embedder import PicoIntentEmbedder, ResidualBottleneckAdapter
from .eval_utils import evaluate_router
from .router import PhysicalAIRouter


@dataclass
class DreamingConfig:
    seed: int = 42
    neg_dedup_cosine_threshold: float = 0.92
    neg_bank_max_cap: int = 120
    epochs: int = 45
    lr: float = 3e-3
    tau_infonce: float = 0.12
    neg_class_weight: float = 0.85
    margin_weight: float = 0.0
    margin_threshold: float = 0.25
    self_kd_weight: float = 0.50
    l2sp_weight: float = 0.01
    use_adapter: bool = False
    adapter_rank: int = 32


def compress_negative_bank(
    embedder: PicoIntentEmbedder,
    existing_negs: List[str],
    new_negs: List[str],
    sim_threshold: float = 0.92,
    max_cap: int = 120,
) -> Tuple[List[str], int, int]:
    """Deduplicate redundant negatives by cosine similarity and cap total bank size."""
    bank = list(existing_negs)
    vecs = embedder.encode_numpy(bank) if bank else np.zeros((0, 1024), dtype=np.float32)
    added = deduped = 0
    for txt in new_negs:
        if txt in bank:
            deduped += 1
            continue
        v = embedder.encode_numpy([txt])[0]
        if len(vecs) > 0 and float((vecs @ v).max()) >= sim_threshold:
            deduped += 1
            continue
        bank.append(txt)
        vecs = np.vstack([vecs, v[None, :]]) if len(vecs) > 0 else v[None, :]
        added += 1
    if len(bank) > max_cap:
        bank = bank[-max_cap:]
    return bank, added, deduped


def auto_calibrate_tau_abs(
    embedder: PicoIntentEmbedder,
    skills: List[dict],
    neg_examples: List[str],
    val_dataset: List[dict],
    deictic_patterns: List[str],
    multi_intent_patterns: List[str],
    wb: float = 0.50,
    tau_margin: float = 0.05,
    neg_margin: float = -0.02,
    candidates: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40),
) -> float:
    """Safety-weighted automatic threshold calibration after model/index update."""
    best_tau = candidates[0]
    best_score = -1e9
    for tau in candidates:
        rtr = PhysicalAIRouter(
            embedder=embedder,
            skills=skills,
            neg_examples=neg_examples,
            deictic_patterns=deictic_patterns,
            multi_intent_patterns=multi_intent_patterns,
            wb=wb,
            tau_abs=tau,
            tau_margin=tau_margin,
            neg_margin=neg_margin,
        )
        res = evaluate_router(rtr, val_dataset)
        score = float(res["overall"]) - 0.8 * float(res["fp_rate"])
        if score > best_score:
            best_score = score
            best_tau = tau
    return best_tau


def contrastive_boundary_finetune(
    base_embedder: PicoIntentEmbedder,
    skills: List[dict],
    neg_examples: List[str],
    cfg: DreamingConfig,
) -> Tuple[PicoIntentEmbedder, float]:
    """Contrastive boundary fine-tuning with L2-SP and Functional Self-Distillation Anchor (SelfKD)."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    t0 = time.perf_counter()

    pos_items = [
        (txt, idx)
        for idx, s in enumerate(skills)
        for txt in [s["description_ja"]] + s["examples_ja"]
    ]
    all_pos_texts = list({t for t, _ in pos_items})

    # Precompute frozen anchor embeddings f_0(x) for Functional Self-Distillation
    base_embedder.model.eval()
    with torch.no_grad():
        ref_embs = {t: base_embedder.encode_tensor(t).detach() for t in all_pos_texts}

    if cfg.use_adapter:
        base_copy = copy.deepcopy(base_embedder.model)
        adapted_model = ResidualBottleneckAdapter(base_copy, rank=cfg.adapter_rank)
        new_embedder = PicoIntentEmbedder(
            model=adapted_model,
            sp_processor=base_embedder.sp,
            maxlen=base_embedder.maxlen,
            strip_spaces=base_embedder.strip_spaces,
        )
        params = [p for p in adapted_model.parameters() if p.requires_grad]
        w0 = None
    else:
        model_copy = copy.deepcopy(base_embedder.model)
        new_embedder = PicoIntentEmbedder(
            model=model_copy,
            sp_processor=base_embedder.sp,
            maxlen=base_embedder.maxlen,
            strip_spaces=base_embedder.strip_spaces,
        )
        params = list(model_copy.parameters())
        w0 = [p.detach().clone() for p in params]

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-2)
    class_weights = torch.ones(len(skills) + 1)
    class_weights[-1] = cfg.neg_class_weight

    new_embedder.model.train()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        proto_vecs = []
        for s in skills:
            cands = [s["description_ja"]] + random.sample(
                s["examples_ja"], min(4, len(s["examples_ja"]))
            )
            embs = torch.stack([new_embedder.encode_tensor(c) for c in cands])
            proto_vecs.append(F.normalize(embs.mean(dim=0), dim=-1))

        neg_sample = random.sample(neg_examples, min(12, len(neg_examples)))
        neg_proto = F.normalize(
            torch.stack([new_embedder.encode_tensor(c) for c in neg_sample]).mean(dim=0),
            dim=-1,
        )
        P_all = torch.stack(proto_vecs + [neg_proto])

        batch_pos = random.sample(pos_items, min(64, len(pos_items)))
        batch_neg = random.sample(neg_examples, min(24, len(neg_examples)))
        Q = torch.stack(
            [new_embedder.encode_tensor(t) for t in [t for t, _ in batch_pos] + batch_neg]
        )
        y_all = torch.tensor(
            [y for _, y in batch_pos] + [len(skills)] * len(batch_neg), dtype=torch.long
        )

        loss = F.cross_entropy((Q @ P_all.T) / cfg.tau_infonce, y_all, weight=class_weights)

        if cfg.margin_weight > 0.0:
            q_neg = Q[len(batch_pos) :]
            loss_margin = F.relu(
                (q_neg @ P_all[: len(skills)].T).max(dim=1).values - cfg.margin_threshold
            ).mean()
            loss = loss + cfg.margin_weight * loss_margin

        if cfg.l2sp_weight > 0.0 and w0 is not None:
            l2sp = sum(((p - p0) ** 2).sum() for p, p0 in zip(params, w0))
            loss = loss + cfg.l2sp_weight * l2sp

        if cfg.self_kd_weight > 0.0:
            q_pos = Q[: len(batch_pos)]
            r_pos = torch.stack([ref_embs[t] for t, _ in batch_pos])
            loss_kd = (1.0 - (q_pos * r_pos).sum(dim=-1)).mean()
            loss = loss + cfg.self_kd_weight * loss_kd

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    new_embedder.model.eval()
    return new_embedder, time.perf_counter() - t0


class NightlyDreamingCompiler:
    """Decoupled 2-Transaction (Tx-1 Index/NegBank, Tx-2 Weights) safe self-learning compiler."""

    def __init__(
        self,
        router: PhysicalAIRouter,
        regression_dataset: List[dict],
        cfg: Optional[DreamingConfig] = None,
        canary_dataset: Optional[List[dict]] = None,
    ):
        self.router = router
        self.regression_dataset = regression_dataset
        self.canary_dataset = canary_dataset
        self.cfg = cfg or DreamingConfig()
        self.generation = 0
        base_reg = evaluate_router(self.router, self.regression_dataset)
        self.best_reg_fp = int(base_reg["fp"])
        self.best_reg_overall = float(base_reg["overall"])
        if self.canary_dataset is not None:
            base_canary = evaluate_router(self.router, self.canary_dataset)
            self.best_canary_fp: Optional[int] = int(base_canary["fp"])
        else:
            self.best_canary_fp = None

    def run_cycle(
        self,
        day_logs: List[Tuple[str, str, str, List[str]]],
        new_skill: Optional[dict] = None,
        run_weight_ft: bool = False,
        allow_overall_slack: float = 0.02,
    ) -> Dict[str, object]:
        """Execute one nightly Dreaming cycle with decoupled Tx-1 / Tx-2 promotion gates.

        Each entry in day_logs is: (utterance, target_action, feedback_type, teacher_synthesized_list)
        """
        cand_skills = copy.deepcopy(self.router.skills)
        if new_skill is not None:
            cand_skills.append(copy.deepcopy(new_skill))
        s_map = {s["skill_id"]: s for s in cand_skills}

        pos_added = skipped = 0
        new_negs_raw: List[str] = []
        for txt, action, feedback, syns in day_logs:
            if any(r.search(txt) for r in self.router.deictic_res) or any(
                r.search(txt) for r in self.router.multi_res
            ):
                skipped += 1
                continue
            if feedback == "oos_or_cancelled" or action == "escalate_system2":
                new_negs_raw.append(txt)
                new_negs_raw.extend(syns)
            else:
                for t in [txt] + syns:
                    if t not in s_map[action]["examples_ja"]:
                        s_map[action]["examples_ja"].append(t)
                        pos_added += 1

        cand_negs, neg_added, neg_dedup = compress_negative_bank(
            self.router.embedder,
            self.router.neg_examples,
            new_negs_raw,
            sim_threshold=self.cfg.neg_dedup_cosine_threshold,
            max_cap=self.cfg.neg_bank_max_cap,
        )

        # --- Tx-1: Index / Skill / NegBank Update (Weights Frozen) ---
        tx1_tau = auto_calibrate_tau_abs(
            self.router.embedder,
            cand_skills,
            cand_negs,
            self.regression_dataset,
            self.router.deictic_patterns,
            self.router.multi_intent_patterns,
            wb=self.router.wb,
            tau_margin=self.router.tau_margin,
            neg_margin=self.router.neg_margin,
        )
        tx1_router = PhysicalAIRouter(
            embedder=self.router.embedder,
            skills=cand_skills,
            neg_examples=cand_negs,
            deictic_patterns=self.router.deictic_patterns,
            multi_intent_patterns=self.router.multi_intent_patterns,
            wb=self.router.wb,
            tau_abs=tx1_tau,
            tau_margin=self.router.tau_margin,
            neg_margin=self.router.neg_margin,
        )
        tx1_reg = evaluate_router(tx1_router, self.regression_dataset)
        tx1_pass = (int(tx1_reg["fp"]) <= self.best_reg_fp) and (
            float(tx1_reg["overall"]) >= self.best_reg_overall - allow_overall_slack
        )

        tx1_canary = None
        if self.canary_dataset is not None and self.best_canary_fp is not None:
            tx1_canary = evaluate_router(tx1_router, self.canary_dataset)
            if int(tx1_canary["fp"]) > self.best_canary_fp:
                tx1_pass = False

        report: Dict[str, object] = {
            "pos_added": pos_added,
            "neg_added": neg_added,
            "neg_dedup": neg_dedup,
            "skipped": skipped,
            "tx1_status": "PROMOTED" if tx1_pass else "ROLLBACK",
            "tx1_reg": tx1_reg,
            "tx2_status": "SKIPPED",
        }
        if tx1_canary is not None:
            report["tx1_canary"] = tx1_canary

        if not tx1_pass:
            report["generation"] = self.generation
            return report

        self.router = tx1_router
        self.generation += 1
        if int(tx1_reg["fp"]) < self.best_reg_fp or (
            int(tx1_reg["fp"]) == self.best_reg_fp
            and float(tx1_reg["overall"]) > self.best_reg_overall
        ):
            self.best_reg_fp = int(tx1_reg["fp"])
            self.best_reg_overall = float(tx1_reg["overall"])
        if tx1_canary is not None and self.best_canary_fp is not None:
            self.best_canary_fp = min(self.best_canary_fp, int(tx1_canary["fp"]))

        # --- Tx-2: Optional Continual Weight Fine-Tuning with L2-SP + SelfKD Anchor ---
        if run_weight_ft:
            ft_emb, ft_sec = contrastive_boundary_finetune(
                self.router.embedder, self.router.skills, self.router.neg_examples, self.cfg
            )
            tx2_tau = auto_calibrate_tau_abs(
                ft_emb,
                self.router.skills,
                self.router.neg_examples,
                self.regression_dataset,
                self.router.deictic_patterns,
                self.router.multi_intent_patterns,
                wb=self.router.wb,
                tau_margin=self.router.tau_margin,
                neg_margin=self.router.neg_margin,
            )
            tx2_router = PhysicalAIRouter(
                embedder=ft_emb,
                skills=self.router.skills,
                neg_examples=self.router.neg_examples,
                deictic_patterns=self.router.deictic_patterns,
                multi_intent_patterns=self.router.multi_intent_patterns,
                wb=self.router.wb,
                tau_abs=tx2_tau,
                tau_margin=self.router.tau_margin,
                neg_margin=self.router.neg_margin,
            )
            tx2_reg = evaluate_router(tx2_router, self.regression_dataset)
            tx2_pass = (int(tx2_reg["fp"]) <= self.best_reg_fp) and (
                float(tx2_reg["overall"]) >= self.best_reg_overall - allow_overall_slack
            )
            tx2_canary = None
            if self.canary_dataset is not None and self.best_canary_fp is not None:
                tx2_canary = evaluate_router(tx2_router, self.canary_dataset)
                if int(tx2_canary["fp"]) > self.best_canary_fp:
                    tx2_pass = False

            report["tx2_ft_sec"] = ft_sec
            report["tx2_reg"] = tx2_reg
            if tx2_canary is not None:
                report["tx2_canary"] = tx2_canary
            report["tx2_status"] = "PROMOTED" if tx2_pass else "ROLLBACK (Tx-1 kept)"
            if tx2_pass:
                self.router = tx2_router
                self.generation += 1
                if int(tx2_reg["fp"]) < self.best_reg_fp or (
                    int(tx2_reg["fp"]) == self.best_reg_fp
                    and float(tx2_reg["overall"]) > self.best_reg_overall
                ):
                    self.best_reg_fp = int(tx2_reg["fp"])
                    self.best_reg_overall = float(tx2_reg["overall"])
                if tx2_canary is not None and self.best_canary_fp is not None:
                    self.best_canary_fp = min(self.best_canary_fp, int(tx2_canary["fp"]))

        report["generation"] = self.generation
        return report
