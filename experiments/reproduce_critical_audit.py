"""Critical Peer-Review Follow-Up Experiments for Pico-Intent-Router.

Executes 5 rigorous audits to address potential reviewer objections:
1. Missing Baselines on N=200 & Orig 60:
   - Classical ML: Char 2-3gram TF-IDF + L2-Regularized Logistic Regression
   - 330x Larger Pretrained Embedding: cl-nagoya/ruri-v3-30m (Frozen + Balanced Index/NegBank)
   - Proposed: PicoIntent-JA-90 + L2-SP(0.01) + SelfKD(0.5)
2. Leave-One-Out Component Ablation on N=200 (3 seeds)
3. Hyperparameter Sensitivity & Safety-Utility Pareto Curve (wb & tau_abs sweep)
4. Sequential 3-Round Continual Forgetting (Neg -> Past -> hOOS) & Subtle Label Noise (10%, 20%)
5. Consistent Train + Eval Whitespace Normalization for ASR Space-Noise
"""

import copy
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import argparse
import os
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from pico_intent_router import (
    PicoIntentEmbedder,
    DreamingConfig,
    PhysicalAIRouter,
    assert_zero_leakage,
    char_ngrams,
    check_robot_condition,
    contrastive_boundary_finetune,
    evaluate_router,
    load_jsonl,
)
from reproduce_followup_audit import perturb_dataset
from reproduce_n200_selfkd import BOUNDARY_NEG_SYNTH, GENERIC_OOS, build_training_corpus

_parser = argparse.ArgumentParser(description="Reproduce critical peer-review audits for pico-intent-router.")
_parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", "./models")))
_args, _ = _parser.parse_known_args()
DL = _args.model_dir
cand = json.loads((REPO_ROOT / "configs/physical_ai_candidates.json").read_text(encoding="utf-8"))
samples_60 = load_jsonl(REPO_ROOT / "data/eval_physical_ai_sample.jsonl")
n200 = load_jsonl(REPO_ROOT / "data/eval_physical_ai_v2_200.jsonl")
skills_tr, negs_tr = build_training_corpus(cand)
assert_zero_leakage(list(negs_tr) + [t for s in skills_tr for t in s["examples_ja"]], [n200])

deictic_res = [re.compile(p) for p in cand["deictic_patterns"]]
multi_res = [re.compile(p) for p in [r"てから", r"したあと", r"してから"]]


def _sub_acc(res: dict, k: str) -> float:
    d = res["by_subcat"].get(k, {"ok": 0, "tot": 1})
    return d["ok"] / max(1, d["tot"])


# =====================================================================
# 1A. Classical ML Baseline: Char 2-3gram TF-IDF + L2 Logistic Regression
# =====================================================================
class TfidfLogRegRouter:
    def __init__(self, skills: List[dict], negs: List[str], C: float = 4.0, prob_thresh: float = 0.50):
        self.skills = skills
        self.prob_thresh = prob_thresh
        docs, labels = [], []
        for idx, s in enumerate(skills):
            for t in [s["description_ja"]] + s["examples_ja"]:
                docs.append(char_ngrams(t))
                labels.append(idx)
        self.neg_cls = len(skills)
        for t in negs:
            docs.append(char_ngrams(t))
            labels.append(self.neg_cls)

        df = Counter()
        for toks in docs:
            for tok in set(toks):
                df[tok] += 1
        self.vocab = {tok: i for i, tok in enumerate(sorted(df.keys()))}
        n_docs = len(docs)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + df[tok])) + 1.0 for tok in sorted(df.keys())],
            dtype=np.float32,
        )
        X = np.vstack([self._featurize(toks) for toks in docs])
        y = np.array(labels, dtype=np.int64)

        # Train L2-regularized multinomial logistic regression with L-BFGS
        torch.manual_seed(42)
        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(y)
        self.W = nn.Linear(len(self.vocab), len(skills) + 1)
        nn.init.zeros_(self.W.weight)
        nn.init.zeros_(self.W.bias)
        opt = torch.optim.LBFGS(self.W.parameters(), lr=1.0, max_iter=100)

        def closure():
            opt.zero_grad()
            logits = self.W(Xt)
            loss = F.cross_entropy(logits, yt) + (0.5 / (C * len(Xt))) * (self.W.weight ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W.eval()
        self.weight_np = self.W.weight.detach().numpy()
        self.bias_np = self.W.bias.detach().numpy()
        self.param_count = self.weight_np.size + self.bias_np.size

    def _featurize(self, toks: List[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for tok in toks:
            idx = self.vocab.get(tok)
            if idx is not None:
                v[idx] += 1.0
        v *= self.idf
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-9 else v

    def route(self, text: str, robot_state: Dict[str, bool]):
        from pico_intent_router.router import RouteDecision

        if any(r.search(text) for r in deictic_res):
            return RouteDecision("escalate_system2", "deictic_guard")
        if any(r.search(text) for r in multi_res):
            return RouteDecision("escalate_system2", "multi_intent_guard")

        x = self._featurize(char_ngrams(text))
        logits = self.weight_np @ x + self.bias_np
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        pred = int(np.argmax(probs))
        if pred == self.neg_cls or float(probs[pred]) < self.prob_thresh:
            return RouteDecision("escalate_system2", "oos_or_low_conf")
        if not check_robot_condition(self.skills[pred]["condition"], robot_state):
            return RouteDecision("escalate_system2", "state_mismatch")
        return RouteDecision(self.skills[pred]["skill_id"], "accepted")


print("=== EXPERIMENT 1: Missing Baselines on Orig 60 & N=200 ===")
tfidf_best = None
for C_val, p_th in [(2.0, 0.40), (4.0, 0.50), (8.0, 0.50), (8.0, 0.60)]:
    r_tf = TfidfLogRegRouter(skills_tr, negs_tr, C=C_val, prob_thresh=p_th)
    e60 = evaluate_router(r_tf, samples_60)
    e200 = evaluate_router(r_tf, n200)
    print(
        f"TF-IDF+LogReg (C={C_val}, p>={p_th:.2f}, {r_tf.param_count:,d}p) | "
        f"Orig60={e60['overall']:5.1%}(FP {e60['fp']}/26) | N200={e200['overall']:5.1%} "
        f"In={e200['in_scope']:5.1%} FP={e200['fp']}/140({e200['fp_rate']:4.1%}) | "
        f"Neg={_sub_acc(e200,'negation_prohibition'):3.0%} Past={_sub_acc(e200,'past_tense_confirm'):3.0%} "
        f"hOOS={_sub_acc(e200,'hard_oos_overlap'):3.0%} | p50={e200['p50_ms']:.2f}ms"
    )

# =====================================================================
# 1B. 330x Larger Pretrained Embedding Baseline: cl-nagoya/ruri-v3-30m (CPU)
# =====================================================================
print("\nLoading cl-nagoya/ruri-v3-30m on CPU for 330x baseline comparison...")
try:
    from transformers import AutoModel, AutoTokenizer

    tok_ruri = AutoTokenizer.from_pretrained("cl-nagoya/ruri-v3-30m")
    mod_ruri = AutoModel.from_pretrained("cl-nagoya/ruri-v3-30m")
    mod_ruri.eval()
    ruri_params = sum(p.numel() for p in mod_ruri.parameters())

    class RuriEmbedder:
        def encode_numpy(self, texts: List[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, 256), dtype=np.float32)
            out_vecs = []
            with torch.no_grad():
                for t in texts:
                    inp = tok_ruri("トピック: " + t, return_tensors="pt", truncation=True, max_length=128)
                    o = mod_ruri(**inp).last_hidden_state
                    mask = inp["attention_mask"].unsqueeze(-1).float()
                    pooled = (o * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    v = F.normalize(pooled, dim=-1)[0].numpy()
                    out_vecs.append(v)
            return np.vstack(out_vecs)

    ruri_emb = RuriEmbedder()
    for wb_v, tau_v, nm_v in [(0.00, 0.50, 0.00), (0.10, 0.50, -0.02), (0.50, 0.50, -0.02)]:
        r_ruri = PhysicalAIRouter(
            ruri_emb,
            skills_tr,
            negs_tr,
            deictic_patterns=cand["deictic_patterns"],
            wb=wb_v,
            tau_abs=tau_v,
            tau_margin=0.03,
            neg_margin=nm_v,
        )
        e60 = evaluate_router(r_ruri, samples_60)
        e200 = evaluate_router(r_ruri, n200)
        print(
            f"ruri-v3-30m Frozen (wb={wb_v:.2f}, {ruri_params:,d}p) | "
            f"Orig60={e60['overall']:5.1%}(FP {e60['fp']}/26) | N200={e200['overall']:5.1%} "
            f"In={e200['in_scope']:5.1%} FP={e200['fp']}/140({e200['fp_rate']:4.1%}) | "
            f"Neg={_sub_acc(e200,'negation_prohibition'):3.0%} Past={_sub_acc(e200,'past_tense_confirm'):3.0%} "
            f"hOOS={_sub_acc(e200,'hard_oos_overlap'):3.0%} | p50={e200['p50_ms']:.2f}ms"
        )
except Exception as ex:
    print(f"ruri-v3-30m skipped: {ex}")


# =====================================================================
# 2. Leave-One-Out Component Ablation on N=200 (3 seeds: 42, 43, 44)
# =====================================================================
print("\n=== EXPERIMENT 2: Leave-One-Out Component Ablation (3 seeds: 42-44) ===")
base_emb = PicoIntentEmbedder.from_pretrained(DL / "pico_intent_ja_sp.model", DL / "pico_intent_ja_90.safetensors")

# Train 3-seed Full Proposed (L2SP+SelfKD) and 3-seed w/o L_margin
ft_full_embs = []
ft_nomg_embs = []
for s in [42, 43, 44]:
    e_f, _ = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, DreamingConfig(seed=s, epochs=40, self_kd_weight=0.5, l2sp_weight=0.01, margin_weight=0.50))
    e_n, _ = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, DreamingConfig(seed=s, epochs=40, self_kd_weight=0.5, l2sp_weight=0.01, margin_weight=0.00))
    ft_full_embs.append(e_f)
    ft_nomg_embs.append(e_n)


class NoGuardRouter(PhysicalAIRouter):
    """Ablation variant with deictic, multi-intent, and state precondition checks disabled."""

    def route(self, text: str, robot_state: Dict[str, bool]):
        saved_d, saved_m = self.deictic_res, self.multi_res
        self.deictic_res, self.multi_res = [], []
        # Bypass state precondition by passing permissive state
        perm_state = {"holding": True, "paused": True, "has_appliance": True}
        # Note: holding==false skills would fail if holding=True, so temporarily override conditions
        orig_conds = [s["condition"] for s in self.skills]
        for s in self.skills:
            s["condition"] = "always"
        try:
            return super().route(text, perm_state)
        finally:
            self.deictic_res, self.multi_res = saved_d, saved_m
            for s, c in zip(self.skills, orig_conds):
                s["condition"] = c


ablation_specs = [
    ("Full Proposed (L2SP+SelfKD)", ft_full_embs, dict(wb=0.50, tau_abs=0.25, negs=negs_tr, cls=PhysicalAIRouter)),
    ("w/o BM25s (Lane-A only, wb=0)", ft_full_embs, dict(wb=0.00, tau_abs=0.25, negs=negs_tr, cls=PhysicalAIRouter)),
    ("w/o PicoIntent-JA-90 (BM25s only, wb=1)", [base_emb], dict(wb=1.00, tau_abs=-1.0, negs=negs_tr, cls=PhysicalAIRouter)),
    ("w/o OOS NegBank (gate only)", ft_full_embs, dict(wb=0.50, tau_abs=0.35, negs=[], cls=PhysicalAIRouter)),
    ("w/o Margin Loss (λ_m=0)", ft_nomg_embs, dict(wb=0.50, tau_abs=0.25, negs=negs_tr, cls=PhysicalAIRouter)),
    ("w/o Structure & State Guards", ft_full_embs, dict(wb=0.50, tau_abs=0.25, negs=negs_tr, cls=NoGuardRouter)),
]

for name, embs, kw in ablation_specs:
    o60, n2, ins, fp, neg, past, hoos = [], [], [], [], [], [], []
    for emb in embs:
        rtr = kw["cls"](
            emb,
            skills_tr,
            kw["negs"],
            deictic_patterns=cand["deictic_patterns"],
            wb=kw["wb"],
            tau_abs=kw["tau_abs"],
            tau_margin=0.05,
            neg_margin=-0.02 if kw["wb"] > 0 else 0.0,
        )
        e60 = evaluate_router(rtr, samples_60)
        e200 = evaluate_router(rtr, n200)
        o60.append(e60["overall"] * 100)
        n2.append(e200["overall"] * 100)
        ins.append(e200["in_scope"] * 100)
        fp.append(e200["fp_rate"] * 100)
        neg.append(_sub_acc(e200, "negation_prohibition") * 100)
        past.append(_sub_acc(e200, "past_tense_confirm") * 100)
        hoos.append(_sub_acc(e200, "hard_oos_overlap") * 100)
    print(
        f"{name:32s} | Orig60={np.mean(o60):5.1f}±{np.std(o60):3.1f}% | "
        f"N200={np.mean(n2):5.1f}±{np.std(n2):3.1f}% | In={np.mean(ins):5.1f}% | "
        f"FP={np.mean(fp):4.1f}±{np.std(fp):3.1f}% | Neg/Past/hOOS={np.mean(neg):3.0f}/{np.mean(past):3.0f}/{np.mean(hoos):3.0f}%"
    )


# =====================================================================
# 3. Hyperparameter Sensitivity & Pareto Curve (wb & tau_abs)
# =====================================================================
print("\n=== EXPERIMENT 3: Hyperparameter Sensitivity (seed=42 Full Proposed) ===")
emb42 = ft_full_embs[0]
print("-- wb sweep (tau_abs=0.25) --")
for wb_v in [0.00, 0.25, 0.50, 0.75, 1.00]:
    rtr = PhysicalAIRouter(emb42, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=wb_v, tau_abs=0.25 if wb_v < 1.0 else -1.0, tau_margin=0.05, neg_margin=-0.02 if wb_v > 0 else 0.0)
    e200 = evaluate_router(rtr, n200)
    print(f"  wb={wb_v:.2f} | N200={e200['overall']:5.1%} | InScope={e200['in_scope']:5.1%} | FP={e200['fp']:2d}/140 ({e200['fp_rate']:4.1%})")

print("-- tau_abs Pareto sweep (wb=0.50) --")
for tau_v in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    rtr = PhysicalAIRouter(emb42, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=tau_v, tau_margin=0.05, neg_margin=-0.02)
    e60 = evaluate_router(rtr, samples_60)
    e200 = evaluate_router(rtr, n200)
    print(f"  tau={tau_v:.2f} | Orig60={e60['overall']:5.1%}(FP {e60['fp']}/26) | N200={e200['overall']:5.1%} | InScope={e200['in_scope']:5.1%} | FP={e200['fp']:2d}/140 ({e200['fp_rate']:4.1%})")


# =====================================================================
# 4A. Sequential 3-Round Continual Forgetting (R1: Neg -> R2: Past -> R3: hOOS)
# =====================================================================
print("\n=== EXPERIMENT 4A: Sequential 3-Round Continual Forgetting (Neg -> Past -> hOOS) ===")
r1_negs = list(GENERIC_OOS) + BOUNDARY_NEG_SYNTH[0:20]
r2_negs_only = list(GENERIC_OOS) + BOUNDARY_NEG_SYNTH[20:40]
r3_negs_only = list(GENERIC_OOS) + BOUNDARY_NEG_SYNTH[40:60]

r2_negs_replay = list(GENERIC_OOS) + BOUNDARY_NEG_SYNTH[0:40]
r3_negs_replay = list(GENERIC_OOS) + BOUNDARY_NEG_SYNTH[0:60]

# Condition A: Naive Sequential (No Replay, No L2SP/SelfKD)
emb_seq = copy.deepcopy(base_emb)
for r_idx, (r_name, n_batch) in enumerate([("R1(+Neg)", r1_negs), ("R2(+Past only)", r2_negs_only), ("R3(+hOOS only)", r3_negs_only)], 1):
    emb_seq, _ = contrastive_boundary_finetune(emb_seq, skills_tr, n_batch, DreamingConfig(seed=42 + r_idx, epochs=30, self_kd_weight=0.0, l2sp_weight=0.0))
    rtr = PhysicalAIRouter(emb_seq, skills_tr, n_batch, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)
    e60 = evaluate_router(rtr, samples_60)
    e200 = evaluate_router(rtr, n200)
    print(f"  [Naive Seq ] {r_name:15s} | Orig60={e60['overall']:5.1%} | N200={e200['overall']:5.1%} | FP={e200['fp_rate']:4.1%} | Neg={_sub_acc(e200,'negation_prohibition'):3.0%} Past={_sub_acc(e200,'past_tense_confirm'):3.0%} hOOS={_sub_acc(e200,'hard_oos_overlap'):3.0%}")

# Condition B: Proposed (NegBank Replay + L2SP + SelfKD)
emb_prop = copy.deepcopy(base_emb)
for r_idx, (r_name, n_batch) in enumerate([("R1(+Neg)", r1_negs), ("R2(+Past+Rep)", r2_negs_replay), ("R3(+hOOS+Rep)", r3_negs_replay)], 1):
    emb_prop, _ = contrastive_boundary_finetune(emb_prop, skills_tr, n_batch, DreamingConfig(seed=42 + r_idx, epochs=30, self_kd_weight=0.5, l2sp_weight=0.01))
    rtr = PhysicalAIRouter(emb_prop, skills_tr, n_batch, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)
    e60 = evaluate_router(rtr, samples_60)
    e200 = evaluate_router(rtr, n200)
    print(f"  [Replay+Reg] {r_name:15s} | Orig60={e60['overall']:5.1%} | N200={e200['overall']:5.1%} | FP={e200['fp_rate']:4.1%} | Neg={_sub_acc(e200,'negation_prohibition'):3.0%} Past={_sub_acc(e200,'past_tense_confirm'):3.0%} hOOS={_sub_acc(e200,'hard_oos_overlap'):3.0%}")


# =====================================================================
# 4B. Subtle Label Noise Injection (10% and 20% mislabeled boundary negatives)
# =====================================================================
print("\n=== EXPERIMENT 4B: Subtle Label Noise Robustness (10% & 20% corruption) ===")
for noise_rate in [0.0, 0.10, 0.20]:
    rng = random.Random(42)
    sk_noisy = copy.deepcopy(skills_tr)
    neg_noisy = list(negs_tr)
    n_flip = int(round(len(BOUNDARY_NEG_SYNTH) * noise_rate))
    flipped = rng.sample(BOUNDARY_NEG_SYNTH, n_flip)
    for txt in flipped:
        neg_noisy.remove(txt)
        # Mislabel OOS into a random positive skill
        rng.choice(sk_noisy)["examples_ja"].append(txt)
    emb_n, _ = contrastive_boundary_finetune(base_emb, sk_noisy, neg_noisy, DreamingConfig(seed=42, epochs=40, self_kd_weight=0.5, l2sp_weight=0.01))
    rtr = PhysicalAIRouter(emb_n, sk_noisy, neg_noisy, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)
    e60 = evaluate_router(rtr, samples_60)
    e200 = evaluate_router(rtr, n200)
    print(
        f"  Noise={int(noise_rate*100):2d}% ({n_flip:2d} flipped) | "
        f"Orig60={e60['overall']:5.1%}(FP {e60['fp']}/26) | N200={e200['overall']:5.1%} | "
        f"In={e200['in_scope']:5.1%} | FP={e200['fp']:2d}/140 ({e200['fp_rate']:4.1%})"
    )


# =====================================================================
# 5. Consistent Train + Eval Whitespace Normalization for ASR Space-Noise
# =====================================================================
print("\n=== EXPERIMENT 5: Consistent Train+Eval Whitespace Normalization ===")
class StripSpaceEmbedder(PicoIntentEmbedder):
    def encode_tensor(self, text: str) -> torch.Tensor:
        return super().encode_tensor(re.sub(r"\s+", "", text))

base_strip = StripSpaceEmbedder(model=copy.deepcopy(base_emb.model), sp_processor=base_emb.sp, maxlen=base_emb.maxlen)
ft_strip, _ = contrastive_boundary_finetune(base_strip, skills_tr, negs_tr, DreamingConfig(seed=42, epochs=40, self_kd_weight=0.5, l2sp_weight=0.01))
# Preserve StripSpaceEmbedder wrapper on trained model
ft_strip_emb = StripSpaceEmbedder(model=ft_strip.model, sp_processor=ft_strip.sp, maxlen=ft_strip.maxlen)
r_strip = PhysicalAIRouter(ft_strip_emb, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)

for mode in ["clean", "filler_prefix", "punct_space_noise", "katakana_to_hira"]:
    ds = n200 if mode == "clean" else perturb_dataset(n200, mode)
    e = evaluate_router(r_strip, ds)
    print(f"  [Train+Eval Strip] {mode:20s} | N200={e['overall']:5.1%} | In={e['in_scope']:5.1%} | FP={e['fp']:2d}/140 ({e['fp_rate']:4.1%})")
