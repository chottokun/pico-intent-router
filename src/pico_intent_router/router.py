import copy
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import bm25s
import numpy as np

from .embedder import PicoIntentEmbedder
from .lexical import char_ngrams, check_robot_condition

_HAS_LINGUISTIC_CHAR = re.compile(r"[A-Za-z0-9ぁ-んァ-ヶ一-龥々ー]")


def _minmax(x: np.ndarray) -> np.ndarray:
    r = float(x.max() - x.min())
    return (x - x.min()) / r if r > 1e-9 else np.zeros_like(x)


@dataclass
class RouteDecision:
    action: str
    reason: str
    top1_skill: Optional[str] = None
    top1_sim_a: float = 0.0
    fused_margin: float = 0.0


class PhysicalAIRouter:
    """Two-lane (Semantic Mean + Lexical BM25s MaxP) router with OOS NegBank & 2-Stage Gate."""

    def __init__(
        self,
        embedder: PicoIntentEmbedder,
        skills: List[dict],
        neg_examples: Optional[List[str]] = None,
        deictic_patterns: Optional[List[str]] = None,
        multi_intent_patterns: Optional[List[str]] = None,
        wb: float = 0.50,
        tau_abs: float = 0.20,
        tau_margin: float = 0.05,
        neg_margin: float = -0.02,
        max_input_chars: int = 120,
    ):
        self.embedder = embedder
        self.skills = copy.deepcopy(skills)
        self.neg_examples = list(neg_examples or [])
        self.deictic_patterns = list(deictic_patterns or [])
        self.multi_intent_patterns = list(
            multi_intent_patterns or [r"てから", r"したあと", r"してから"]
        )
        self.deictic_res = [re.compile(p) for p in self.deictic_patterns]
        self.multi_res = [re.compile(p) for p in self.multi_intent_patterns]
        self.wb = wb
        self.tau_abs = tau_abs
        self.tau_margin = tau_margin
        self.neg_margin = neg_margin
        self.max_input_chars = max_input_chars
        self.rebuild_index()

    def rebuild_index(self) -> None:
        doc_tokens: List[List[str]] = []
        self.doc_class_idx: List[int] = []
        for idx, s in enumerate(self.skills):
            for txt in [s["description_ja"]] + s["examples_ja"]:
                doc_tokens.append(char_ngrams(txt))
                self.doc_class_idx.append(idx)

        self.neg_idx = len(self.skills)
        for txt in self.neg_examples:
            doc_tokens.append(char_ngrams(txt))
            self.doc_class_idx.append(self.neg_idx)

        self.retriever = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
        self.retriever.index(doc_tokens, show_progress=False)
        self.k_all = len(doc_tokens)

        cvecs = []
        for s in self.skills:
            embs = self.embedder.encode_numpy([s["description_ja"]] + s["examples_ja"])
            mv = embs.mean(axis=0)
            cvecs.append(mv / (np.linalg.norm(mv) + 1e-9))
        self.C_mean = np.vstack(cvecs)
        self.neg_vecs = self.embedder.encode_numpy(self.neg_examples)

    def route(self, text: str, robot_state: Dict[str, bool]) -> RouteDecision:
        if not text or not _HAS_LINGUISTIC_CHAR.search(text):
            return RouteDecision(action="escalate_system2", reason="invalid_or_empty_input")
        if self.max_input_chars > 0 and len(text) > self.max_input_chars:
            return RouteDecision(action="escalate_system2", reason="input_too_long")
        if any(r.search(text) for r in self.deictic_res):
            return RouteDecision(action="escalate_system2", reason="deictic_guard")
        if any(r.search(text) for r in self.multi_res):
            return RouteDecision(action="escalate_system2", reason="multi_intent_guard")

        q_vec = self.embedder.encode_numpy([text])[0]
        sa = self.C_mean @ q_vec

        n_classes = len(self.skills) + (1 if self.neg_examples else 0)
        sb_all = np.full(n_classes, -1e9, dtype=np.float64)
        dids, dscs = self.retriever.retrieve(
            [char_ngrams(text)], k=self.k_all, return_as="tuple", show_progress=False
        )
        for di, sc in zip(dids[0], dscs[0]):
            ci = self.doc_class_idx[int(di)]
            if sc > sb_all[ci]:
                sb_all[ci] = float(sc)
        sb = sb_all[: len(self.skills)]

        if self.neg_examples:
            sa_neg = float((self.neg_vecs @ q_vec).max())
            sb_neg = float(sb_all[self.neg_idx])
            sa_ext = np.append(sa, sa_neg)
            sb_ext = np.append(sb, sb_neg)
            fused_ext = (1.0 - self.wb) * _minmax(sa_ext) + self.wb * _minmax(sb_ext)
            if fused_ext[-1] >= float(fused_ext[:-1].max()) - self.neg_margin:
                return RouteDecision(action="escalate_system2", reason="neg_bank_suppressed")

        fused = (1.0 - self.wb) * _minmax(sa) + self.wb * _minmax(sb)
        order = np.argsort(-fused)
        t1, t2 = int(order[0]), int(order[1])
        margin = float(fused[t1] - fused[t2])
        top1_id = self.skills[t1]["skill_id"]
        top1_sa = float(sa[t1])

        # Post-scoring state precondition check
        if not check_robot_condition(self.skills[t1]["condition"], robot_state):
            return RouteDecision(
                action="escalate_system2",
                reason="state_mismatch",
                top1_skill=top1_id,
                top1_sim_a=top1_sa,
                fused_margin=margin,
            )

        if top1_sa >= self.tau_abs and margin >= self.tau_margin:
            return RouteDecision(
                action=top1_id,
                reason="accepted",
                top1_skill=top1_id,
                top1_sim_a=top1_sa,
                fused_margin=margin,
            )

        return RouteDecision(
            action="escalate_system2",
            reason="gate_rejected",
            top1_skill=top1_id,
            top1_sim_a=top1_sa,
            fused_margin=margin,
        )
