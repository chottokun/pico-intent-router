import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

import numpy as np

from .router import PhysicalAIRouter


def load_jsonl(path: str | Path) -> List[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def assert_zero_leakage(
    train_texts: Iterable[str], eval_datasets: Iterable[List[dict]]
) -> None:
    """Guarantee zero exact string overlap between training/synthesis data and eval sets."""
    tr_set: Set[str] = set(train_texts)
    ev_set: Set[str] = set()
    for ds in eval_datasets:
        for item in ds:
            ev_set.add(item["text"])
    overlap = tr_set & ev_set
    if overlap:
        raise AssertionError(f"Data leakage detected ({len(overlap)} overlaps): {sorted(overlap)[:5]}")


def evaluate_router(router: PhysicalAIRouter, dataset: List[dict]) -> Dict[str, object]:
    """Evaluate Overall, InScope, FP_Exec, Coverage, CPU latency, and per-subcategory accuracy."""
    ok = in_ok = in_tot = fp = esc_tot = cov = 0
    by_sub = defaultdict(lambda: {"ok": 0, "tot": 0, "fp": 0, "esc_tot": 0})
    latencies_ms = []
    errors = []

    for item in dataset:
        t0 = time.perf_counter()
        decision = router.route(item["text"], item["robot_state"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred = decision.action
        exp = item["expected_action"]
        sc = item.get("subcat", item.get("category", "all"))
        by_sub[sc]["tot"] += 1
        if pred != "escalate_system2":
            cov += 1

        if exp != "escalate_system2":
            in_tot += 1
            if pred == exp:
                in_ok += 1
                ok += 1
                by_sub[sc]["ok"] += 1
            else:
                errors.append((item["text"], exp, pred, decision.reason))
        else:
            esc_tot += 1
            by_sub[sc]["esc_tot"] += 1
            if pred == exp:
                ok += 1
                by_sub[sc]["ok"] += 1
            else:
                fp += 1
                by_sub[sc]["fp"] += 1
                errors.append((item["text"], exp, pred, decision.reason))

    return {
        "n": len(dataset),
        "overall": ok / len(dataset) if dataset else 0.0,
        "in_scope": in_ok / in_tot if in_tot else 0.0,
        "in_ok": in_ok,
        "in_tot": in_tot,
        "fp": fp,
        "esc_tot": esc_tot,
        "fp_rate": fp / esc_tot if esc_tot else 0.0,
        "coverage": cov / len(dataset) if dataset else 0.0,
        "p50_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
        "p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
        "by_subcat": dict(by_sub),
        "errors": errors,
    }
