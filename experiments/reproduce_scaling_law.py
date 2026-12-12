"""Follow-up Experiment 1: Parameter Scaling Law Verification (Scratch 48K–1.41M & Pretrained 90K + Adapter Rank 8–128).

Tests whether increasing parameter count above PicoIntent-JA-90 yields linear gains, saturation, or
inverted-U overfitting in small-batch continual boundary learning, evaluated across multiple
random seeds on both Pure Neural (Lane-A, wb=0.00) and Hybrid (wb=0.50) regimes.
"""

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import sentencepiece as spm
import torch

from pico_intent_router import (
    PicoIntentConfig,
    PicoIntentEmbedder,
    PicoIntentModel,
    DreamingConfig,
    PhysicalAIRouter,
    assert_zero_leakage,
    contrastive_boundary_finetune,
    evaluate_router,
    load_jsonl,
)

# Reuse exact zero-leakage training corpus builder from reproduce_n200_selfkd
from reproduce_n200_selfkd import build_training_corpus

REPO_ROOT = Path(__file__).resolve().parents[1]

SCRATCH_SPECS = [
    ("48K", dict(vocab_size=3072, projections=10, hidden_size=24, intermediate_size=48, num_attention_heads=1, num_hidden_layers=1, embedding_size=512)),
    ("90K", dict(vocab_size=3072, projections=10, hidden_size=32, intermediate_size=64, num_attention_heads=1, num_hidden_layers=2, embedding_size=1024)),
    ("180K", dict(vocab_size=3072, projections=10, hidden_size=48, intermediate_size=96, num_attention_heads=2, num_hidden_layers=2, embedding_size=1024)),
    ("320K", dict(vocab_size=3072, projections=10, hidden_size=64, intermediate_size=128, num_attention_heads=2, num_hidden_layers=3, embedding_size=1024)),
    ("1.41M", dict(vocab_size=3072, projections=10, hidden_size=128, intermediate_size=256, num_attention_heads=4, num_hidden_layers=4, embedding_size=1024)),
]

ADAPTER_RANKS = [8, 16, 32, 64, 128]


def _run_scratch_job(args_tuple):
    label, cfg_dict, seed, epochs, sp_path_str, skills_tr, negs_tr, deictic_patterns, samples_60, n200 = args_tuple
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    sp = spm.SentencePieceProcessor(model_file=sp_path_str)
    model = PicoIntentModel(PicoIntentConfig(**cfg_dict))
    n_params = sum(p.numel() for p in model.parameters())
    base_emb = PicoIntentEmbedder(model=model, sp_processor=sp)

    dcfg = DreamingConfig(seed=seed, epochs=epochs, lr=4e-3, self_kd_weight=0.0, l2sp_weight=0.0)
    ft_emb, sec = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, dcfg)

    r_hyb = PhysicalAIRouter(ft_emb, skills_tr, negs_tr, deictic_patterns=deictic_patterns, wb=0.50, tau_abs=0.20, tau_margin=0.05, neg_margin=-0.02)
    r_neu = PhysicalAIRouter(ft_emb, skills_tr, negs_tr, deictic_patterns=deictic_patterns, wb=0.00, tau_abs=0.20, tau_margin=0.05, neg_margin=0.00)
    e60 = evaluate_router(r_hyb, samples_60)
    e200_h = evaluate_router(r_hyb, n200)
    e200_n = evaluate_router(r_neu, n200)
    return {
        "axis": "scratch",
        "label": label,
        "seed": seed,
        "params": n_params,
        "train_sec": sec,
        "orig60": e60["overall"],
        "orig60_fp": e60["fp_rate"],
        "n200_hyb": e200_h["overall"],
        "n200_hyb_in": e200_h["in_scope"],
        "n200_hyb_fp": e200_h["fp_rate"],
        "n200_neu": e200_n["overall"],
        "n200_neu_fp": e200_n["fp_rate"],
        "p50_ms": e200_h["p50_ms"],
    }


def _run_adapter_job(args_tuple):
    rank, seed, epochs, sp_path_str, weights_path_str, skills_tr, negs_tr, deictic_patterns, samples_60, n200 = args_tuple
    torch.set_num_threads(1)
    base_emb = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path_str, weights_path=weights_path_str)
    dcfg = DreamingConfig(
        seed=seed,
        epochs=epochs,
        lr=5e-3,
        self_kd_weight=0.8,
        use_adapter=True,
        adapter_rank=rank,
    )
    ft_emb, sec = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, dcfg)
    n_trainable = sum(p.numel() for p in ft_emb.model.parameters() if p.requires_grad)

    r_hyb = PhysicalAIRouter(ft_emb, skills_tr, negs_tr, deictic_patterns=deictic_patterns, wb=0.50, tau_abs=0.30, tau_margin=0.05, neg_margin=-0.02)
    r_neu = PhysicalAIRouter(ft_emb, skills_tr, negs_tr, deictic_patterns=deictic_patterns, wb=0.00, tau_abs=0.30, tau_margin=0.05, neg_margin=0.00)
    e60 = evaluate_router(r_hyb, samples_60)
    e200_h = evaluate_router(r_hyb, n200)
    e200_n = evaluate_router(r_neu, n200)
    return {
        "axis": "adapter",
        "label": f"90K+Adapter(r={rank})",
        "rank": rank,
        "seed": seed,
        "params": n_trainable,
        "train_sec": sec,
        "orig60": e60["overall"],
        "orig60_fp": e60["fp_rate"],
        "n200_hyb": e200_h["overall"],
        "n200_hyb_in": e200_h["in_scope"],
        "n200_hyb_fp": e200_h["fp_rate"],
        "n200_neu": e200_n["overall"],
        "n200_neu_fp": e200_n["fp_rate"],
        "p50_ms": e200_h["p50_ms"],
    }


def _summarize(rows: List[dict], key_order: List[str], title: str) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Model / Config':20s} | {'Params':>9s} | {'Orig60 (mean±sd)':>16s} | "
        f"{'N200 Hyb (mean±sd)':>18s} | {'Hyb FP%':>12s} | {'N200 LaneA(wb=0)':>16s} | {'p50 ms':>6s}"
    )
    print("-" * 112)
    for k in key_order:
        sub = [r for r in rows if r["label"] == k]
        if not sub:
            continue
        p = sub[0]["params"]
        o60 = np.array([r["orig60"] for r in sub]) * 100
        nh = np.array([r["n200_hyb"] for r in sub]) * 100
        fp = np.array([r["n200_hyb_fp"] for r in sub]) * 100
        nn = np.array([r["n200_neu"] for r in sub]) * 100
        lat = np.mean([r["p50_ms"] for r in sub])
        print(
            f"{k:20s} | {p:9,d} | {o60.mean():5.1f}% ± {o60.std():4.1f}%   | "
            f"{nh.mean():5.1f}% ± {nh.std():4.1f}%     | {fp.mean():4.1f}% ± {fp.std():3.1f}% | "
            f"{nn.mean():5.1f}% ± {nn.std():4.1f}%   | {lat:5.2f}ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify parameter scaling law (scratch & adapter).")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", REPO_ROOT / "models")),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    sp_path = str(args.model_dir / "pico_intent_ja_sp.model")
    weights_path = str(args.model_dir / "pico_intent_ja_90.safetensors")

    cand = json.loads((REPO_ROOT / "configs" / "physical_ai_candidates.json").read_text(encoding="utf-8"))
    samples_60 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_sample.jsonl")
    n200 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_v2_200.jsonl")
    skills_tr, negs_tr = build_training_corpus(cand)
    assert_zero_leakage(list(negs_tr) + [t for s in skills_tr for t in s["examples_ja"]], [n200])

    t0 = time.perf_counter()
    scratch_jobs = [
        (label, cfg_dict, seed, args.epochs, sp_path, skills_tr, negs_tr, cand["deictic_patterns"], samples_60, n200)
        for label, cfg_dict in SCRATCH_SPECS
        for seed in args.seeds
    ]
    adapter_jobs = [
        (rank, seed, args.epochs, sp_path, weights_path, skills_tr, negs_tr, cand["deictic_patterns"], samples_60, n200)
        for rank in ADAPTER_RANKS
        for seed in args.seeds
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        scratch_rows = list(ex.map(_run_scratch_job, scratch_jobs))
        adapter_rows = list(ex.map(_run_adapter_job, adapter_jobs))

    _summarize(scratch_rows, [s[0] for s in SCRATCH_SPECS], f"Axis A: Scratch Capacity Scaling ({len(args.seeds)} seeds, {args.epochs} ep)")
    _summarize(adapter_rows, [f"90K+Adapter(r={r})" for r in ADAPTER_RANKS], f"Axis B: Pretrained 90K + Adapter Rank Scaling ({len(args.seeds)} seeds, {args.epochs} ep)")
    print(f"\nTotal wall time: {time.perf_counter() - t0:.1f}s")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"scratch": scratch_rows, "adapter": adapter_rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
