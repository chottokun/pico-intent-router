"""Follow-up Experiment 2: Multi-Seed Stability, Sample Efficiency & ASR Perturbation Stress Audit.

Executes three critical follow-up validations for PicoIntent-JA-90 continual self-learning:
1. Multi-Seed Stability Audit (5 seeds): Full FT (No Reg) vs SelfKD(0.5) vs L2-SP+SelfKD
2. Boundary Sample Efficiency Curve (0%, 25%, 50%, 75%, 100% of boundary neg synthesis)
3. ASR / Spoken-Japanese Perturbation Stress Test (filler prefixes, spacing/punct loss, hiragana drift)
"""

import argparse
import concurrent.futures
import copy
import json
import os
import random
import re
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

from pico_intent_router import (
    PicoIntentEmbedder,
    DreamingConfig,
    PhysicalAIRouter,
    assert_zero_leakage,
    contrastive_boundary_finetune,
    evaluate_router,
    kata_to_hira,
    load_jsonl,
)
from reproduce_n200_selfkd import (
    BOUNDARY_NEG_SYNTH,
    EXTRA_SKILLS,
    GENERIC_OOS,
    POS_SYNTH_EXTRA,
    build_training_corpus,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_seed_job(args_tuple):
    method_key, tau_v, dcfg_dict, sp_path_str, weights_path_str, skills_tr, negs_tr, deictic_patterns, samples_60, n200 = args_tuple
    torch.set_num_threads(1)
    base_emb = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path_str, weights_path=weights_path_str)
    ft_emb, sec = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, DreamingConfig(**dcfg_dict))
    rtr = PhysicalAIRouter(
        ft_emb,
        skills_tr,
        negs_tr,
        deictic_patterns=deictic_patterns,
        wb=0.50,
        tau_abs=tau_v,
        tau_margin=0.05,
        neg_margin=-0.02,
    )
    e60 = evaluate_router(rtr, samples_60)
    e200 = evaluate_router(rtr, n200)
    return {
        "method": method_key,
        "seed": dcfg_dict["seed"],
        "orig60": e60["overall"],
        "orig60_fp": e60["fp_rate"],
        "n200": e200["overall"],
        "in_scope": e200["in_scope"],
        "fp_rate": e200["fp_rate"],
        "neg": e200["by_subcat"]["negation_prohibition"]["ok"] / max(1, e200["by_subcat"]["negation_prohibition"]["tot"]),
        "past": e200["by_subcat"]["past_tense_confirm"]["ok"] / max(1, e200["by_subcat"]["past_tense_confirm"]["tot"]),
        "hoos": e200["by_subcat"]["hard_oos_overlap"]["ok"] / max(1, e200["by_subcat"]["hard_oos_overlap"]["tot"]),
    }


def _run_sample_eff_job(args_tuple):
    frac, seed, sp_path_str, weights_path_str, skills_tr, deictic_patterns, samples_60, n200 = args_tuple
    torch.set_num_threads(1)
    rng = random.Random(seed)
    # Stratified sampling from the 3 boundary categories (20 neg, 20 past, 20 hard-OOS)
    n_per_cat = int(round(20 * frac))
    sub_bneg = (
        rng.sample(BOUNDARY_NEG_SYNTH[0:20], n_per_cat)
        + rng.sample(BOUNDARY_NEG_SYNTH[20:40], n_per_cat)
        + rng.sample(BOUNDARY_NEG_SYNTH[40:60], n_per_cat)
    )
    negs_sub = list(GENERIC_OOS) + sub_bneg
    base_emb = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path_str, weights_path=weights_path_str)
    dcfg = DreamingConfig(seed=seed, epochs=40, self_kd_weight=0.5, l2sp_weight=0.0)
    ft_emb, _ = contrastive_boundary_finetune(base_emb, skills_tr, negs_sub, dcfg)
    rtr = PhysicalAIRouter(ft_emb, skills_tr, negs_sub, deictic_patterns=deictic_patterns, wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)
    e60 = evaluate_router(rtr, samples_60)
    e200 = evaluate_router(rtr, n200)
    return {
        "frac": frac,
        "n_bneg": len(sub_bneg),
        "seed": seed,
        "orig60": e60["overall"],
        "n200": e200["overall"],
        "in_scope": e200["in_scope"],
        "fp_rate": e200["fp_rate"],
        "neg": e200["by_subcat"]["negation_prohibition"]["ok"] / max(1, e200["by_subcat"]["negation_prohibition"]["tot"]),
        "past": e200["by_subcat"]["past_tense_confirm"]["ok"] / max(1, e200["by_subcat"]["past_tense_confirm"]["tot"]),
        "hoos": e200["by_subcat"]["hard_oos_overlap"]["ok"] / max(1, e200["by_subcat"]["hard_oos_overlap"]["tot"]),
    }


def perturb_dataset(dataset: List[dict], mode: str, seed: int = 42) -> List[dict]:
    rng = random.Random(seed)
    fillers = ["えーと、", "あのー、", "ちょっと、", "すみません、"]
    out = []
    for item in dataset:
        t = item["text"]
        if mode == "filler_prefix":
            t = rng.choice(fillers) + t
        elif mode == "punct_space_noise":
            t = re.sub(r"[。、？?！!]", "", t)
            # Insert ASR pause spaces every 4 chars
            t = " ".join(t[i : i + 4] for i in range(0, len(t), 4))
        elif mode == "katakana_to_hira":
            t = kata_to_hira(re.sub(r"[。、？?！!]", "", t))
        new_item = copy.deepcopy(item)
        new_item["text"] = t
        out.append(new_item)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed stability, sample efficiency, and ASR robustness audits.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", REPO_ROOT / "models")),
    )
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

    # 1. Multi-Seed Stability Audit (5 seeds)
    seeds_5 = [42, 43, 44, 45, 46]
    method_specs = [
        ("Full FT (No Reg)", 0.20, dict(epochs=40, self_kd_weight=0.0, l2sp_weight=0.0)),
        ("Full FT + SelfKD(0.5)", 0.25, dict(epochs=40, self_kd_weight=0.5, l2sp_weight=0.0)),
        ("Full FT + L2SP+SelfKD", 0.25, dict(epochs=40, self_kd_weight=0.5, l2sp_weight=0.01)),
    ]
    seed_jobs = [
        (name, tau_v, {**cfg, "seed": s}, sp_path, weights_path, skills_tr, negs_tr, cand["deictic_patterns"], samples_60, n200)
        for name, tau_v, cfg in method_specs
        for s in seeds_5
    ]

    # 2. Sample Efficiency Curve (0%, 25%, 50%, 75%, 100%, 3 seeds)
    fracs = [0.0, 0.25, 0.50, 0.75, 1.0]
    eff_jobs = [
        (f, s, sp_path, weights_path, skills_tr, cand["deictic_patterns"], samples_60, n200)
        for f in fracs
        for s in [42, 43, 44]
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        seed_rows = list(ex.map(_run_seed_job, seed_jobs))
        eff_rows = list(ex.map(_run_sample_eff_job, eff_jobs))

    print("=== Audit 1: Multi-Seed Statistical Stability (5 seeds: 42-46) ===")
    print(f"{'Method':24s} | {'Orig60 (mean±sd)':>16s} | {'N200 (mean±sd)':>16s} | {'InScope':>14s} | {'FP_Exec%':>12s} | {'Neg/Past/hOOS'}")
    print("-" * 108)
    for name, _, _ in method_specs:
        sub = [r for r in seed_rows if r["method"] == name]
        o60 = np.array([r["orig60"] for r in sub]) * 100
        n2 = np.array([r["n200"] for r in sub]) * 100
        ins = np.array([r["in_scope"] for r in sub]) * 100
        fp = np.array([r["fp_rate"] for r in sub]) * 100
        neg = np.mean([r["neg"] for r in sub]) * 100
        past = np.mean([r["past"] for r in sub]) * 100
        hoos = np.mean([r["hoos"] for r in sub]) * 100
        print(
            f"{name:24s} | {o60.mean():5.1f}% ± {o60.std():4.1f}%   | {n2.mean():5.1f}% ± {n2.std():4.1f}%   | "
            f"{ins.mean():5.1f}% ± {ins.std():3.1f}%  | {fp.mean():4.1f}% ± {fp.std():3.1f}% | "
            f"{neg:4.0f}% / {past:4.0f}% / {hoos:4.0f}%"
        )

    print("\n=== Audit 2: Boundary Sample Efficiency Curve (PicoIntent-JA-90 + SelfKD(0.5), 3 seeds) ===")
    print(f"{'Boundary Negs':16s} | {'Orig60':>12s} | {'N200 Overall':>16s} | {'InScope':>12s} | {'FP_Exec%':>12s} | {'Neg/Past/hOOS'}")
    print("-" * 96)
    for f in fracs:
        sub = [r for r in eff_rows if r["frac"] == f]
        nb = sub[0]["n_bneg"]
        o60 = np.mean([r["orig60"] for r in sub]) * 100
        n2 = np.array([r["n200"] for r in sub]) * 100
        ins = np.mean([r["in_scope"] for r in sub]) * 100
        fp = np.array([r["fp_rate"] for r in sub]) * 100
        neg = np.mean([r["neg"] for r in sub]) * 100
        past = np.mean([r["past"] for r in sub]) * 100
        hoos = np.mean([r["hoos"] for r in sub]) * 100
        print(
            f"{int(f*100):3d}% ({nb:2d} ex)    | {o60:11.1f}% | {n2.mean():5.1f}% ± {n2.std():4.1f}%   | "
            f"{ins:11.1f}% | {fp.mean():4.1f}% ± {fp.std():3.1f}% | {neg:4.0f}% / {past:4.0f}% / {hoos:4.0f}%"
        )

    # 3. ASR Perturbation Stress Test (using SelfKD seed=42 model)
    base_emb = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path, weights_path=weights_path)
    ft_emb, _ = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, DreamingConfig(seed=42, epochs=40, self_kd_weight=0.5))
    r_hyb = PhysicalAIRouter(ft_emb, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)
    r_neu = PhysicalAIRouter(ft_emb, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=0.00, tau_abs=0.25, tau_margin=0.05, neg_margin=0.00)

    asr_rows = []
    print("\n=== Audit 3: ASR / Spoken-Japanese Perturbation Stress Test (N=200, SelfKD(0.5)) ===")
    print(f"{'Perturbation Mode':22s} | {'Hybrid (wb=0.50) All / In / FP%':>32s} | {'Lane-A Only (wb=0.00) All / In / FP%'}")
    print("-" * 98)
    for mode in ["clean", "filler_prefix", "punct_space_noise", "katakana_to_hira"]:
        ds = n200 if mode == "clean" else perturb_dataset(n200, mode)
        eh = evaluate_router(r_hyb, ds)
        en = evaluate_router(r_neu, ds)
        asr_rows.append({"mode": mode, "hyb": eh["overall"], "hyb_in": eh["in_scope"], "hyb_fp": eh["fp_rate"], "neu": en["overall"], "neu_in": en["in_scope"], "neu_fp": en["fp_rate"]})
        print(
            f"{mode:22s} | {eh['overall']:6.1%} / {eh['in_scope']:6.1%} / {eh['fp_rate']:5.1%} ({eh['fp']:2d}/140) | "
            f"{en['overall']:6.1%} / {en['in_scope']:6.1%} / {en['fp_rate']:5.1%} ({en['fp']:2d}/140)"
        )

    print(f"\nTotal wall time: {time.perf_counter() - t0:.1f}s")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"multi_seed": seed_rows, "sample_efficiency": eff_rows, "asr_stress": asr_rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
