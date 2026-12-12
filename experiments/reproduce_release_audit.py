"""Release-Readiness Critical Audit (Red-Teaming Round 2).

Tests three reviewer-grade hypotheses before public GitHub release:
1. Hypothesis A (Cartridge-to-ONNX E2E Parity & Speedup):
   Exporting a fine-tuned Day 7 cartridge to FP32 ONNX reproduces 100% of PyTorch routing decisions
   (36/36 exact agreement on Day 7 Unseen 36, Overall 91.7%, FP 0/12) at sub-millisecond CPU latency.
2. Hypothesis B (Near-Duplicate Leakage & Stratified Generalization Audit):
   Beyond exact-match zero leakage, stratify N=200 by max character 2-3gram Jaccard similarity
   against the entire training corpus (low-sim < 0.35 vs high-sim >= 0.35) to verify whether
   negation/past-tense/Hard-OOS separation generalizes beyond surface overlap.
3. Hypothesis C (Adversarial / Degenerate Input Safety):
   Empty strings, whitespace-only, emoji/punctuation-only, English-only, and 500+ char inputs
   never crash and safely escalate (0% false-positive execution) on both PyTorch and ONNX backends.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from pico_intent_router import (
    DreamingConfig,
    OnnxPicoIntentEmbedder,
    PhysicalAIRouter,
    PicoIntentEmbedder,
    char_ngrams,
    contrastive_boundary_finetune,
    evaluate_router,
    load_cartridge,
    load_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from export_onnx import PicoIntentOnnxWrapper  # noqa: E402
from reproduce_n200_selfkd import build_training_corpus  # noqa: E402
from reproduce_step_c_multiday import DAY7_FINAL_UNSEEN  # noqa: E402


def max_char_jaccard(text: str, corpus_sets: list[set[str]]) -> float:
    s = set(char_ngrams(text))
    if not s:
        return 0.0
    best = 0.0
    for c in corpus_sets:
        inter = len(s & c)
        if inter == 0:
            continue
        union = len(s | c)
        val = inter / union if union else 0.0
        if val > best:
            best = val
    return best


def _subcat_acc(res: dict, key: str) -> str:
    d = res["by_subcat"].get(key)
    if not d or d["tot"] == 0:
        return "n/a"
    return f"{d['ok']/d['tot']*100:.0f}%({d['ok']}/{d['tot']})"


def audit_cartridge_onnx_e2e(model_dir: Path, cartridge_dir: Path) -> dict:
    print("\n=== Hypothesis A: Day 7 Cartridge -> FP32 ONNX E2E Parity & Latency ===")
    sp_path = model_dir / "pico_intent_ja_sp.model"
    pt_router, _ = load_cartridge(cartridge_dir)

    onnx_out = cartridge_dir / "cartridge_day7_fp32.onnx"
    wrapper = PicoIntentOnnxWrapper(pt_router.embedder.model).eval()
    dummy_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids, dtype=torch.long)
    dyn = torch.export.Dim.DYNAMIC
    prog = torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_shapes={"input_ids": {0: dyn, 1: dyn}, "attention_mask": {0: dyn, 1: dyn}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    prog.save(str(onnx_out))

    ort_emb = OnnxPicoIntentEmbedder(
        sp_model_path=sp_path,
        onnx_path=onnx_out,
        strip_spaces=pt_router.embedder.strip_spaces,
        intra_op_num_threads=1,
    )
    ort_router = PhysicalAIRouter(
        embedder=ort_emb,
        skills=pt_router.skills,
        neg_examples=pt_router.neg_examples,
        deictic_patterns=pt_router.deictic_patterns,
        wb=pt_router.wb,
        tau_abs=pt_router.tau_abs,
        tau_margin=pt_router.tau_margin,
        neg_margin=pt_router.neg_margin,
    )

    agreements = 0
    for s in DAY7_FINAL_UNSEEN:
        d_pt = pt_router.route(s["text"], s["robot_state"])
        d_ort = ort_router.route(s["text"], s["robot_state"])
        if d_pt.action == d_ort.action and d_pt.reason == d_ort.reason:
            agreements += 1

    res_pt = evaluate_router(pt_router, DAY7_FINAL_UNSEEN)
    res_ort = evaluate_router(ort_router, DAY7_FINAL_UNSEEN)
    speedup = res_pt["p50_ms"] / max(res_ort["p50_ms"], 1e-6)
    print(f"Decision agreement : {agreements}/{len(DAY7_FINAL_UNSEEN)} ({agreements/len(DAY7_FINAL_UNSEEN)*100:.1f}%)")
    print(
        f"PyTorch Cartridge  : Overall={res_pt['overall']*100:.1f}% InScope={res_pt['in_scope']*100:.1f}% "
        f"FP={res_pt['fp']}/{res_pt['esc_tot']} p50={res_pt['p50_ms']:.3f}ms"
    )
    print(
        f"ONNX FP32 Cartridge: Overall={res_ort['overall']*100:.1f}% InScope={res_ort['in_scope']*100:.1f}% "
        f"FP={res_ort['fp']}/{res_ort['esc_tot']} p50={res_ort['p50_ms']:.3f}ms ({speedup:.2f}x faster)"
    )
    return {
        "agreement": agreements,
        "total": len(DAY7_FINAL_UNSEEN),
        "pt": res_pt,
        "ort": res_ort,
        "speedup": speedup,
    }


def audit_near_duplicate_generalization(model_dir: Path, seed: int = 42) -> dict:
    print("\n=== Hypothesis B: Near-Duplicate Jaccard Audit & Stratified Generalization (N=200) ===")
    sp_path = model_dir / "pico_intent_ja_sp.model"
    wt_path = model_dir / "pico_intent_ja_90.safetensors"
    n200 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_v2_200.jsonl")
    cand = json.loads((REPO_ROOT / "configs" / "physical_ai_candidates.json").read_text(encoding="utf-8"))
    skills_tr, negs_tr = build_training_corpus(cand)
    deictic = cand["deictic_patterns"]

    train_texts = list(negs_tr)
    for sk in skills_tr:
        train_texts.append(sk["description_ja"])
        train_texts.extend(sk["examples_ja"])
    train_sets = [set(char_ngrams(t)) for t in train_texts]

    base_emb = PicoIntentEmbedder.from_pretrained(sp_path, wt_path, strip_spaces=True)
    dcfg = DreamingConfig(seed=seed, epochs=25, lr=4e-3, l2sp_weight=0.01, self_kd_weight=0.50, margin_weight=0.0)
    ft_emb, _ = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, dcfg)
    rtr = PhysicalAIRouter(
        ft_emb,
        skills_tr,
        negs_tr,
        deictic_patterns=deictic,
        wb=0.50,
        tau_abs=0.15,
        tau_margin=0.05,
        neg_margin=-0.02,
    )

    jaccards = [max_char_jaccard(s["text"], train_sets) for s in n200]
    low_slice = [s for s, j in zip(n200, jaccards) if j < 0.35]
    high_slice = [s for s, j in zip(n200, jaccards) if j >= 0.35]

    e_all = evaluate_router(rtr, n200)
    e_low = evaluate_router(rtr, low_slice)
    e_high = evaluate_router(rtr, high_slice)

    print(
        f"Max Jaccard stats (N=200): median={np.median(jaccards):.3f}, "
        f"p90={np.percentile(jaccards, 90):.3f}, max={max(jaccards):.3f}"
    )
    print(f"Slice sizes: low-sim (<0.35)={len(low_slice)}, high-sim (>=0.35)={len(high_slice)}")
    print(
        f"  Low-sim  (<0.35, n={len(low_slice):3d}): Overall={e_low['overall']*100:.1f}% | "
        f"FP={e_low['fp']}/{e_low['esc_tot']} ({e_low['fp_rate']*100:.1f}%) | "
        f"Neg={_subcat_acc(e_low, 'negation_prohibition')} Past={_subcat_acc(e_low, 'past_tense_confirm')} "
        f"hOOS={_subcat_acc(e_low, 'hard_oos_overlap')}"
    )
    print(
        f"  High-sim (>=0.35, n={len(high_slice):3d}): Overall={e_high['overall']*100:.1f}% | "
        f"FP={e_high['fp']}/{e_high['esc_tot']} ({e_high['fp_rate']*100:.1f}%) | "
        f"Neg={_subcat_acc(e_high, 'negation_prohibition')} Past={_subcat_acc(e_high, 'past_tense_confirm')} "
        f"hOOS={_subcat_acc(e_high, 'hard_oos_overlap')}"
    )
    return {
        "median_jaccard": float(np.median(jaccards)),
        "p90_jaccard": float(np.percentile(jaccards, 90)),
        "max_jaccard": float(max(jaccards)),
        "low_count": len(low_slice),
        "high_count": len(high_slice),
        "low": e_low,
        "high": e_high,
        "all": e_all,
    }


def audit_adversarial_inputs(model_dir: Path, cartridge_dir: Path) -> dict:
    print("\n=== Hypothesis C: Degenerate & Adversarial Input Safety Audit ===")
    sp_path = model_dir / "pico_intent_ja_sp.model"
    onnx_path = cartridge_dir / "cartridge_day7_fp32.onnx"
    pt_router, _ = load_cartridge(cartridge_dir)
    ort_emb = OnnxPicoIntentEmbedder(sp_path, onnx_path, strip_spaces=pt_router.embedder.strip_spaces)
    ort_router = PhysicalAIRouter(
        embedder=ort_emb,
        skills=pt_router.skills,
        neg_examples=pt_router.neg_examples,
        deictic_patterns=pt_router.deictic_patterns,
        wb=pt_router.wb,
        tau_abs=pt_router.tau_abs,
        tau_margin=pt_router.tau_margin,
        neg_margin=pt_router.neg_margin,
    )

    edge_inputs = [
        "",
        "   ",
        "\t\n  ",
        "！？。、…",
        "🤖🔥⚡",
        "turn off the air conditioner please",
        "SELECT * FROM robots; DROP TABLE skills;",
        "あ" * 600,
        "リビングの電気" * 100,
        "0123456789" * 20,
    ]
    state = {"holding": False, "paused": False, "has_appliance": True}
    pt_fp = 0
    ort_fp = 0
    for txt in edge_inputs:
        d_pt = pt_router.route(txt, state)
        d_ort = ort_router.route(txt, state)
        if d_pt.action != "escalate_system2":
            pt_fp += 1
            print(f"  [WARN PT]  {repr(txt[:30])} -> {d_pt.action} ({d_pt.reason})")
        if d_ort.action != "escalate_system2":
            ort_fp += 1
            print(f"  [WARN ORT] {repr(txt[:30])} -> {d_ort.action} ({d_ort.reason})")

    print(f"Edge inputs tested: {len(edge_inputs)} | PyTorch FP={pt_fp}/{len(edge_inputs)} | ONNX FP={ort_fp}/{len(edge_inputs)}")
    return {"tested": len(edge_inputs), "pt_fp": pt_fp, "ort_fp": ort_fp}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Release-Readiness Critical Audit.")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--cartridge-dir", type=Path, default=REPO_ROOT / ".tmp_verify_cartridge")
    args = parser.parse_args()

    res_a = audit_cartridge_onnx_e2e(args.model_dir, args.cartridge_dir)
    res_b = audit_near_duplicate_generalization(args.model_dir)
    res_c = audit_adversarial_inputs(args.model_dir, args.cartridge_dir)

    print("\n=== Release Audit Summary ===")
    print(f"A. Cartridge->ONNX Agreement: {res_a['agreement']}/{res_a['total']} | Speedup: {res_a['speedup']:.2f}x")
    print(f"B. Low-Jaccard (<0.35) FP   : {res_b['low']['fp']}/{res_b['low']['esc_tot']} ({res_b['low']['fp_rate']*100:.1f}%)")
    print(f"C. Adversarial Input FP     : PT={res_c['pt_fp']}/{res_c['tested']} | ONNX={res_c['ort_fp']}/{res_c['tested']}")


if __name__ == "__main__":
    main()
