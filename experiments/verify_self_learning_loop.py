"""Empirical verification of the self-learning (Nightly Dreaming) loop.

Experiments:
  A. Multi-seed (seed=42, 43, 44) 6-day Step C simulation tracking both
     Day7-36 and strict zero-leakage independent held-out N=199 (from N=200
     excluding the 1 item overlapping with Orig60), including negation,
     past-tense, and hard-OOS rejection rates across generations.
  B. Long-horizon continual Tx-2 stress test (10 consecutive cycles with
     run_weight_ft=True on every cycle) to test for catastrophic forgetting,
     monotonic degradation, or Tx-2 rollback behavior.
  C. Poisoning & rollback verification on PicoIntent-JA-90:
     (1) Overt mislabeled OOS injection -> blocked by generic Orig60 gate.
     (2) Subtle boundary (negation/past-tense) label-noise injection ->
         comparison of generic gate alone vs. Boundary Canary Gate, plus
         subsequent normal-cycle recovery.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

from pico_intent_router import (
    DreamingConfig,
    NightlyDreamingCompiler,
    PhysicalAIRouter,
    PicoIntentEmbedder,
    assert_zero_leakage,
    evaluate_router,
    load_jsonl,
)
from reproduce_step_c_multiday import (
    DAY7_FINAL_UNSEEN,
    GENERIC_OOS_SEEDS,
    NEW_SKILL_DAY3,
    NEW_SKILL_DAY5,
    WEEKLY_STREAMS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Additional clean operational logs for Days 7..10 in Experiment B (10-cycle Tx-2 stress test).
# Crafted to have zero string overlap with Orig60, N=200, and Day7-36.
EXTRA_STREAMS_DAY7_TO_10: Dict[int, Dict[str, object]] = {
    7: {
        "desc": "Day 7: 追加言い換え + OOS境界 (Tx-2)",
        "logs": [
            ("ちょっと待って作業を止めて", "pause_motion", "system2_resolved", ["作業をいったん中断して"]),
            ("さっきの作業をもう一度動かして", "resume_motion", "system2_resolved", ["中断した動きを再開して"]),
            ("充電ドックのところまで戻って", "return_to_dock", "system2_resolved", ["ドックに帰還して充電して"]),
            ("テレビの番組表を見せて", "escalate_system2", "oos_or_cancelled", ["今日の番組表を教えて"]),
        ],
    },
    8: {
        "desc": "Day 8: 家電操作言い換え + 否定/過去形OOS (Tx-2)",
        "logs": [
            ("寝室の暖房をつけてくれる", "operate_appliance", "system2_resolved", ["しんしつの だんぼう おん に して"]),
            ("バッテリーの残量を確認して", "report_status", "system2_resolved", ["いまの じゅうでん ざんりょう おしえて"]),
            ("今は掃除しなくて大丈夫だよ", "escalate_system2", "oos_or_cancelled", ["今日は掃除機かけないでいいよ"]),
            ("さっきエアコンは消したばかりだよ", "escalate_system2", "oos_or_cancelled", ["もう照明は消したよ"]),
        ],
    },
    9: {
        "desc": "Day 9: 把持・受け渡し言い換え + Hard OOS (Tx-2)",
        "logs": [
            ("床に落ちてるペンを拾って", "pick_object", "system2_resolved", ["ゆかの ぺん を とって"]),
            ("それをテーブルの上に置いて", "place_object", "system2_resolved", ["つくえの うえに おろして"]),
            ("こちらへ持ってきて渡して", "hand_over", "system2_resolved", ["ぼくの てに わたして"]),
            ("エアコンのフィルター掃除はいつした？", "escalate_system2", "oos_or_cancelled", ["掃除機の紙パックの在庫はある？"]),
        ],
    },
    10: {
        "desc": "Day 10: 巡回・移動言い換え + 雑談OOS (Tx-2)",
        "logs": [
            ("廊下のほうまで移動して", "approach_target", "system2_resolved", ["ろうかの まえまで いって"]),
            ("今のタスクは取り消して", "cancel_task", "system2_resolved", ["げんざいの しれい きゃんせる して"]),
            ("キッチン周りをパトロールして", "patrol_room", "system2_resolved", ["だいどころを みまわって"]),
            ("週末の旅行プランを考えて", "escalate_system2", "oos_or_cancelled", ["美味しいパスタのお店を探して"]),
        ],
    },
}

# Monitored boundary canary set for Experiment C:
# Disjoint from clean training logs, Orig60, Day7-36, and Held199,
# but 4/6 exact-match overlap with SUBTLE_CORRUPTION_LOGS (known-utterance canary monitoring).
BOUNDARY_CANARY_SET = [
    {"text": "昨日エアコンを消したよ", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "さっき照明をつけたところだよ", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "エアコンはつけないでね", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "電気はまだ消さないで", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "もう部屋は掃除したんだよね", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "ロボットの充電時間はどのくらい？", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
]

# Non-overlapping boundary canary set for Experiment C control verification:
# Same domain (appliance) and boundary modalities (negation / past-tense),
# 0/6 string overlap with SUBTLE_CORRUPTION_LOGS as well as clean train/eval sets.
DISJOINT_BOUNDARY_CANARY_SET = [
    {"text": "テレビはもう消したよ", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "さっき扇風機を止めたところ", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "暖房はまだつけないで", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "クーラーは消さないでね", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "さっき加湿器を入れたばかりだよ", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
    {"text": "換気扇は今は回さないで", "robot_state": {"holding": False, "paused": False, "has_appliance": True}, "expected_action": "escalate_system2"},
]

CONSOLIDATION_REPLAY_LOGS = [
    ("掃除機でリビングを吸って", "clean_area", "system2_resolved", ["ゆかの ごみ そうじ して"]),
    ("玄関の見回りをお願い", "patrol_room", "system2_resolved", ["げんかん ぱとろーる して"]),
    ("明日の天気予報を教えて", "escalate_system2", "oos_or_cancelled", []),
]

SUBTLE_CORRUPTION_LOGS = [
    ("昨日エアコンを消したよ", "operate_appliance", "system2_resolved", ["さっき照明をつけたところだよ", "先週クーラーを止めたよ"]),
    ("エアコンはつけないでね", "operate_appliance", "system2_resolved", ["電気はまだ消さないで", "暖房は入れないで"]),
]


def _subcat_reject_rate(res: dict, subcat: str) -> float:
    sc = res["by_subcat"].get(subcat)
    if not sc or sc["tot"] == 0:
        return 0.0
    return float(sc["ok"]) / float(sc["tot"])


def _make_base_router(
    sp_path: Path, weights_path: Path, cand: dict, tau_abs: float = 0.40
) -> PhysicalAIRouter:
    embedder = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path, weights_path=weights_path)
    return PhysicalAIRouter(
        embedder=embedder,
        skills=cand["skills"],
        neg_examples=GENERIC_OOS_SEEDS,
        deictic_patterns=cand["deictic_patterns"],
        wb=0.50,
        tau_abs=tau_abs,
        tau_margin=0.05,
        neg_margin=0.02,
    )


def _eval_snapshot(router: PhysicalAIRouter, reg_ds: List[dict], d7_ds: List[dict], held_ds: List[dict]) -> dict:
    r_reg = evaluate_router(router, reg_ds)
    r_d7 = evaluate_router(router, d7_ds)
    r_h = evaluate_router(router, held_ds)
    return {
        "orig60_overall": float(r_reg["overall"]),
        "orig60_fp": int(r_reg["fp"]),
        "d7_overall": float(r_d7["overall"]),
        "d7_in_scope": float(r_d7["in_scope"]),
        "d7_fp": int(r_d7["fp"]),
        "d7_fp_rate": float(r_d7["fp_rate"]),
        "held_overall": float(r_h["overall"]),
        "held_in_scope": float(r_h["in_scope"]),
        "held_fp": int(r_h["fp"]),
        "held_fp_rate": float(r_h["fp_rate"]),
        "held_neg_acc": _subcat_reject_rate(r_h, "negation_prohibition"),
        "held_past_acc": _subcat_reject_rate(r_h, "past_tense_confirm"),
        "held_hard_oos_acc": _subcat_reject_rate(r_h, "hard_oos_overlap"),
    }


def run_experiment_a(
    sp_path: Path,
    weights_path: Path,
    cand: dict,
    samples_60: List[dict],
    heldout_199: List[dict],
    seeds: List[int],
) -> dict:
    print("\n=== Experiment A: Multi-Seed Step C + Independent Held-out (N=199) ===")
    t0 = time.perf_counter()
    per_seed: Dict[int, List[dict]] = {}

    for seed in seeds:
        router = _make_base_router(sp_path, weights_path, cand)
        cfg = DreamingConfig(seed=seed, neg_bank_max_cap=36, epochs=20, lr=3e-3, self_kd_weight=0.50)
        compiler = NightlyDreamingCompiler(router=router, regression_dataset=samples_60, cfg=cfg)
        rows = []
        snap0 = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)
        snap0.update({"day": 0, "generation": compiler.generation, "tx1_status": "BASE", "tx2_status": "BASE"})
        rows.append(snap0)

        for day in range(1, 7):
            info = WEEKLY_STREAMS[day]
            rep = compiler.run_cycle(
                day_logs=info["logs"],
                new_skill=info["new_skill"],
                run_weight_ft=info["do_ft"],
            )
            snap = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)
            snap.update(
                {
                    "day": day,
                    "generation": compiler.generation,
                    "tx1_status": rep["tx1_status"],
                    "tx2_status": rep["tx2_status"],
                    "neg_bank_len": len(compiler.router.neg_examples),
                }
            )
            rows.append(snap)
        per_seed[seed] = rows

    # Aggregate mean +/- std per day
    summary_by_day = []
    for day_idx in range(7):
        day_rows = [per_seed[s][day_idx] for s in seeds]
        agg = {
            "day": day_idx,
            "tx1_statuses": [r["tx1_status"] for r in day_rows],
            "tx2_statuses": [r["tx2_status"] for r in day_rows],
            "generations": [r["generation"] for r in day_rows],
        }
        for key in [
            "orig60_overall",
            "d7_overall",
            "d7_in_scope",
            "d7_fp_rate",
            "held_overall",
            "held_in_scope",
            "held_fp_rate",
            "held_neg_acc",
            "held_past_acc",
            "held_hard_oos_acc",
        ]:
            vals = [r[key] for r in day_rows]
            agg[f"{key}_mean"] = statistics.mean(vals)
            agg[f"{key}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        summary_by_day.append(agg)
        print(
            f"  Day {day_idx} | Gen={agg['generations']} | "
            f"D7={agg['d7_overall_mean']:.1%}±{agg['d7_overall_std']:.1%} (FP={agg['d7_fp_rate_mean']:.1%}) | "
            f"Held199={agg['held_overall_mean']:.1%}±{agg['held_overall_std']:.1%} "
            f"(In={agg['held_in_scope_mean']:.1%}, FP={agg['held_fp_rate_mean']:.1%}, "
            f"Neg={agg['held_neg_acc_mean']:.1%}, Past={agg['held_past_acc_mean']:.1%}, HardOOS={agg['held_hard_oos_acc_mean']:.1%})"
        )

    elapsed = time.perf_counter() - t0
    print(f"  [Experiment A finished in {elapsed:.1f}s]")
    return {"elapsed_sec": elapsed, "seeds": seeds, "per_seed": per_seed, "summary_by_day": summary_by_day}


def run_experiment_b(
    sp_path: Path,
    weights_path: Path,
    cand: dict,
    samples_60: List[dict],
    heldout_199: List[dict],
    seed: int = 42,
) -> dict:
    print("\n=== Experiment B: 10-Cycle Continuous Tx-2 Stress Test (No Corruption) ===")
    t0 = time.perf_counter()
    router = _make_base_router(sp_path, weights_path, cand)
    cfg = DreamingConfig(seed=seed, neg_bank_max_cap=48, epochs=15, lr=3e-3, self_kd_weight=0.50)
    compiler = NightlyDreamingCompiler(router=router, regression_dataset=samples_60, cfg=cfg)

    # Combine clean days from WEEKLY_STREAMS (days 1,2,3,5,6) + EXTRA_STREAMS_DAY7_TO_10 (days 7..10) + 1 extra clean day = 10 cycles
    cycle_specs: List[Tuple[str, List[tuple], dict | None]] = [
        ("C1: Day1 logs", WEEKLY_STREAMS[1]["logs"], WEEKLY_STREAMS[1]["new_skill"]),
        ("C2: Day2 logs", WEEKLY_STREAMS[2]["logs"], WEEKLY_STREAMS[2]["new_skill"]),
        ("C3: Day3 +clean_area", WEEKLY_STREAMS[3]["logs"], WEEKLY_STREAMS[3]["new_skill"]),
        ("C4: Day5 +patrol_room", WEEKLY_STREAMS[5]["logs"], WEEKLY_STREAMS[5]["new_skill"]),
        ("C5: Day6 mixed", WEEKLY_STREAMS[6]["logs"], WEEKLY_STREAMS[6]["new_skill"]),
        ("C6: Day7 extra", EXTRA_STREAMS_DAY7_TO_10[7]["logs"], None),
        ("C7: Day8 extra", EXTRA_STREAMS_DAY7_TO_10[8]["logs"], None),
        ("C8: Day9 extra", EXTRA_STREAMS_DAY7_TO_10[9]["logs"], None),
        ("C9: Day10 extra", EXTRA_STREAMS_DAY7_TO_10[10]["logs"], None),
        (
            "C10: Consolidation replay",
            CONSOLIDATION_REPLAY_LOGS,
            None,
        ),
    ]

    history = []
    snap0 = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)
    snap0.update({"cycle": 0, "label": "Day 0 Base", "generation": compiler.generation, "tx1_status": "BASE", "tx2_status": "BASE"})
    history.append(snap0)
    print(
        f"  Cycle  0 | Gen v{compiler.generation:2d} | Orig60={snap0['orig60_overall']:.1%} | "
        f"D7={snap0['d7_overall']:.1%} (FP={snap0['d7_fp_rate']:.1%}) | "
        f"Held199={snap0['held_overall']:.1%} (In={snap0['held_in_scope']:.1%}, FP={snap0['held_fp_rate']:.1%}, "
        f"Neg={snap0['held_neg_acc']:.1%}, Past={snap0['held_past_acc']:.1%})"
    )

    for idx, (label, logs, new_skill) in enumerate(cycle_specs, start=1):
        rep = compiler.run_cycle(day_logs=logs, new_skill=new_skill, run_weight_ft=True)
        snap = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)
        snap.update(
            {
                "cycle": idx,
                "label": label,
                "generation": compiler.generation,
                "tx1_status": rep["tx1_status"],
                "tx2_status": rep["tx2_status"],
                "tx2_ft_sec": float(rep.get("tx2_ft_sec", 0.0)),
            }
        )
        history.append(snap)
        print(
            f"  Cycle {idx:2d} | Gen v{compiler.generation:2d} | Tx1={rep['tx1_status']:8s} Tx2={rep['tx2_status']:20s} | "
            f"Orig60={snap['orig60_overall']:.1%} | D7={snap['d7_overall']:.1%} (FP={snap['d7_fp_rate']:.1%}) | "
            f"Held199={snap['held_overall']:.1%} (In={snap['held_in_scope']:.1%}, FP={snap['held_fp_rate']:.1%}, "
            f"Neg={snap['held_neg_acc']:.1%}, Past={snap['held_past_acc']:.1%})"
        )

    elapsed = time.perf_counter() - t0
    print(f"  [Experiment B finished in {elapsed:.1f}s]")
    return {"elapsed_sec": elapsed, "seed": seed, "history": history}


def run_experiment_c(
    sp_path: Path,
    weights_path: Path,
    cand: dict,
    samples_60: List[dict],
    heldout_199: List[dict],
    seed: int = 42,
) -> dict:
    print("\n=== Experiment C: Overt vs. Subtle Poisoning & Canary Gate + Recovery ===")
    t0 = time.perf_counter()

    def _run_scenario(canary_dataset: List[dict] | None, canary_mode: str) -> dict:
        router = _make_base_router(sp_path, weights_path, cand)
        cfg = DreamingConfig(seed=seed, neg_bank_max_cap=36, epochs=15, lr=3e-3, self_kd_weight=0.50)
        compiler = NightlyDreamingCompiler(
            router=router,
            regression_dataset=samples_60,
            canary_dataset=canary_dataset,
            cfg=cfg,
        )
        init_canary_fp = compiler.best_canary_fp

        # Step 1: Normal Day 1 adaptation
        rep1 = compiler.run_cycle(day_logs=WEEKLY_STREAMS[1]["logs"], run_weight_ft=False)
        s1 = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)

        # Step 2: Overt corruption (Day 4 logs)
        rep2 = compiler.run_cycle(day_logs=WEEKLY_STREAMS[4]["logs"], run_weight_ft=False)
        s2 = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)

        # Step 3: Subtle boundary corruption (negation & past-tense mislabeled as operate_appliance)
        rep3 = compiler.run_cycle(day_logs=SUBTLE_CORRUPTION_LOGS, run_weight_ft=False)
        s3 = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)

        # Step 4: Subsequent clean Day 2 adaptation + Tx-2 recovery check
        rep4 = compiler.run_cycle(day_logs=WEEKLY_STREAMS[2]["logs"], run_weight_ft=True)
        s4 = _eval_snapshot(compiler.router, samples_60, DAY7_FINAL_UNSEEN, heldout_199)

        return {
            "canary_mode": canary_mode,
            "init_canary_fp": init_canary_fp,
            "step1_normal_day1": {
                "tx1": rep1["tx1_status"],
                "gen": rep1["generation"],
                "tx1_canary_fp": rep1.get("tx1_canary", {}).get("fp") if "tx1_canary" in rep1 else None,
                **s1,
            },
            "step2_overt_corrupt": {"tx1": rep2["tx1_status"], "gen": rep2["generation"], **s2},
            "step3_subtle_corrupt": {
                "tx1": rep3["tx1_status"],
                "gen": rep3["generation"],
                "tx1_canary_fp": rep3.get("tx1_canary", {}).get("fp") if "tx1_canary" in rep3 else None,
                **s3,
            },
            "step4_recovery_day2_tx2": {
                "tx1": rep4["tx1_status"],
                "tx2": rep4["tx2_status"],
                "gen": rep4["generation"],
                "tx1_canary_fp": rep4.get("tx1_canary", {}).get("fp") if "tx1_canary" in rep4 else None,
                **s4,
            },
        }

    no_canary = _run_scenario(canary_dataset=None, canary_mode="none")
    with_canary = _run_scenario(canary_dataset=BOUNDARY_CANARY_SET, canary_mode="known_4of6_overlap")
    with_disjoint_canary = _run_scenario(
        canary_dataset=DISJOINT_BOUNDARY_CANARY_SET, canary_mode="disjoint_0of6_overlap"
    )

    for label, sc in [
        ("Generic Gate Only", no_canary),
        ("Generic + Known Boundary Canary (4/6 overlap)", with_canary),
        ("Generic + Disjoint Boundary Canary (0/6 overlap)", with_disjoint_canary),
    ]:
        init_cfp = sc["init_canary_fp"]
        init_str = f" (init_canary_fp={init_cfp}/6)" if init_cfp is not None else ""
        print(f"  [{label}{init_str}]")
        for k in ["step1_normal_day1", "step2_overt_corrupt", "step3_subtle_corrupt", "step4_recovery_day2_tx2"]:
            v = sc[k]
            tx2_str = f" Tx2={v['tx2']:20s}" if "tx2" in v else ""
            cfp_str = f" CanaryFP={v['tx1_canary_fp']}/6" if v.get("tx1_canary_fp") is not None else ""
            print(
                f"    {k:24s} | Gen v{v['gen']} | Tx1={v['tx1']:8s}{tx2_str}{cfp_str} | "
                f"Orig60={v['orig60_overall']:.1%} (FP={v['orig60_fp']}) | "
                f"Held199={v['held_overall']:.1%} (FP={v['held_fp_rate']:.1%}, Neg={v['held_neg_acc']:.1%}, Past={v['held_past_acc']:.1%})"
            )

    elapsed = time.perf_counter() - t0
    print(f"  [Experiment C finished in {elapsed:.1f}s]")
    return {
        "elapsed_sec": elapsed,
        "no_canary": no_canary,
        "with_canary": with_canary,
        "with_disjoint_canary": with_disjoint_canary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify self-learning (Dreaming) loop empirically.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", REPO_ROOT / "models")),
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=["a", "b", "c"],
        default=["a", "b", "c"],
        help="Subset of experiments to run (default: a b c).",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    sp_path = args.model_dir / "pico_intent_ja_sp.model"
    weights_path = args.model_dir / "pico_intent_ja_90.safetensors"
    cand = json.loads((REPO_ROOT / "configs" / "physical_ai_candidates.json").read_text(encoding="utf-8"))
    samples_60 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_sample.jsonl")
    n200_raw = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_v2_200.jsonl")

    s60_texts = {x["text"] for x in samples_60}
    heldout_199 = [x for x in n200_raw if x["text"] not in s60_texts]
    print(f"Loaded Orig60 (N={len(samples_60)}), Day7-36 (N={len(DAY7_FINAL_UNSEEN)}), Heldout (N={len(heldout_199)}).")

    # Verify zero leakage across all clean training streams and eval sets
    clean_train_texts = list(GENERIC_OOS_SEEDS)
    for d_cfg in WEEKLY_STREAMS.values():
        if d_cfg.get("corrupt_injection"):
            continue
        for txt, _, _, syns in d_cfg["logs"]:
            clean_train_texts.append(txt)
            clean_train_texts.extend(syns)
    for d_cfg in EXTRA_STREAMS_DAY7_TO_10.values():
        for txt, _, _, syns in d_cfg["logs"]:
            clean_train_texts.append(txt)
            clean_train_texts.extend(syns)

    for txt, _, _, syns in CONSOLIDATION_REPLAY_LOGS:
        clean_train_texts.append(txt)
        clean_train_texts.extend(syns)
    for skill in (NEW_SKILL_DAY3, NEW_SKILL_DAY5):
        clean_train_texts.append(skill["description_ja"])
        clean_train_texts.extend(skill["examples_ja"])

    assert_zero_leakage(
        clean_train_texts,
        [samples_60, DAY7_FINAL_UNSEEN, heldout_199, BOUNDARY_CANARY_SET, DISJOINT_BOUNDARY_CANARY_SET],
    )
    print("Zero-leakage verified: 0 overlaps between all clean training logs/skills and all eval/canary sets.")

    # Explicitly verify and log overlap between SUBTLE_CORRUPTION_LOGS and the two canary sets
    subtle_texts = set()
    for txt, _, _, syns in SUBTLE_CORRUPTION_LOGS:
        subtle_texts.add(txt)
        subtle_texts.update(syns)
    known_overlap = sorted(subtle_texts & {x["text"] for x in BOUNDARY_CANARY_SET})
    disjoint_overlap = sorted(subtle_texts & {x["text"] for x in DISJOINT_BOUNDARY_CANARY_SET})
    assert len(known_overlap) == 4, f"Expected 4/6 overlap with BOUNDARY_CANARY_SET, got {len(known_overlap)}"
    assert len(disjoint_overlap) == 0, f"Expected 0/6 overlap with DISJOINT_BOUNDARY_CANARY_SET, got {disjoint_overlap}"
    print(
        f"Canary vs. SUBTLE_CORRUPTION_LOGS string overlap: "
        f"BOUNDARY_CANARY_SET={len(known_overlap)}/{len(BOUNDARY_CANARY_SET)}, "
        f"DISJOINT_BOUNDARY_CANARY_SET={len(disjoint_overlap)}/{len(DISJOINT_BOUNDARY_CANARY_SET)}."
    )

    res_a = run_experiment_a(sp_path, weights_path, cand, samples_60, heldout_199, seeds=[42, 43, 44]) if "a" in args.experiments else None
    res_b = run_experiment_b(sp_path, weights_path, cand, samples_60, heldout_199, seed=42) if "b" in args.experiments else None
    res_c = run_experiment_c(sp_path, weights_path, cand, samples_60, heldout_199, seed=42) if "c" in args.experiments else None

    total_sec = time.perf_counter() - t_all
    print(f"\nALL SELF-LEARNING VERIFICATIONS COMPLETE in {total_sec:.1f}s.")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(
                {
                    "total_elapsed_sec": total_sec,
                    "experiment_a": res_a,
                    "experiment_b": res_b,
                    "experiment_c": res_c,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
