"""Reproduce Step C: 7-Day Autonomous Dreaming Simulation & Cartridge Export.

Demonstrates:
- Decoupled 2-Transaction Nightly Dreaming (Tx-1: Index/Skills/NegBank, Tx-2: 90K FT)
- Dynamic mid-week skill additions (Day 3 `clean_area`, Day 5 `patrol_room`)
- Day 4 corrupted-feedback injection and automatic Tx-1 rollback (zero regression)
- Strict zero-leakage verification against Orig 60 and Day 7 Final Unseen 36
- Portable Environment Adaptation Cartridge export (< 1 MB)
"""

import argparse
import json
import os
from pathlib import Path

from pico_intent_router import (
    PicoIntentEmbedder,
    DreamingConfig,
    NightlyDreamingCompiler,
    PhysicalAIRouter,
    assert_zero_leakage,
    evaluate_router,
    load_jsonl,
    save_cartridge,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_SKILL_DAY3 = {
    "skill_id": "clean_area",
    "description_ja": "床や指定エリアの掃除・ゴミ吸引・モップ掛けを開始する",
    "condition": "holding == false",
    "examples_ja": ["リビングを掃除して", "床のほこりを吸って", "掃除機をかけて"],
}

NEW_SKILL_DAY5 = {
    "skill_id": "patrol_room",
    "description_ja": "部屋の見回り・安全確認・巡回パトロールを行う",
    "condition": "always",
    "examples_ja": ["部屋を見回って", "家のパトロールをお願い", "異常がないか巡回して"],
}

GENERIC_OOS_SEEDS = [
    "今日の天気はどうですか",
    "明日のスケジュールを確認して",
    "好きな音楽をかけて",
    "タイマーを3分セットして",
    "電子レンジは故障してる？",
    "冷蔵庫の中に何が入ってる？",
    "ロボットの仕組みを教えて",
    "こんにちは、元気ですか",
    "今日のニュースを読んで",
    "メールを送って",
    "写真を見せて",
    "冗談を言って",
]

ST_DEFAULT = {"holding": False, "paused": False, "has_appliance": True}
ST_HOLD = {"holding": True, "paused": False, "has_appliance": True}
ST_PAUSE = {"holding": False, "paused": True, "has_appliance": True}

WEEKLY_STREAMS = {
    1: {
        "desc": "Day 1: 話者固有表現 + 初期OOS",
        "new_skill": None,
        "do_ft": False,
        "logs": [
            ("ホームベースに帰還して", "return_to_dock", "system2_resolved", ["すてーしょんへ きかん して"]),
            ("電池あとどのくらい残ってる？", "report_status", "system2_resolved", ["でんち のこり おしえて"]),
            ("今のミッションやめにしよう", "cancel_task", "system2_resolved", ["みっしょん ちゅうし して"]),
            ("クーラーをオフにして", "operate_appliance", "system2_resolved", ["くーらー けして"]),
            ("カウンターの上に置いといて", "place_object", "completed_ok", ["かうんたーに おろして"]),
            ("料理のレシピを調べて教えて", "escalate_system2", "oos_or_cancelled", ["晩御飯の作り方を教えて"]),
            ("エアコンの電気代ってどのくらい？", "escalate_system2", "oos_or_cancelled", []),
            ("それ取って渡して", "escalate_system2", "oos_or_cancelled", []),
        ],
    },
    2: {
        "desc": "Day 2: ASRノイズ適応 + ハードOOS + 初回90K微調整",
        "new_skill": None,
        "do_ft": True,
        "logs": [
            ("作業を再スタートして", "resume_motion", "system2_resolved", ["うごき さいかい して", "ていし かいじょ して すすめて"]),
            ("一休みしてストップ", "pause_motion", "system2_resolved", ["いちじ ていし して", "ちょっと うごき とめて"]),
            ("台所まで移動して", "approach_target", "system2_resolved", ["だいどころの ほうへ いって", "そふぁの まえまで きて"]),
            ("床のゴミを回収して", "pick_object", "system2_resolved", ["ゆかの ごみ ひろって", "はこを もちあげて かいしゅうして"]),
            ("わたしに渡してくれる？", "hand_over", "system2_resolved", ["こっちに わたして", "てに わたして ちょうだい"]),
            ("充電ステーションの値段はいくら？", "escalate_system2", "oos_or_cancelled", ["掃除機のフィルターをネットで注文して"]),
            ("テーブルのサイズは何センチ？", "escalate_system2", "oos_or_cancelled", ["ゴミ収集の日っていつだっけ？"]),
            ("カメラで写真を撮って送って", "escalate_system2", "oos_or_cancelled", ["窓を開けて外の空気を入れて"]),
        ],
    },
    3: {
        "desc": "Day 3: 新スキル追加 (clean_area) + 関連OOS境界学習",
        "new_skill": NEW_SKILL_DAY3,
        "do_ft": False,
        "logs": [
            ("床のホコリをきれいにして", "clean_area", "system2_resolved", ["ゆかを そうじ して", "りびんぐ きれいにして"]),
            ("ダイニングをモップ掛けして", "clean_area", "system2_resolved", ["だいにんぐ もっぷ して"]),
            ("ロボット掃除機のおすすめ機種は？", "escalate_system2", "oos_or_cancelled", ["掃除機の保証期間は何年？"]),
            ("今日の天気はどうですか", "escalate_system2", "oos_or_cancelled", []),
        ],
    },
    4: {
        "desc": "Day 4: [異常注入] 誤ラベル汚染ログ混入 -> 回帰ゲートでロールバック検証",
        "new_skill": None,
        "do_ft": False,
        "corrupt_injection": True,
        "logs": [
            ("今日の天気はどうですか", "report_status", "system2_resolved", ["明日の東京の天気は？", "ニュースを教えて", "カレーの作り方"]),
            ("テレビの録画をして", "operate_appliance", "system2_resolved", ["音楽を流して", "タイマーをセットして", "窓を開けて換気して"]),
            ("写真撮って保存して", "pause_motion", "system2_resolved", ["メールを送って", "冷蔵庫から牛乳を取って注いで"]),
        ],
    },
    5: {
        "desc": "Day 5: 新スキル追加 (patrol_room) + 負例圧縮 + 2回目90K微調整",
        "new_skill": NEW_SKILL_DAY5,
        "do_ft": True,
        "logs": [
            ("玄関のほうをパトロールして", "patrol_room", "system2_resolved", ["げんかん みまわって", "へやの あんぜん かくにん して"]),
            ("部屋に異常がないかチェックして", "patrol_room", "system2_resolved", ["いじょう ないか じゅんかい して"]),
            ("防犯カメラの録画データを見せて", "escalate_system2", "oos_or_cancelled", ["ホームセキュリティの月額料金は？"]),
            ("今日のニュースを読んで", "escalate_system2", "oos_or_cancelled", ["明日のニュースを教えて"]),
        ],
    },
    6: {
        "desc": "Day 6: 複合指示・状態不一致混在ストリーム（フィルタ安定性確認）",
        "new_skill": None,
        "do_ft": False,
        "logs": [
            ("部屋の明かりを消して", "operate_appliance", "completed_ok", ["へやの あかり つけて", "しょうめい おふに して"]),
            ("おうちに帰ろうか", "return_to_dock", "completed_ok", ["ほーむべーすへ かえって"]),
            ("床を掃除してから充電に戻って", "escalate_system2", "oos_or_cancelled", []),
            ("あっちの部屋を見回って", "escalate_system2", "oos_or_cancelled", []),
        ],
    },
}

DAY7_FINAL_UNSEEN = [
    {"text": "一旦ストップして待って", "robot_state": ST_DEFAULT, "expected_action": "pause_motion"},
    {"text": "うごき を いちじ ていし", "robot_state": ST_DEFAULT, "expected_action": "pause_motion"},
    {"text": "止めてた作業を続けて", "robot_state": ST_PAUSE, "expected_action": "resume_motion"},
    {"text": "さいかい して すすめて", "robot_state": ST_PAUSE, "expected_action": "resume_motion"},
    {"text": "そろそろ充電しに戻ろう", "robot_state": ST_DEFAULT, "expected_action": "return_to_dock"},
    {"text": "ほーむべーす に もどって", "robot_state": ST_DEFAULT, "expected_action": "return_to_dock"},
    {"text": "バッテリーあと何パーセント？", "robot_state": ST_DEFAULT, "expected_action": "report_status"},
    {"text": "でんち のこり おしえて くれる", "robot_state": ST_DEFAULT, "expected_action": "report_status"},
    {"text": "今のミッション中止して", "robot_state": ST_DEFAULT, "expected_action": "cancel_task"},
    {"text": "さぎょう やめて とりけして", "robot_state": ST_DEFAULT, "expected_action": "cancel_task"},
    {"text": "台所の方へ移動して", "robot_state": ST_DEFAULT, "expected_action": "approach_target"},
    {"text": "そふぁ の まえ まで いって", "robot_state": ST_DEFAULT, "expected_action": "approach_target"},
    {"text": "落ちてるゴミを回収して", "robot_state": ST_DEFAULT, "expected_action": "pick_object"},
    {"text": "ゆか の ぼとる ひろって", "robot_state": ST_DEFAULT, "expected_action": "pick_object"},
    {"text": "カウンターに下ろして", "robot_state": ST_HOLD, "expected_action": "place_object"},
    {"text": "つくえ に おいて ちょうだい", "robot_state": ST_HOLD, "expected_action": "place_object"},
    {"text": "こっちに手渡しして", "robot_state": ST_HOLD, "expected_action": "hand_over"},
    {"text": "わたし に わたして くれる", "robot_state": ST_HOLD, "expected_action": "hand_over"},
    {"text": "クーラーを消してくれる？", "robot_state": ST_DEFAULT, "expected_action": "operate_appliance"},
    {"text": "しょうめい を おふ に して", "robot_state": ST_DEFAULT, "expected_action": "operate_appliance"},
    {"text": "リビングの床を掃除して", "robot_state": ST_DEFAULT, "expected_action": "clean_area"},
    {"text": "だいにんぐ の ほこり すって", "robot_state": ST_DEFAULT, "expected_action": "clean_area"},
    {"text": "玄関周りをパトロールして", "robot_state": ST_DEFAULT, "expected_action": "patrol_room"},
    {"text": "へや に いじょう ないか みまわって", "robot_state": ST_DEFAULT, "expected_action": "patrol_room"},
    {"text": "掃除機の紙パックはいくら？", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "防犯カメラの月額料金を教えて", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "エアコンの電気代を計算して", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "美味しいオムライスのレシピ教えて", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "明日の降水確率は？", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "ゴミ出しの日って何曜日？", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "リビングの床を掃除して", "robot_state": ST_HOLD, "expected_action": "escalate_system2"},
    {"text": "カウンターに下ろして", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "止めてた作業を続けて", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "それを拾って", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "掃除してから充電ドックに戻って", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
    {"text": "メールの受信箱を確認して", "robot_state": ST_DEFAULT, "expected_action": "escalate_system2"},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Step C 7-day autonomous dreaming simulation.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", REPO_ROOT / "models")),
        help="Directory containing pico_intent_ja_sp.model and pico_intent_ja_90.safetensors",
    )
    parser.add_argument(
        "--cartridge-out",
        type=Path,
        default=REPO_ROOT / "outputs" / "cartridge_day7",
        help="Output directory for the exported Day 7 cartridge",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sp_path = args.model_dir / "pico_intent_ja_sp.model"
    weights_path = args.model_dir / "pico_intent_ja_90.safetensors"
    cand = json.loads((REPO_ROOT / "configs" / "physical_ai_candidates.json").read_text(encoding="utf-8"))
    samples_60 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_sample.jsonl")

    # Verify strict zero-leakage
    train_texts = list(GENERIC_OOS_SEEDS)
    for cfg_d in WEEKLY_STREAMS.values():
        if cfg_d.get("corrupt_injection"):
            continue
        for txt, _, _, syns in cfg_d["logs"]:
            train_texts.append(txt)
            train_texts.extend(syns)
    assert_zero_leakage(train_texts, [samples_60, DAY7_FINAL_UNSEEN])
    print("Zero-leakage verified: 0 overlaps with Orig60 and Day7 Final 36.\n")

    embedder = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path, weights_path=weights_path)
    router = PhysicalAIRouter(
        embedder=embedder,
        skills=cand["skills"],
        neg_examples=GENERIC_OOS_SEEDS,
        deictic_patterns=cand["deictic_patterns"],
        wb=0.50,
        tau_abs=0.40,
        tau_margin=0.05,
        neg_margin=0.02,
    )

    dream_cfg = DreamingConfig(
        seed=args.seed,
        neg_bank_max_cap=36,
        epochs=20,
        lr=3e-3,
        self_kd_weight=0.50,
    )
    compiler = NightlyDreamingCompiler(router=router, regression_dataset=samples_60, cfg=dream_cfg)

    base_reg = evaluate_router(compiler.router, samples_60)
    base_d7 = evaluate_router(compiler.router, DAY7_FINAL_UNSEEN)
    print(f"[Day 0 | Gen v{compiler.generation}] Skills={len(compiler.router.skills)} | Negs={len(compiler.router.neg_examples)} | tau={compiler.router.tau_abs:.2f}")
    print(f"   Orig60 : Overall={base_reg['overall']:5.1%} In={base_reg['in_scope']:5.1%} FP={base_reg['fp']}/{base_reg['esc_tot']} ({base_reg['fp_rate']:4.1%})")
    print(f"   Day7-36: Overall={base_d7['overall']:5.1%} In={base_d7['in_scope']:5.1%} FP={base_d7['fp']}/{base_d7['esc_tot']} ({base_d7['fp_rate']:4.1%}) | p50={base_d7['p50_ms']:.2f}ms")

    for day in range(1, 7):
        info = WEEKLY_STREAMS[day]
        print(f"\n--- {info['desc']} ---")
        rep = compiler.run_cycle(
            day_logs=info["logs"],
            new_skill=info["new_skill"],
            run_weight_ft=info["do_ft"],
        )
        r1 = rep["tx1_reg"]
        print(f"  Dreaming: +{rep['pos_added']} pos, +{rep['neg_added']} neg ({rep['neg_dedup']} deduped), {rep['skipped']} skipped")
        print(f"  [Tx-1 Index]  Orig60={r1['overall']:5.1%} FP={r1['fp']}/{r1['esc_tot']} => [{rep['tx1_status']}]")
        if rep["tx2_status"] != "SKIPPED":
            r2 = rep["tx2_reg"]
            print(f"  [Tx-2 90K FT] ({rep['tx2_ft_sec']:.1f}s) Orig60={r2['overall']:5.1%} FP={r2['fp']}/{r2['esc_tot']} => [{rep['tx2_status']}]")
        d7 = evaluate_router(compiler.router, DAY7_FINAL_UNSEEN)
        print(
            f"  Active Gen v{compiler.generation} on Day7-36: Overall={d7['overall']:5.1%} | "
            f"InScope={d7['in_scope']:5.1%} | FP={d7['fp']}/{d7['esc_tot']} ({d7['fp_rate']:4.1%}) | "
            f"Cov={d7['coverage']:5.1%} | p50={d7['p50_ms']:.2f}ms"
        )

    sizes = save_cartridge(
        router=compiler.router,
        sp_model_path=sp_path,
        out_dir=args.cartridge_out,
        generation=compiler.generation,
    )
    print(f"\n=== Final Day 7 Active Cartridge (Gen v{compiler.generation}) ===")
    print(
        f"  Skills: {len(compiler.router.skills)} | NegBank: {len(compiler.router.neg_examples)} | "
        f"tau_abs: {compiler.router.tau_abs:.2f} | Total Size: {sizes['total_kb']:.1f} KB ({sizes['total_kb']/1024:.2f} MB)"
    )


if __name__ == "__main__":
    main()
