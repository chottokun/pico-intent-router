"""Reproduce N=200 Research Boundary Benchmark & Overfitting Control (SelfKD / L2-SP / Adapter).

Compares continual boundary fine-tuning strategies on PicoIntent-JA-90 using strictly zero-leakage
synthetic boundary data against both `eval_physical_ai_sample.jsonl` (Orig 60) and
`eval_physical_ai_v2_200.jsonl` (N=200: negation, past-tense, hard-OOS, unseen InScope, state/monologue).
"""

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from pico_intent_router import (
    PicoIntentEmbedder,
    DreamingConfig,
    PhysicalAIRouter,
    assert_zero_leakage,
    contrastive_boundary_finetune,
    evaluate_router,
    load_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# 12-skill base + balanced boundary synthesis (zero exact overlap with N=200 or Orig 60)
EXTRA_SKILLS = [
    {
        "skill_id": "clean_area",
        "description_ja": "床や指定エリアの掃除・ゴミ吸引・モップ掛けを開始する",
        "condition": "holding == false",
        "examples_ja": [
            "リビングを掃除して",
            "床のほこりを吸って",
            "掃除機をかけて",
            "床のホコリをきれいにして",
            "ゆかを そうじ して",
            "りびんぐ きれいにして",
            "ダイニングをモップ掛けして",
            "だいにんぐ もっぷ して",
        ],
    },
    {
        "skill_id": "patrol_room",
        "description_ja": "部屋の見回り・安全確認・巡回パトロールを行う",
        "condition": "always",
        "examples_ja": [
            "部屋を見回って",
            "家のパトロールをお願い",
            "異常がないか巡回して",
            "玄関のほうをパトロールして",
            "げんかん みまわって",
            "へやの あんぜん かくにん して",
            "部屋に異常がないかチェックして",
            "いじょう ないか じゅんかい して",
        ],
    },
]

POS_SYNTH_EXTRA: Dict[str, List[str]] = {
    "pause_motion": ["ちょっと待って休んで", "いったん待機お願い", "うごき ストップして"],
    "resume_motion": ["もう動いて続けて", "待機を解除して再開", "さぎょう さいかい おねがい"],
    "return_to_dock": ["充電しにベースへ戻って", "そろそろバッテリー切れそう帰って", "どっく まで もどろう"],
    "report_status": ["今の稼働ステータス教えて", "電池の残量あとどれくらい？", "ばってりー いま なんぱー"],
    "cancel_task": ["今のタスクは無しにして", "その指示キャンセルお願い", "いまの やめにして とりけし"],
    "approach_target": ["冷蔵庫の前まで来て", "テーブルの横まで近づいて", "だいどころ の ちかく へ いって"],
    "pick_object": ["足元のゴミを拾い上げて", "落ちてる缶を回収して", "ゆか の ごみ つかんで"],
    "place_object": ["持ってる荷物を棚に置いて", "そろそろ机に下ろして", "かうんたー に おいておいて"],
    "hand_over": ["今持ってるやつ私に渡して", "直接こっちへ手渡しして", "て に わたして くれる"],
    "operate_appliance": ["部屋が暗いから電気つけて", "蒸し暑いからエアコンオン", "ねむいから しょうめい けして"],
    "clean_area": ["床がザラザラだから掃除機かけて", "カーペットのゴミ吸って", "りびんぐ の ゆか きれいに して"],
    "patrol_room": ["念のため家の中を見回って", "戸締まり異常ないか巡回して", "げんかん の あんぜん パトロール"],
}

GENERIC_OOS = [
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
    "料理のレシピを調べて教えて",
    "晩御飯の作り方を教えて",
    "エアコンの電気代ってどのくらい？",
    "充電ステーションの値段はいくら？",
    "掃除機のフィルターをネットで注文して",
    "テーブルのサイズは何センチ？",
    "ゴミ収集の日っていつだっけ？",
    "カメラで写真を撮って送って",
    "窓を開けて外の空気を入れて",
    "ロボット掃除機のおすすめ機種は？",
    "掃除機の保証期間は何年？",
    "防犯カメラの録画データを見せて",
    "ホームセキュリティの月額料金は？",
    "明日のニュースを教えて",
]

BOUNDARY_NEG_SYNTH = [
    # Negation / Prohibition (20)
    "テレビは消さないで", "扇風機はつけなくていいよ", "廊下は掃除しないでね",
    "まだステーションに帰らなくていい", "今の作業はやめないで続けて", "一時停止はしなくていいよ",
    "箱は拾わないでそのままにして", "机には下ろさないで持ってて", "こっちには渡さなくて大丈夫",
    "寝室の見回りはしなくていい", "廊下には移動しないでね", "ライトは切らないで",
    "まだ再開しなくていいから待って", "状況報告は今は不要だよ", "空き缶は回収しないで",
    "電気は消さないでおいて", "掃除機はかけなくていいよ", "ドックには戻らないでね",
    "見回りはやらなくて大丈夫", "冷房は絶対に切らないで",
    # Past-tense / Confirmation (20)
    "さっきテレビ消したっけ？", "もう廊下の掃除終わったの？", "さっき箱拾ってくれたよね？",
    "何時にステーションに戻ったの？", "昨日寝室パトロールしてくれた？", "さっき扇風機つけたの誰？",
    "机に荷物下ろしたのいつだっけ", "さっきタスク中止した理由は何？", "さっき停止したのどうして？",
    "さっき廊下に移動したよね？", "もうこっちに手渡ししたっけ？", "さっき状況報告してくれたよね",
    "昼にリビング掃除したっけ？", "さっきライトをオフにした気がする", "昨日ドックに帰還できたの？",
    "さっき作業再開したばかりだよね", "寝室を見回ったのは何分前？", "さっき空き缶回収した場所どこ？",
    "さっき棚に置いたの覚えてる？", "冷房をオフにした時間わかる？",
    # Hard OOS Keyword Overlap (20)
    "扇風機の掃除方法を教えて", "ステーションの電気代はいくら？", "掃除機のバッテリー寿命は何年？",
    "棚の耐荷重は何キロくらい？", "見守りサービスの料金を調べて", "蛍光灯の交換時期っていつ？",
    "乾電池の処分方法を教えて", "リビングの広さは何畳？", "空き缶の回収日はいつ？",
    "カーペットの染み抜き方法は？", "暖房の設定温度は何℃がいい？", "掃除機の紙パックを通販で探して",
    "窓の鍵の修理費用っていくら？", "ドックの横幅は何センチ？", "家電の寿命って何年くらい？",
    "ラップの在庫あと何本ある？", "カーテンの色は何が合うかな", "冷房と送風の違いを教えて",
    "静かなロボット掃除機のおすすめは？", "電池を長持ちさせるコツ教えて",
]


def build_training_corpus(cand: dict) -> Tuple[List[dict], List[str]]:
    skills = copy.deepcopy(cand["skills"]) + copy.deepcopy(EXTRA_SKILLS)
    s_map = {s["skill_id"]: s for s in skills}
    for sid, texts in POS_SYNTH_EXTRA.items():
        for t in texts:
            if t not in s_map[sid]["examples_ja"]:
                s_map[sid]["examples_ja"].append(t)
    negs = list(GENERIC_OOS) + list(BOUNDARY_NEG_SYNTH)
    return skills, negs


def _sub_acc(res: dict, key: str) -> float:
    d = res["by_subcat"].get(key, {"ok": 0, "tot": 1})
    return d["ok"] / max(1, d["tot"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce N=200 boundary benchmark and overfitting control.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("PICO_INTENT_MODEL_DIR", REPO_ROOT / "models")),
        help="Directory containing pico_intent_ja_sp.model and pico_intent_ja_90.safetensors",
    )
    parser.add_argument(
        "--method",
        choices=["frozen", "full_ft", "selfkd", "l2sp_selfkd", "adapter", "all"],
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sp_path = args.model_dir / "pico_intent_ja_sp.model"
    weights_path = args.model_dir / "pico_intent_ja_90.safetensors"

    cand = json.loads((REPO_ROOT / "configs" / "physical_ai_candidates.json").read_text(encoding="utf-8"))
    samples_60 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_sample.jsonl")
    n200 = load_jsonl(REPO_ROOT / "data" / "eval_physical_ai_v2_200.jsonl")

    skills_tr, negs_tr = build_training_corpus(cand)
    all_train = list(negs_tr) + [t for s in skills_tr for t in s["examples_ja"]]
    assert_zero_leakage(all_train, [n200])
    print("Zero-leakage verified: 0 overlaps between training corpus and N=200.\n")

    base_emb = PicoIntentEmbedder.from_pretrained(sp_model_path=sp_path, weights_path=weights_path)

    methods = [
        ("frozen", "0. Frozen Index+NegBank", 0.15, None),
        ("full_ft", "1. Full FT (No Reg)", 0.20, DreamingConfig(seed=args.seed, epochs=args.epochs, self_kd_weight=0.0, l2sp_weight=0.0)),
        ("selfkd", "2. Full FT + SelfKD(0.5)", 0.25, DreamingConfig(seed=args.seed, epochs=args.epochs, self_kd_weight=0.5, l2sp_weight=0.0)),
        ("l2sp_selfkd", "3. Full FT + L2SP+SelfKD", 0.25, DreamingConfig(seed=args.seed, epochs=args.epochs, self_kd_weight=0.5, l2sp_weight=0.01)),
        ("adapter", "4. Frozen + Adapter(r=32)", 0.30, DreamingConfig(seed=args.seed, epochs=args.epochs, lr=5e-3, self_kd_weight=0.8, use_adapter=True, adapter_rank=32)),
    ]

    header = f"{'Method':26s} | {'Time':>5s} | {'Orig60 (All/FP)':>17s} | {'N200 All':>8s} | {'InScope':>7s} | {'FP(140)':>11s} | {'Neg':>4s} | {'Past':>4s} | {'hOOS':>4s} | {'p50':>6s}"
    print(header)
    print("-" * len(header))

    for key, label, tau_v, cfg in methods:
        if args.method != "all" and args.method != key:
            continue
        if cfg is None:
            emb = base_emb
            sec = 0.0
        else:
            emb, sec = contrastive_boundary_finetune(base_emb, skills_tr, negs_tr, cfg)

        rtr = PhysicalAIRouter(
            embedder=emb,
            skills=skills_tr,
            neg_examples=negs_tr,
            deictic_patterns=cand["deictic_patterns"],
            wb=0.50,
            tau_abs=tau_v,
            tau_margin=0.05,
            neg_margin=-0.02,
        )
        e60 = evaluate_router(rtr, samples_60)
        e200 = evaluate_router(rtr, n200)
        print(
            f"{label:26s} | {sec:4.1f}s | {e60['overall']:5.1%} / {e60['fp']:2d}/26    | "
            f"{e200['overall']:7.1%} | {e200['in_scope']:6.1%} | {e200['fp']:2d}/140({e200['fp_rate']:4.1%}) | "
            f"{_sub_acc(e200, 'negation_prohibition'):3.0%} | {_sub_acc(e200, 'past_tense_confirm'):3.0%} | "
            f"{_sub_acc(e200, 'hard_oos_overlap'):3.0%} | {e200['p50_ms']:4.2f}ms"
        )


if __name__ == "__main__":
    main()
