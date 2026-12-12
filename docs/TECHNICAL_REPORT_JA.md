# Pico-Intent-Router 技術知見総括レポート（論理構成版 v2.1）

> **位置づけ（v2.1 稿と後続の境界評価）**: 本レポートは v2.1 時点の凍結文書であり、v2.1 以降の自己学習ループの実装範囲・Held199 低下・カナリア境界および未測定領域の詳細は [SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) と [REFLEX_FORMATION_EVAL_JA.md](REFLEX_FORMATION_EVAL_JA.md) を参照してください。

**極小日本語埋め込みモデル（`PicoIntent-JA-90`）による自律継続学習型フィジカル AI 意図ルーターの設計原理・実証結果・スケーリング則・批判的査読監査と公開前検証**

- **対象リポジトリ**: `pico-intent-router`（v0.3.2）
- **関連文書**: [論文稿（docs/PAPER_JA.md）](./PAPER_JA.md) / [モデルカード（models/MODEL_CARD.md）](../models/MODEL_CARD.md) / [ゼロからの学習手順（training/README.md）](../training/README.md)

---

## エグゼクティブサマリー

本研究は、フィジカル AI（生活支援ロボット・家電連携エージェント等）における日本語発話の意図ルーティングにおいて、「正規表現やキーワードルールでは解けないが、毎回クラウドや大型汎用 LLM（System 2）にも任せたくない」領域を、エッジ CPU 上でサブミリ秒〜数ミリ秒・1 MB 未満で安全かつ継続的に解決するためのアーキテクチャと学習手法を確立したものである。

> **ベースモデル `PicoIntent-JA-90` の構築仕様・帰属**: 本研究で独自構築した `PicoIntent-JA-90`（90,912 パラメータ、約 366 KB）は、NeuML 社の英語向け極小埋め込みモデル（`NeuML/atto-90k-2048d-embeddings`, Apache-2.0）のアーキテクチャ設計を参考にしつつも同社公式モデルではなく、1024 次元化・日本語 SentencePiece（語彙 3,072, `byte_fallback=True`）・日本語 Wikipedia 6 万件 MLM・`cl-nagoya/ruri-v3-310m` からの JSNLI 汎用蒸留によって独自構築・学習したモデルである（コード: Apache-2.0、重み: CC BY-SA 4.0、全3段階の学習スクリプトは `training/` に同梱）。

核心的結論は以下の 6 点に集約される。

1. **非対称 2 レーン構成の有効性**: 90K 意味レーン（正例 Mean プロトタイプ）＋文字 2–3gram `BM25s-MaxP` 語彙レーン＋負例 MaxP 抑制バンクにより、初期誤実行率（`FP_Exec`）を 15.4% → 7.7% へ半減（※先行開発時計測、スクリプト・ログ未同梱の過去記録）。
2. **System 2 → System 1 認知コンパイルと二重カナリア安全性**: 分離 2 トランザクション Nightly Dreaming（Tx-1 / Tx-2）と境界カナリアゲートにより、7 日間シミュレーションで Day 4 誤ラベル汚染（FP 6/26）を自動ロールバックしつつ、Day 7 未見 36 問で **Overall 91.7%（FP 0/12）**・カートリッジ **0.77 MiB** を達成。
3. **正規表現ゼロの意味境界分離と目的関数簡素化**: アブレーションにより冗長な `L_margin` を廃止（$\lambda_m=0$）し、$\mathcal{L}_{\text{InfoNCE}} + 0.01\,\mathcal{L}_{\text{L2-SP}} + 0.50\,\mathcal{L}_{\text{SelfKD}}$ で N=200 Overall **88.2 ± 0.8%**・`FP_Exec` **4.8 ± 0.3%**（否定 92% / 過去形 100% / Hard OOS 90%）を達成。
4. **パラメータ・スケーリングの非線形飽和と PEFT 逆転現象**: 51K〜962K の統制蒸留スケーリングで 91K〜139K（90.5–90.7%）で飽和し、凍結 Adapter（`r=8..128`）は 81.3–83.3% で頭打ち。
5. **サンプル効率と ASR 耐性**: 各境界軸 15〜20 件（計 45〜60 件）で FP `< 5%` へ収束し、一貫空白正規化（`strip_spaces=True`）により全 ASR 摂動下で FP を 6.4% 以下へ抑制。
6. **公開前クリティカル監査（v2.1）**:
   - Day 7 微調整後カートリッジを FP32 ONNX 化すると、PyTorch と **36/36（100.0%）完全一致** のままエンドツーエンド CPU p50 が **2.073 ms → 0.450 ms（4.61 倍高速化、v2.1 監査 CPU 環境・CPU 機種名未記録、出典: `experiments/reproduce_release_audit.py`）**。
   - N=200 の低表層類似度スライス（最大文字 N-gram Jaccard `< 0.35`, n=144）でも **否定 92%・過去形 100%・Hard OOS 94%・FP 6.0%** を維持し、表層暗記ではない一般化を実証。
   - 異常入力監査で露呈した絵文字のみ・長文スパム誤実行（2/10）に対し、決定論的入力サニティガードを導入して **PyTorch / ONNX 双方 0/10（0.0%）** を達成。

---

## 第 1 章：3 階層システム責務境界と評価指標

| レイヤー | 責務と対象発話 | 実装方式 | 目標レイテンシ | 本研究での扱い |
| :--- | :--- | :--- | :---: | :--- |
| Layer -1（安全工学層） | 緊急停止・危険回避（「止まれ」「危ない」「非常停止」） | 専用 KWS・決定論的インターロック | `< 0.1 ms` | プロダクト前提（ML 評価外） |
| Layer 0 / System 1 | 定型・準定型操作、状態確認、安全な棄却判定 | `PicoIntent-JA-90` + `BM25s` 非対称 2 レーン + 負例バンク + 2 段階ゲート | 0.45–2.5 ms（CPU） | コア研究・ベンチマーク対象 |
| Layer 1 / System 2 | 指示代名詞、複合指示、状態不一致、未学習 OOS、夜間教師合成 | 大型 LLM / VLM | 300 ms〜数秒 | エスカレーション先・夜間教師 |

---

## 第 2 章：推論アーキテクチャの主要設計知見

1. **パディング長依存性の排除**: `PicoIntentModel` はバッチパディング長により単文埋め込みが最大 `0.0374` 変動（※先行開発時計測、スクリプト・ログ未同梱の過去記録）するため、推論・プロトタイプ構築・評価・Nightly Dreaming の全工程で Unpadded `batch=1` エンコードを標準仕様とした（前段の汎用蒸留 `training/distill_general.py` はスループット優先でバッチ学習し、夜間適応で推論条件へ整合）。
2. **一貫空白正規化（`strip_spaces=True`）**: ASR のスペース分断ノイズによる SentencePiece トークナイズ崩れを防ぐため、学習・推論双方で空白を除去し、スペース分断ノイズ時の FP を `10.0% → 6.4%` へ低減した。
3. **入力サニティガード（v2.1 追加）**: SentencePiece `byte_fallback=True` に起因する記号・絵文字のみ入力（`'🤖🔥⚡'`）の誤発火および 120 文字超スパム長文の誤実行を防ぐため、言語文字存在チェックと文字数上限ガードを事前段に配置し、異常入力 FP を `2/10 → 0/10` へ封鎖した。
4. **ONNX Runtime FP32 デプロイ**: 90K 級では FP32 のまま単一自己完結 ONNX（約 693 KB）で PyTorch とコサイン類似度 `1.000000` 一致、単体エンコード `0.220 ms`、Day 7 カートリッジ E2E ルーティング `0.450 ms`（4.61 倍高速化）を達成するため、精度劣化リスクのある INT8 量子化は不要と判断した。

---

## 第 3 章：再現・検証・デモコマンド一覧

主要な監査・再現実験は以下のコマンドで検証できる（3段階事前学習は `training/README.md`、Adapter スケーリング・多シード追試・自己学習ループ検証は `experiments/` 配下の各スクリプトを参照；なお統制蒸留スケーリング 51K–962K・MASSIVE 18・パディング変動 0.0374・初期 FP 比較等の先行開発時計測はスクリプト・ログ未同梱の過去記録）。

```bash
# パッケージ導入
pip install -e ".[all]"

# 単体＆3段階事前学習結合＆CLIデモテスト（16テスト）
pytest -v

# 30秒体感：ONNX FP32 対話デモ（CPU 0.45 ms）
python3 examples/demo_cli.py --model-dir ./models --backend onnx

# ワンコマンド一括再現性検証（SHA256 / ONNXパリティ / Step C / N=200）
python3 experiments/verify_reproducibility.py --model-dir ./models

# 公開前クリティカル監査（Day 7 ONNX E2E 4.6x / Jaccard < 0.35 層別一般化 / 異常入力耐性）
python3 experiments/reproduce_release_audit.py --model-dir ./models --cartridge-dir ./.tmp_verify_cartridge

# 査読追試監査（外部ベースライン / LOOアブレーション / 感度 / 逐次忘却 / 微細汚染）
python3 experiments/reproduce_critical_audit.py --model-dir ./models
```
