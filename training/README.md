# PicoIntent-JA-90 ベースモデル ゼロからの学習パイプライン

本ディレクトリには、`models/pico_intent_ja_sp.model` および `models/pico_intent_ja_90.safetensors`（90,912 パラメータ）をゼロから構築・再現するための3段階スクリプトを収録しています。

すべてのスクリプトは本リポジトリ内の自己完結モジュール（`PicoIntentConfig`, `PicoIntentModel`, `PicoIntentForMaskedLM`）のみを使用し、外部リポジトリからのリモートコード実行（`trust_remote_code` や外部コード取得）を一切行いません。また、データダウンロードはタイムアウト・指数バックオフ付きリトライ（`training/download_utils.py`）で保護しています。

## 必要パッケージ

```bash
pip install -e ".[pretrain]"
```

## 3段階パイプライン（Colab 無料 T4 / L4 での実測基準）

| Stage | スクリプト | 入力データ / 教師 | 推奨環境・所要時間 | 出力物 & 実測指標 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `training/train_tokenizer.py` | 日本語 Wikipedia `20231101.ja` shard 0（スクリプト既定: 4万記事・40万文 ※同梱バイナリ生成時の `max_articles` 40k/60k は `models/PROVENANCE.json` の通り未確定） | CPU / 数十秒 | `pico_intent_ja_sp.model`（3,072語彙, `byte_fallback=True`, 283 KB） |
| **2** | `training/pretrain_mlm.py` | 日本語 Wikipedia 6万文（256トークンパッキング） | Colab T4 / 約50秒 | `mlm_base/model.safetensors`（2,000 steps, loss `8.030 → 4.95`） |
| **3** | `training/distill_general.py` | JSNLI 2万トリプレット ＋ `cl-nagoya/ruri-v3-310m` | Colab L4 / 約2.5分 | `embed/pico_intent_ja_90.safetensors`（625 steps, eval acc `0.516 → 0.860`） |

> **注**: Stage 2–3 の所要時間・loss・eval acc は初期構築時の Colab 実行参考値であり、元ログは本リポジトリに未同梱です（詳細は `models/PROVENANCE.json` を参照）。

## 実行手順（フル再現）

```bash
# Stage 1: 日本語 SentencePiece 語彙学習（3,072語彙）
python3 training/train_tokenizer.py \
  --output-dir ./pretrain_out

# Stage 2: 日本語 Wikipedia MLM 事前学習（127,146 MLM params -> 90,912 base params）
python3 training/pretrain_mlm.py \
  --tokenizer ./pretrain_out/pico_intent_ja_sp.model \
  --output-dir ./pretrain_out/mlm_base

# Stage 3: JSNLI + ruri-v3-310m 汎用埋め込み蒸留（MNRL + 類似度行列 MSE）
python3 training/distill_general.py \
  --tokenizer ./pretrain_out/pico_intent_ja_sp.model \
  --base-weights ./pretrain_out/mlm_base/model.safetensors \
  --output-dir ./pretrain_out/embed

# Stage 4（任意）: トークナイザーを配置して FP32 ONNX 書き出し＆パリティ検証
cp ./pretrain_out/pico_intent_ja_sp.model ./pretrain_out/embed/
python3 experiments/export_onnx.py --model-dir ./pretrain_out/embed
```

## 設計注記：バッチ蒸留と推論時 Unpadded `batch=1` の整合

Stage 3（`distill_general.py`）は GPU スループットとオリジナル Colab 実測再現を優先し、パディング付きミニバッチで汎用意味表現を蒸留します。一方、実運用ルーター推論（`PicoIntentEmbedder` / `OnnxPicoIntentEmbedder`）および夜間適応（Nightly Dreaming Tx-2）は、`GatedConvAttentionMixer` / `PhaseGatedMoE` 内の 1D Conv に起因するパディング長ドリフトを完全に排除するため **Unpadded `batch=1`** で統一しています。

## オフライン疎通テスト（CPU・数秒）

ネットワーク不要で3段階すべてが動作することは、単体テストで自動検証されます。

```bash
pytest tests/test_pretraining_pipeline.py -v
```
