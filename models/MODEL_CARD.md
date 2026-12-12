# Model Card: PicoIntent-JA-90

## 1. モデル概要

`PicoIntent-JA-90` は、フィジカル AI 向け意図ルーター `pico-intent-router` のために独自構築・学習した **90,912 パラメータ・1024 次元** の極小日本語埋め込みモデルです。

- **アーキテクチャ**: 2 層 GatedConvAttentionMixer + PhaseGatedMoE（`vocab_size=3072`, `projections=10`, `hidden_size=32`, `intermediate_size=64`, `num_attention_heads=1`, `num_hidden_layers=2`, `embedding_size=1024`）
- **トークナイザー**: SentencePiece Unigram（`vocab_size=3072`, `byte_fallback=True`）
- **帰属に関する注記**: NeuML 社が公開した英語向け極小埋め込みモデル（`NeuML/atto-90k-2048d-embeddings`, Apache-2.0）のアーキテクチャ設計を参考にしつつも、**NeuML 社の公式モデルではなく**、日本語トークナイザー・事前学習・蒸留を独自に構築・学習したモデルです。

## 2. 同梱ファイル一覧

| ファイル名 | 役割 | サイズ | 備考 |
| :--- | :--- | :---: | :--- |
| `pico_intent_ja_sp.model` | SentencePiece トークナイザー | ~283 KB | 共通（全モデルで使用） |
| `pico_intent_ja_90.safetensors` | 汎用蒸留版ベース重み（PyTorch / SafeTensors） | ~366 KB | 再現実験スクリプト（Step C / N=200 / 監査）の標準入力 |
| `pico_intent_ja_90_general_fp32.onnx` | **標準 ONNX（本線 / Primary）**: 汎用蒸留版 FP32 ONNX（MaxPooling + L2Norm 込み） | ~693 KB | `pico_intent_ja_90.safetensors` とコサイン類似度 `1.000000` 一致（Colab CPU p50 約 0.21 ms / 2026-12-12 CPU 再計測 `0.342 ms`, `experiments/cpu_rerun_20261212.json`）。CLI デモ・パリティ検証・通常利用はこちらを使用 |
| `pico_intent_ja_90_sts_fp32.onnx` | **参考・比較用（Optional）**: STS 特化版 FP32 ONNX | ~605 KB | Stage 0 MASSIVE 18 / STS 比較実験用の別学習・別重みチェックポイント（標準入力ではない；学習・export スクリプト未同梱の詳細は [PROVENANCE.json](PROVENANCE.json) を参照） |
| `PROVENANCE.json` | モデル・トークナイザーの来歴・学習設定メタデータ | — | 各成果物の由来・ハイパーパラメータ記録用 |
| `SHA256SUMS.txt` | 各モデルファイルの SHA-256 チェックサム | — | 改ざん・破損検証用 |

## 3. 学習データ由来とライセンス

| コンポーネント | 由来 / 参照元 | ライセンス |
| :--- | :--- | :--- |
| パッケージコード（`src/`, `experiments/`, `tests/`） | 独自実装（NeuML Atto 構造設計を参照） | **Apache-2.0** |
| 事前学習コーパス（MLM） | 日本語 Wikipedia（60,000 文抽出） | **CC BY-SA 4.0** |
| 蒸留教師モデル | `cl-nagoya/ruri-v3-310m` | **Apache-2.0** |
| 汎用蒸留データ | JSNLI（日本語自然言語推論データセット） | **CC BY-SA 4.0** |
| **本ディレクトリ内の学習済み重み（`models/*`）** | 上記データセットから学習した派生物 | **CC BY-SA 4.0**（研究・検証・再配布時は出典表記および同一条件継承を適用） |

> **公開・第三者検証時の注意**: コード本体は Apache-2.0 で利用可能ですが、`models/` 配下の学習済み重みは Wikipedia（ja）および JSNLI の CC BY-SA 4.0 に配慮し、**CC BY-SA 4.0** の条件下で公開・検証してください。

## 4. 整合性検証コマンド

```bash
cd models && sha256sum -c SHA256SUMS.txt
```
