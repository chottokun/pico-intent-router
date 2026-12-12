# pico-intent-router (v2.1 / 0.3.2)

> 旧称 `atto-router-pilot`、2026-12-12 に `pico-intent-router` へ改名。

**System 2 → System 1 認知コンパイラ（Self-Learning Physical AI Intent Router）** の再利用可能・追試験可能な Python パッケージです。

> **位置づけ（Frozen Snapshot）**: 本リポジトリは Physical AI 向け多クラスツール分離（**運動反射 / Motor Reflex**）の**凍結スナップショット（v0.3.2）**であり、90K 埋め込みコアのみを共有する汎用 2 値 System 1/2 認知ルーター（`pico-s1s2-router`）とは独立した別プロジェクトです（詳細: [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md) §1.2）。

NeuML 社の英語向け極小埋め込みモデル構造（`Atto`）を参照し、日本語 3,072 語彙 SentencePiece・日本語 Wikipedia MLM・`cl-nagoya/ruri-v3-310m` 汎用蒸留によって独自構築した極小日本語埋め込みモデル **`PicoIntent-JA-90`（90,912 パラメータ / 約 366 KB）** と、文字 N-gram `BM25s-MaxP` を組み合わせた **非対称 2 レーン構成（正例 Mean + 負例 MaxP 抑制バンク）** に、**分離 2 トランザクション Nightly Dreaming（Tx-1 / Tx-2）**・**境界カナリアゲート（Boundary Canary Gate）**・**`L2-SP + SelfKD` 正則化**・**ONNX Runtime FP32 推論（E2E 0.705 ms, batch=1 / intra_op=1 CPU再計測環境；v2.1 監査時 0.450 ms）** を統合しています。

- **論文稿（v2.1）**: [docs/PAPER_JA.md](docs/PAPER_JA.md)
- **技術知見総括レポート（v2.1）**: [docs/TECHNICAL_REPORT_JA.md](docs/TECHNICAL_REPORT_JA.md)
- **運動反射の形成と評価**: [docs/REFLEX_FORMATION_EVAL_JA.md](docs/REFLEX_FORMATION_EVAL_JA.md)
- **2026-12-12 実測再検証（CPU / Colab GPU）技術調査記録**: [docs/MEASUREMENT_RERUN_20261212_JA.md](docs/MEASUREMENT_RERUN_20261212_JA.md)
- **モデルカード & ライセンス**: [models/MODEL_CARD.md](models/MODEL_CARD.md) / [models/LICENSE-WEIGHTS.txt](models/LICENSE-WEIGHTS.txt) / [NOTICE](NOTICE)
- **ゼロからのベースモデル学習手順**: [training/README.md](training/README.md)

> **English Summary**: `pico-intent-router` is a self-learning System 2 → System 1 intent router for Japanese Physical AI built on a custom **90,912-parameter** Japanese embedding model (`PicoIntent-JA-90`, ~366 KB; architecture adapted from NeuML's Apache-2.0 `Atto`, tokenizer and weights trained independently from scratch on Japanese Wikipedia + JSNLI). Combining an asymmetric dual-lane retriever (90K semantic mean + char 2–3gram `BM25s-MaxP` + negative suppression bank) with two-transaction Nightly Dreaming (`L2-SP + SelfKD` + Boundary Canary Gate) achieves **88.2±0.8% Overall / 4.8±0.3% FP** (3 seeds) on N=200 boundary tests (outperforming 404× larger frozen, non-fine-tuned `ruri-v3-30m` at 15.0% FP) and **0.705 ms** end-to-end CPU routing via FP32 ONNX (`batch=1`, `intra_op=1`, current CPU rerun; `0.450 ms` in v2.1 single-CPU audit env; `100%` parity on 36/36 Day 7 Unseen 36). Full 3-stage from-scratch training scripts (`training/`), audits (`experiments/`), and interactive CLI demo (`examples/demo_cli.py`) are included. Code: **Apache-2.0**; Weights: **CC BY-SA 4.0**.

> **ベースモデルの帰属・ライセンスに関する注記**:
> - 本パッケージで用いる `PicoIntent-JA-90`（`pico_intent_ja_90.safetensors`）は **NeuML 社公式の学習済みモデルではありません**。NeuML の英語向け極小モデル構造（`NeuML/atto-90k-2048d-embeddings`, Apache-2.0）の設計思想を参考にしつつ、埋め込み次元（1024d）・日本語トークナイザー（SentencePiece Unigram `vocab=3,072`, `byte_fallback=True`）・事前学習（日本語 Wikipedia 6 万文 MLM）および汎用蒸留（`cl-nagoya/ruri-v3-310m` × JSNLI）を独自に構築・学習したモデルです。全3段階のゼロからの学習スクリプトも `training/` に同梱しています（外部リモートコード取得なし）。
> - **ライセンス構成**: ソースコード・学習/実験スクリプト・テストは **Apache-2.0**（帰属表記は [NOTICE](NOTICE)）、`models/` 配下の学習済み重みは訓練データ（Wikipedia ja / JSNLI）の条件に配慮し **CC BY-SA 4.0**（[models/LICENSE-WEIGHTS.txt](models/LICENSE-WEIGHTS.txt)）として公開しています。

## リポジトリ構成

```text
pico-intent-router/
├── pyproject.toml                           # パッケージ定義（PEP 621 / setuptools）
├── LICENSE                                  # Apache-2.0（コード）
├── NOTICE                                   # Apache-2.0 帰属表記（NeuML Atto 構造参照・データ由来）
├── CITATION.cff                             # GitHub 引用メタデータ
├── .gitignore                               # 公開用除外設定
├── .github/workflows/ci.yml                 # GitHub Actions CI（pytest + 再現検証 + CLI デモ）
├── README.md                                # 本ドキュメント
├── docs/
│   ├── PAPER_JA.md                          # 論文稿（v2.1: 公開前クリティカル監査反映済み）
│   ├── TECHNICAL_REPORT_JA.md               # 技術知見総括レポート（論理構成版 v2.1）
│   ├── SELF_LEARNING_EVIDENCE_JA.md         # 自己学習ループ実地検証・境界・限界レポート
│   ├── BLOG_JA.md                           # 解説記事（v0.3.2 設計・10シード検証サマリー）
│   ├── REFLEX_FORMATION_EVAL_JA.md          # 運動反射の形成・抑制・上昇境界・弱点評価
│   └── MEASUREMENT_RERUN_20261212_JA.md     # 2026-12-12 実測再検証（CPU / Colab GPU）技術調査記録
├── configs/
│   ├── physical_ai_candidates.json          # 初期10スキル定義・指示代名詞ガード
│   └── router_defaults.json                 # 推奨ハイパーパラメータ（v2 監査反映済み）
├── data/
│   ├── eval_physical_ai_sample.jsonl        # 汎用回帰ゲート用評価セット（Orig 60）
│   └── eval_physical_ai_v2_200.jsonl        # 研究用4軸境界ベンチマーク（N=200）
├── models/
│   ├── MODEL_CARD.md                        # モデル由来・ライセンス・ONNX 2種の仕様
│   ├── LICENSE-WEIGHTS.txt                  # 重み用 CC BY-SA 4.0 ライセンス表記
│   ├── PROVENANCE.json                      # モデル・トークナイザーの来歴・学習設定メタデータ
│   ├── SHA256SUMS.txt                       # 全重みファイルの SHA-256 チェックサム
│   ├── pico_intent_ja_sp.model              # SentencePiece トークナイザー (~283 KB)
│   ├── pico_intent_ja_90.safetensors        # 汎用蒸留版ベース重み (~366 KB) [標準入力]
│   ├── pico_intent_ja_90_general_fp32.onnx  # [標準 ONNX] 汎用蒸留版 FP32 ONNX (PyTorch一致率 1.000000, ~693 KB)
│   └── pico_intent_ja_90_sts_fp32.onnx      # [参考・比較用] STS特化版 FP32 ONNX (Stage 0 比較用・別チェックポイント, ~605 KB)
├── src/pico_intent_router/
│   ├── __init__.py                          # 公開API
│   ├── configuration_pico_intent.py         # PicoIntentConfig
│   ├── modeling_pico_intent.py              # PicoIntentModel / PicoIntentForMaskedLM（PyTorch実装）
│   ├── lexical.py                           # カタカナ正規化・文字2-3gram・ロボット状態判定
│   ├── embedder.py                          # Unpadded batch=1 PyTorch / ONNX Runtime FP32 エンコーダー & Adapter
│   ├── router.py                            # PhysicalAIRouter（2レーン + 負例バンク + サニティ/構造ガード + 2段階ゲート）
│   ├── dreaming.py                          # NightlyDreamingCompiler（Tx-1/Tx-2 + 境界カナリアゲート）
│   ├── cartridge.py                         # Environment Adaptation Cartridge 保存・復元（< 1 MB）
│   └── eval_utils.py                        # ゼロリーク検証・評価メトリクス集計
├── examples/
│   └── demo_cli.py                          # 30秒体感：ONNX / PyTorch 対話・ワンショット CLI デモ
├── training/
│   ├── README.md                            # ベース重みゼロからの3段階学習ガイド
│   ├── download_utils.py                    # リトライ・タイムアウト付き HTTP ダウンローダ
│   ├── train_tokenizer.py                   # Stage 1: 日本語 Wikipedia -> SentencePiece 3,072語彙学習
│   ├── pretrain_mlm.py                      # Stage 2: 日本語 Wikipedia MLM 事前学習（PicoIntentForMaskedLM）
│   └── distill_general.py                   # Stage 3: JSNLI + ruri-v3-310m 汎用埋め込み蒸留
├── experiments/
│   ├── verify_reproducibility.py            # ワンコマンド一括検証（SHA256 / ONNXパリティ / Step C / N=200）
│   ├── export_onnx.py                       # SafeTensors -> FP32 ONNX 書き出し＆パリティ検証
│   ├── reproduce_release_audit.py           # 公開前クリティカル監査（ONNX 4.6x / Jaccard層別一般化 / 異常入力耐性）
│   ├── reproduce_step_c_multiday.py         # Step C: 7日間自律Dreaming・異常ロールバック再現
│   ├── reproduce_n200_selfkd.py             # N=200 境界ベンチマーク & 過学習制御比較再現
│   ├── reproduce_scaling_law.py             # パラメータ規模 & Adapter Rank スケーリング検証
│   ├── reproduce_followup_audit.py          # 5シード安定性・サンプル効率・ASR摂動監査
│   ├── reproduce_critical_audit.py          # 批判的査読追試（外部ベースライン・LOOアブレーション・逐次忘却・微細汚染）
│   └── verify_self_learning_loop.py         # 自己学習ループ実地検証（複数シード・10サイクルTx-2・境界カナリア）
└── tests/
    ├── test_router_core.py                  # ルーター・Dreaming・ONNXパリティ単体テスト（12テスト）
    └── test_pretraining_pipeline.py         # 3段階事前学習パイプライン＆CLIデモ結合テスト（4テスト）
```

## セットアップとワンコマンド検証

Python 3.12 以上が必要です。

```bash
# パッケージ導入（ONNX・テスト・監査・事前学習依存込み）
pip install -e ".[all]"

# 0. 30秒体感：ONNX FP32 対話デモ（CPU v2.1 0.45 ms / 再計測 0.705 ms）
# ※ ベース重み（Day 0 初期状態・負例バンク空）で動作するため、否定表現等の棄却は Nightly Dreaming 適応後と同等ではありません
python3 examples/demo_cli.py --model-dir ./models --backend onnx

# 1. 単体＆事前学習＆CLIデモテスト（16テスト）
pytest -v

# 2. ワンコマンド一括再現性検証（SHA256 / ONNXパリティ / Step C / N=200）
python3 experiments/verify_reproducibility.py --model-dir ./models

# 3. 公開前クリティカル監査（Day 7 カートリッジ ONNX v2.1 4.61x / 再計測 4.76x / Jaccard < 0.35 層別一般化 / 異常入力 0/10）
python3 experiments/reproduce_release_audit.py --model-dir ./models --cartridge-dir ./.tmp_verify_cartridge
```

### ベースモデルのゼロからの再現（Colab T4 / L4 推奨）

```bash
python3 training/train_tokenizer.py --output-dir ./pretrain_out
python3 training/pretrain_mlm.py --tokenizer ./pretrain_out/pico_intent_ja_sp.model --output-dir ./pretrain_out/mlm_base
python3 training/distill_general.py --tokenizer ./pretrain_out/pico_intent_ja_sp.model --base-weights ./pretrain_out/mlm_base/model.safetensors --output-dir ./pretrain_out/embed
cp ./pretrain_out/pico_intent_ja_sp.model ./pretrain_out/embed/
python3 experiments/export_onnx.py --model-dir ./pretrain_out/embed
```

### 個別再現実験コマンド

```bash
# SafeTensors -> FP32 ONNX 書き出し＆パリティ・CPUレイテンシ検証
python3 experiments/export_onnx.py --model-dir ./models

# Step C: 7日間自律 Dreaming・Day 4 異常ロールバック・カートリッジ出力
python3 experiments/reproduce_step_c_multiday.py --model-dir ./models

# N=200 研究用境界ベンチマーク & 過学習制御比較
python3 experiments/reproduce_n200_selfkd.py --model-dir ./models --method all

# 5シード安定性・サンプル効率・ASR摂動監査
python3 experiments/reproduce_followup_audit.py --model-dir ./models

# パラメータ規模 & Adapter Rank スケーリング検証（フル実行は Colab GPU 推奨）
python3 experiments/reproduce_scaling_law.py --model-dir ./models

# 批判的査読追試（TF-IDF / ruri-v3-30m比較・LOOアブレーション・逐次忘却・微細汚染）
# ※ ruri-v3-30m 比較のみ Hugging Face へのアクセスが必要（オフライン時は自動スキップ）
python3 experiments/reproduce_critical_audit.py --model-dir ./models
```

## 主要検証結果（v2.1）

| 検証項目 | 実測結果 | 再現スクリプト |
| :--- | :--- | :--- |
| **ベースモデルゼロからの3段階学習** | 語彙3,072 → MLM（127,146 params, loss 8.03→4.95）→ JSNLI+ruri蒸留（eval acc 0.516→0.860） | `training/*.py` |
| **外部ベースライン比較（N=200）** | 提案 `PicoIntent-JA-90` (`λ_m=0`, 3 seeds): **Overall 88.2±0.8% / FP 4.8±0.3%** vs `ruri-v3-30m` 凍結（非FT, 404x）: Overall 85.0% / FP 15.0% | `reproduce_critical_audit.py` |
| **Step C 7日間自律運用** | Day 4 汚染（FP 6/26）自動ロールバック → Day 7 未見 36 問 **Overall 91.7% / FP 0/12**（カートリッジ 0.77 MiB） | `reproduce_step_c_multiday.py` |
| **Day 7 カートリッジ FP32 ONNX E2E** | PyTorch と **36/36（100.0%）完全一致**、CPU p50 **2.073 ms → 0.450 ms（4.61 倍高速化）** | `reproduce_release_audit.py` |
| **低表層類似度（Jaccard `< 0.35`, n=144）** | **Overall 86.1% / FP 6.0% / 否定 92% / 過去形 100% / Hard OOS 94%**（表層暗記ではない一般化を確認） | `reproduce_release_audit.py` |
| **異常・敵対的入力サニティ監査（10種）** | 入力サニティガードにより絵文字のみ・長文スパム含め **PyTorch 0/10・ONNX 0/10 誤実行** | `reproduce_release_audit.py` |
| **単体・事前学習・デモテスト & 整合性** | `pytest` **16/16 PASSED**、`models/SHA256SUMS.txt` 全4ファイル一致 | `verify_reproducibility.py` |

> **計測環境に関する注記**: 上表のレイテンシ（CPU p50 `2.073 ms → 0.450 ms`）は v2.1 公開前監査時の CPU 環境での実測値（CPU 機種名未記録、出典: `experiments/reproduce_release_audit.py`）です。2026-12-12 の CPU 再計測環境（`batch=1`, `intra_op=1`）では **PyTorch `3.360 ms` → ONNX `0.705 ms`（4.76 倍高速化）**（出典: `experiments/cpu_rerun_20261212.json`）であり、下の v0.3.2 追試結果のレイテンシ（`16.01 ms` / `8.69 ms` / `0.544 ms`）は Google Colab 環境での別計測です。

## 10シード統計検証および Colab T4 GPU 凍結（非FT）外部ベースライン比較（v0.3.2 追試結果）

`seed=42..51` の 10 シード統計検証（t 分布 df=9 による 95% 信頼区間）および Google Colab（Tesla T4 GPU / Python 3.13.18 / PyTorch 2.14.1+cu130）上での `cl-nagoya/ruri-v3-30m`（凍結・非FT、36,705,536 パラメータ、約 404 倍規模）実測比較の結果は `experiments/colab_large_n_results.json` に記録しています（日付付き履歴スナップショット：JSON 記録時点 2026-12-11 は `pytest` 14/14、現行は 16/16）。

| 検証項目 | 10 シード平均 ± SD | 95% 信頼区間 | 最小〜最大 |
| :--- | :---: | :---: | :---: |
| **N=200 Overall（Full FT + L2-SP + SelfKD）** | **88.35% ± 1.06%** | ±0.75% | 87.0%–90.0% |
| **N=200 In-Scope** | **71.00% ± 2.25%** | ±1.61% | 66.7%–75.0% |
| **N=200 FP 率（140 OOS）** | **4.21% ± 0.86%** | ±0.61% | 2.9%–5.7% |
| **N=200 否定・禁止（Negation）** | **93.00% ± 3.50%** | ±2.50% | 85.0%–95.0% |
| **N=200 過去形・確認（Past Tense）** | **100.00% ± 0.00%** | ±0.00% | 100.0%–100.0% |
| **N=200 Hard OOS Overlap** | **92.00% ± 3.50%** | ±2.50% | 90.0%–100.0% |
| **Step C Day 4 汚染自動ロールバック率** | **10/10（100.0%）** | — | 全シード成功 |
| **Step C Day 7 Unseen 36 Overall** | **92.78% ± 2.34%** | ±1.68% | 88.9%–94.4% |
| **Step C Day 7 Unseen 36 FP 率（12 OOS）** | **0.00% ± 0.00%** | ±0.00% | 全シード 0/12 |

- **Colab T4 GPU 外部ベースライン比較（`cl-nagoya/ruri-v3-30m`, 36.7M パラメータ）**: `wb=0.50` 条件でも N=200 は **Overall 85.0% / FP 21/140（15.0%） / Neg 65%** に留まり、batch=1 推論レイテンシは Colab CPU（機種名未記録、`experiments/colab_large_n_results.json`）で **p50 16.01ms**、Tesla T4 GPU でも **p50 8.69ms（p95 10.50ms）** でした。90.9K パラメータの `pico-intent-router`（Colab CPU 上の ONNX FP32 ルーティング **p50 0.544ms**、CPU 機種名未記録；※`0.544 ms / 2.329 ms / 0.214 ms` は Colab 実行時の標準出力記録であり `colab_large_n_results.json` には未保存、2026-12-12 CPU 再計測は `0.705 ms` / PyTorch `3.360 ms`、出典: `experiments/cpu_rerun_20261212.json`）は、約 404 倍規模の凍結（非FT）汎用エンコーダーに対して GPU 推論比でも **約 16 倍高速**（2026-12-12 再計測では条件依存で 8.9x–17.8x；詳細: docs/MEASUREMENT_RERUN_20261212_JA.md §7.3）（`ruri` は T4 GPU 上 PyTorch eager、本手法は CPU 上 ONNX Runtime の異種ランタイム・異種ハードウェア比較）かつ N=200 誤発火率を **15.0% → 4.21%** へ大幅に低減しています。
- **自己学習（Nightly Dreaming）ループ実地検証**: 実装範囲の切り分け、3シード＋独立 held-out（N=199）世代別推移、10サイクル連続 Tx-2 ストレス検証、および微細境界汚染に対する境界カナリアゲートの実測結果は [docs/SELF_LEARNING_EVIDENCE_JA.md](docs/SELF_LEARNING_EVIDENCE_JA.md)（スクリプト: `experiments/verify_self_learning_loop.py`）に記録しています。
