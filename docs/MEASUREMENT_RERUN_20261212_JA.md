# 2026-12-12 CPU 実測再検証・技術調査記録（atto-router-pilot）

## 1. 目的

本書は、`atto-router-pilot`（v0.3.2、Physical AI 向け多クラスツール分離・**運動反射 / Motor Reflex** の凍結スナップショット）に同梱された検証スクリプト群を 2026-12-12 時点の CPU 環境で実測再実行し、**何がどの条件で実測され、既存文書と一致・相違したか、相違の原因（環境／条件／実装）は何か、運動反射の形成・抑制・上昇境界として何が読み取れるか、何が未解決か**を第三者が追跡可能な形で記録する技術調査文書である。

> **注（GPU 再計測の統合予定）**: 本調査は CPU オフライン環境での実測記録であり、Google Colab T4 GPU 等での追試結果（`ruri-v3-30m` 比較等）は後日マージ予定である。日付付き履歴スナップショット（`experiments/colab_large_n_results.json`, `verified_at: "2026-12-11"`）は改変せず保持している。

---

## 2. 計測環境・実行条件

| 項目 | 条件 |
| :--- | :--- |
| **実施日** | 2026-12-12 |
| **計算環境** | Linux x86_64 CPU 環境（8 コア、GPU なし、オフラインサンドボックス） |
| **ランタイム** | Python 3.12.3 / PyTorch `2.15.0+cpu` / ONNX Runtime `1.32.0` |
| **推論条件** | `batch_size=1`, `intra_op_num_threads=1`（ONNX Runtime / 計測スクリプト標準） |
| **乱数シード** | `seed=42`（単一シード検証）、`42..44`（3 シード）、`42..46`（5 シード） |
| **詳細 JSON 記録** | [`experiments/cpu_rerun_20261212.json`](../experiments/cpu_rerun_20261212.json) |

---

## 3. 項目別 実測値 vs 文書記載値

| スクリプト / 検証対象 | 実測値（2026-12-12） | 文書記載値 | 判定 |
| :--- | :--- | :--- | :--- |
| `verify_reproducibility.py` | SHA256 4/4 PASS、ONNX `min_cos=1.000000` (CPU p50 `0.342 ms`)、Step C Day 7 `91.7% / 87.5% / FP 0/12 / 783.9 KB`、N=200 `88.5% / 71.7% / FP 6/140 (4.3%)` | `README.md` / `BLOG_JA.md`: Colab CPU `0.214 ms`、Step C `91.7% / 0/12 / 783.9 KiB`、N=200 `88.5% / 4.3%` | 決定論値 **完全一致** / 遅延は環境依存 |
| `reproduce_release_audit.py` | 一致率 `36/36 (100.0%)`、PT `3.360 ms` / ONNX `0.705 ms` (**4.76x**)、Jaccard `0.235 / 0.500 / 0.810`、Low-sim `86.1% / FP 6.0% (6/100)`、異常入力 `PT 0/10 / ONNX 0/10` | `PAPER_JA.md` / `README.md`: `36/36`、v2.1 CPU `2.073 -> 0.450 ms (4.61x)`、Colab CPU `2.329 -> 0.544 ms (4.28x)` | 決定論値 **完全一致** / 遅延は環境依存 |
| `reproduce_critical_audit.py --model-dir ./models` | TF-IDF `79.0% / In=30.0% / FP 0/140`、LOO 3 seeds (`λ_m=0`: `88.0±1.1%` 等)、感度解析、逐次忘却 R3 (`87.5% / FP 5.0%`)、微細ノイズ (10%/20%)、空白正規化すべて一致。`ruri-v3-30m` はオフラインのためスキップ | `PAPER_JA.md` §5（`ruri-v3-30m` 除く） | ローカル部分 **完全一致** / `ruri` スキップ |
| `reproduce_followup_audit.py` | 5 seeds `88.4±0.8% / In=72.3±1.7% / FP 4.7±0.7%`、サンプル効率 `0%->72.2% .. 100%->88.0%`、ASR 摂動すべて一致 | `PAPER_JA.md` §5.5 | **完全一致** |
| `reproduce_scaling_law.py` | Axis A スクラッチ `48K..1.41M` (`83.5%..85.5%`)・Axis B Adapter `r=8..128` (`81.0%..83.7%`) すべて一致；p50 `1.62–5.57 ms` / `2.80–2.91 ms` | `PAPER_JA.md` §5.4 (Axis A/B 部分) | 決定論値 **完全一致** |
| `reproduce_step_c_multiday.py` | Day 7 `91.7% / 87.5% / FP 0/12 / 783.9 KB (0.77 MB)` | `README.md` / `BLOG_JA.md` | **完全一致** |
| `verify_self_learning_loop.py` | Exp A `Held199 65.2±1.0%` (Neg `18.3%`, Past `18.3%`)、Exp B Cycle 10 `70.4%` (Tx-2 RB `5/10`)、Exp C 素通り/遮断/過剰RB すべて一致 | `SELF_LEARNING_EVIDENCE_JA.md` | **完全一致** |
| `reproduce_n200_selfkd.py` | Frozen `79.0%`、Full FT `87.5%`、SelfKD `87.5%`、L2SP+SelfKD `88.5%`、Adapter r=32 `82.5%` すべて一致 | `PAPER_JA.md` §5.2 | **完全一致** |
| `export_onnx.py --out-onnx /tmp/pilot_export_rerun.onnx` | `672,047 B`、`min_cos=1.000000`、CPU p50 `0.305 ms` | 同梱 ONNX `692,689 B`、Colab CPU `0.214 ms` | コサイン **一致** / サイズ・遅延に差 |
| `REFLEX_FORMATION_EVAL_JA.md` §8 インライン (`seed=42`) | Overall `0.89 (178/200)`, InScope `0.75`, FP `7/140`, Wrong-Tool `4`, Over-Esc `11`, 全8サブカテゴリ・全20グリッド一致 | `REFLEX_FORMATION_EVAL_JA.md` §5.2 | **完全一致** |
| 静的検査 (`models/SHA256SUMS.txt`) | 4/4 ファイルの SHA-256・バイトサイズ一致（`sts_fp32.onnx` `605,394 B` 含む） | `SHA256SUMS.txt` / `PROVENANCE.json` | **完全一致** |

---

## 4. 差異の原因分析（環境 / 条件 / 実装の切り分け）

1. **レイテンシ絶対値の差（環境要因）**:
   - **実測**: ONNX Embedder `0.305–0.342 ms` / E2E `0.705 ms` / PyTorch E2E `3.360 ms`（高速化比 **4.76x**）。
   - **既存記載**: v2.1 監査 CPU `0.450 ms / 2.073 ms`（4.61x）、Colab CPU `0.544 ms / 2.329 ms`（4.28x）。
   - **原因**: 同一 `batch=1, intra_op=1` 条件でも、CPU マイクロアーキテクチャ・クロック・OS スケジューラ・PyTorch/ORT バージョン差により絶対レイテンシは変動する。一方、ONNX 化による高速化倍率（約 4.3–4.8x）と 36/36 判定一致率（100.0%）は環境を跨いで安定して再現された。
2. **再エクスポート ONNX ファイルサイズの差（実装・ツールチェーン要因）**:
   - **実測**: `export_onnx.py` 出力 `672,047 B` vs 同梱 `models/pico_intent_ja_90_general_fp32.onnx` `692,689 B`（`-20,642 B`）。
   - **原因**: `torch.onnx.export(..., dynamo=True)` が使用する PyTorch `2.15.0+cpu` のグラフ分解・最適化パスが、初期バンドル時のエクスポーター版と異なるため（グラフ表現の差であり、`min_cos=1.000000` で数値出力は同一）。
3. **`ruri-v3-30m` のスキップ（環境制約）**:
   - **原因**: 今回の実行環境はネットワーク遮断下のサンドボックスであり、Hugging Face Hub から `cl-nagoya/ruri-v3-30m` をダウンロードできなかったため、スクリプトが安全にスキップ行を出力して継続した（`reproduce_critical_audit.py` の `ruri` 比較は未実行）。

---

## 5. 運動反射（Motor Reflex）形成の観点からの解釈

今回の全決定論的数値の再確認により、`atto-router-pilot` における運動反射の 4 側面が再裏付けされた。

1. **レパートリーと非対称形成（Repertoire & Formation）**: `BM25s-MaxP`（語彙一致）と 90K 意味レーン（言い換え・モダリティ分離）の 2 レーン構成により、合成 N=200 上で `88.4–88.5%`（FP `4.2–4.7%`）の運動反射が形成される。
2. **抑制と安全側上昇境界（Inhibition & Escalation Boundary）**: `seed=42` 分解において、In-Scope 誤答 15 件のうち 11 件（73.3%）は `Over-Escalation`（`state_mismatch` 5、`deictic_guard` 4、`neg_bank_suppressed` 2）であり、誤発火より先に System 2 へ安全に逃がす境界設計が機能している。一方、登録済み指示語パターンに一致しない `deictic`（1/12）や、空間・フィラー混入時の残存 FP（`6.4%`〜`10.7%`）が境界の限界として残る。
3. **経験の偏りによる反射劣化（Exp A/B/C の教訓）**: 通常ログのみを夜間学習させた場合（Exp A）、独立 `Held199` の否定精度が `35.0% → 18.3%`、過去形が `20.0% → 18.3%` へ低下する。また微細境界汚染は `Orig 60` のみを監視するゲートを素通りし（Exp C: `Held199 FP 44.6% → 47.5%`）、逆に汚染と重複しないカナリア（0/6）は正常日の昇格まで止めてしまう（`Gen v0` 停止）。

---

## 6. 未解決事項と理由

| 項目 | 未解決の理由 | 代替確認・必要条件 |
| :--- | :--- | :--- |
| **`cl-nagoya/ruri-v3-30m` CPU/GPU 比較** | サンドボックスにネットワーク接続がなく HF Hub 取得不可 | ネットワーク接続 + Colab T4 GPU 環境で `reproduce_critical_audit.py` を実行 |
| **Colab CPU/T4 遅延 (`0.544 / 8.69 ms`)** | GPU 非搭載 CPU 環境のため | `experiments/colab_large_n_verification.ipynb` セル 3・6 の Colab 再実行 |
| **51K–962K 統制蒸留 + MASSIVE 18 (`PAPER_JA` §5.4)** | 学習スクリプト・ハイパーパラメータ・MASSIVE データ分割がリポジトリ未同梱 | GPU 環境があっても再構築なしでは再現不可（`reproduce_scaling_law.py` は 48K–1.41M スクラッチと Adapter のみ実装） |
| **`pico_intent_ja_90_sts_fp32.onnx` の生成来歴** | 学習・export スクリプト未同梱 | `SHA256SUMS.txt` およびサイズ（`605,394 B`）の一致を確認済み |
| **事前学習 3 段階 (`training/*.py`)・初期記録 (`15.4%->7.7%`, `0.0374`)** | 外部データ取得・T4/L4 GPU が必要／先行開発時スクリプト未同梱 | `models/PROVENANCE.json` で来歴と未確定項目（`max_articles` 40k/60k）を明記 |
| **実 ASR・ARM64 実機・長期連続自己学習** | ハードウェア・実環境発話ログが未計測 | 今後の実機検証課題（`REFLEX_FORMATION_EVAL_JA.md` §7） |
