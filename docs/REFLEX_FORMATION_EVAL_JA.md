# 運動反射（ツール分離）の形成と評価：atto-router-pilot の特性・境界・限界

本書は、`atto-router-pilot`（`pico-intent-router` v2.1 / v0.3.2）を **運動反射（Motor Reflex：ツール直接分離＋安全棄却）** の形成・抑制・意識（System 2）への上昇境界という観点から整理した技術評価文書である。記載するすべての数値は、既存の実測結果（[PAPER_JA.md](PAPER_JA.md)、[TECHNICAL_REPORT_JA.md](TECHNICAL_REPORT_JA.md)、[SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md)、[README.md](../README.md)、`experiments/colab_large_n_results.json`）および §8 に手順を明記した無改変コードでの読み取り専用再現集計（`seed=42` 単一シード補助内訳）に基づく。

---

## 1. 本書の位置づけと「運動反射（ツール分離）」の定義

### 1.1 Physical AI における 3 階層責務モデルと運動反射
`atto-router-pilot` における運動反射とは、生活支援ロボット・スマート家電向け発話を受け取り、**個別スキル（10〜12 ツール）への直接ディスパッチと危険側発話（OOS・否定・過去形・状態不整合）の安全棄却（`escalate_system2`）を同時に行うマルチクラス＋棄却型ルーター**である（[PAPER_JA.md](PAPER_JA.md) §1, §3、[README.md](../README.md) 冒頭）。

- **3 階層責務モデル**:
  - **Layer -1（安全工学・ML 外）**: ハードウェア非常停止、ウェイクワード（KWS）、物理インタロック等（本リポジトリの ML ルーター外で担保）。
  - **Layer 0（運動反射・本リポジトリ）**: `PhysicalAIRouter` による高速なツール分離と安全側エスカレーション（CPU `0.450 ms` / Colab CPU `0.544 ms`）。
  - **Layer 1（熟考・System 2）**: 複合意図・曖昧指示・雑談・状態不整合を受け取る LLM／プランナ。
- **非対称な誤りコスト**: 物理アクチュエーションの誤実行（`FP_Exec`：OOS を実行してしまう誤り、および `Wrong-Tool`：別スキルを誤実行する誤り）が、安全側の過剰エスカレーション（`Over-Escalation`）よりはるかに高いコストを持つ。

### 1.2 凍結スナップショットとしての立場と共通来歴の注記
本リポジトリ（v0.3.2）は論文実証・再現用の**コード凍結スナップショット**であり、汎用 `SYSTEM_1` / `SYSTEM_2` 2 値選別を行う `pico-s1s2-router` とは**別目的の独立プロジェクトであり統合しない**。ベース埋め込みモデル `PicoIntent-JA-90`（90,912 パラメータ、SentencePiece Unigram `vocab=3,072`、日本語 Wikipedia MLM + `ruri-v3-310m` 汎用蒸留）および 2 レーン・Nightly Dreaming 設計思想は [NOTICE](../NOTICE) および [models/PROVENANCE.json](../models/PROVENANCE.json) に記載された共通の来歴に基づく。なお、将来の共通コア境界（`TextEmbedder` 等）は現行メインライン側（`pico-s1s2-router`）で先行整備されており、本凍結版 v0.3.x には未適用である。

---

## 2. 運動反射のレパートリー（スキルプロトタイプ・負例バンク・物理状態前提）

### 2.1 マルチクラス Mean プロトタイプ＋文字 2–3gram `BM25s`
`PhysicalAIRouter` は、初期 10 スキル（Nightly Dreaming により `clean_area`, `patrol_room` を追加し動的 12 スキルへ拡張）の正例を **Mean プロトタイプ** として保持し、文字 2–3gram `BM25s-MaxP` と融合する（[PAPER_JA.md](PAPER_JA.md) §3.2、[README.md](../README.md) 冒頭）。
- **Unpadded `batch=1` と `strip_spaces=True`**: パディング長による単文埋め込みの最大 `0.0374` 変動を排除するため全工程で Unpadded `batch=1` を採用し、さらに `strip_spaces=True` により ASR スペース分断ノイズの FP を `10.0% → 6.4%` へ低減した（[TECHNICAL_REPORT_JA.md](TECHNICAL_REPORT_JA.md) サマリー・第2章、[PAPER_JA.md](PAPER_JA.md) §3.2）。

### 2.2 OOS 負例 MaxP 抑制バンクと事後物理状態前提
- **OOS 負例バンク（MaxP）**: 否定・過去形・類似語彙 OOS を局所的に抑制し、2 レーン＋負例バンク構成により初期 `FP_Exec` を `15.4% → 7.7%` へ半減させた（[TECHNICAL_REPORT_JA.md](TECHNICAL_REPORT_JA.md) エグゼクティブサマリー）。
- **事後物理状態前提**: `holding`, `paused`, `has_appliance` を事前照合し、物理状態と矛盾するスキル実行を構造的に棄却する（[PAPER_JA.md](PAPER_JA.md) §3.2, §5.3）。

### 2.3 超小型領域の容量飽和（51K–962K）と PEFT 逆転現象
51K〜962K の統制蒸留スケーリング検証において、ハイブリッド構成は `91K`（`90.5%`, FP `3.3%`）〜`139K`（`90.7%`, FP `3.6%`）で非線形に飽和した。一方、凍結 `PicoIntent-JA-90` 上の `ResidualBottleneckAdapter`（`r=8..128`, 17K–263K）は `81.3–83.3%`（FP `7.9–9.0%`）で横ばいとなり、90K 級ではアンカー付き Full FT（`L2-SP + SelfKD`）が優位となる **PEFT 逆転現象** が確認された（[PAPER_JA.md](PAPER_JA.md) §5.4, §6、[TECHNICAL_REPORT_JA.md](TECHNICAL_REPORT_JA.md) サマリー）。

---

## 3. 反射の形成過程（Nightly Dreaming Tx-1 / Tx-2 と「経験の偏り → 反射の偏り」）

### 3.1 Step C 7 日間自律運用（10 シード）と新スキル定着
`NightlyDreamingCompiler` は、`Tx-1`（新スキル追加・正例追加・`compress_negative_bank`・`auto_calibrate_tau_abs`）と `Tx-2`（`InfoNCE + L2-SP + SelfKD` 継続微調整）の 2 トランザクションで運動反射を成長させる（[SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) §1.1）。
- **Step C 7 日間自律運用（10 シード `42..51`）**（`experiments/colab_large_n_results.json` `stepc_10seed`、[README.md](../README.md) §10シード）:
  - Day 4 汚染自動ロールバック率: **`10/10 (100.0%)`**
  - Day 7 Unseen 36 Overall: **`92.78% ± 2.34%`**（95% CI `±1.68%`）、In-Scope: **`89.17% ± 3.51%`**、FP: **`0.00% ± 0.00%`**（全シード `0/12`）、カートリッジ **`0.77 MiB`**。

### 3.2 経験の偏り → 反射の偏りの実測（実験 A / B）
`experiments/verify_self_learning_loop.py` による独立 `Held199` 追跡では、**「経験（ログ）の偏りがそのまま反射の偏りになる」** 現象が定量的に観測された（[SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) §3.1–3.2）。

| 実験条件 | 対象・推移 | 観測された反射の偏りと回復 | 出典 |
| :--- | :--- | :--- | :--- |
| **実験 A**（3 シード `42..44`、通常ログのみ） | `Day7-36`: `44.4% → 93.5 ± 1.6%` (FP `0.0%`)<br>`Held199`: Overall `51.3% → 65.2 ± 1.0%` | ログに否定・過去形の負例が 1 件も含まれないため、`Held199` の **否定 `35.0% → 18.3%`**・**過去形 `20.0% → 18.3%`** へ低下（FP `36.0%`）。 | `SELF_LEARNING_EVIDENCE_JA.md` §3.1 |
| **実験 B**（`seed=42`、10 サイクル連続 Tx-2 + Cycle 7 負例投入） | `Orig 60`: `95.0% → 98.3%`（破局的忘却なし）<br>Tx-2 は 10 回中 5 回ロールバック | Cycle 7 に否定・過去形負例を投入した直後から、`Held199` FP `30.2% → 23.0–24.5%`、**否定 `15.0% → 40.0–45.0%`**、**過去形 `25.0% → 45.0–50.0%`** へ回復。 | `SELF_LEARNING_EVIDENCE_JA.md` §3.2 |

### 3.3 逐次忘却試験と境界サンプル効率
- **逐次 3 ラウンド忘却試験**: Naive FT は R2 で否定棄却が `85% → 55%`（`-30 pt`）へ崩壊したのに対し、`L2-SP + SelfKD` は R3 完了時で N=200 `87.5%`・FP `3.6%`（**否定 `90%` / 過去形 `100%` / Hard OOS `95%`**）を維持した（[PAPER_JA.md](PAPER_JA.md) §5.5）。
- **境界サンプル効率**: 否定・過去形・Hard OOS 等の境界獲得には、各軸 **15–20 件** の代表的な負例カバレッジが有効であり、少数オンラインログのみ（実験 B）では N=200 バッチ学習水準（Overall `88.35%` / FP `4.21%`）に届かない（[TECHNICAL_REPORT_JA.md](TECHNICAL_REPORT_JA.md) エグゼクティブサマリー、[SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) §3.2、`experiments/colab_large_n_results.json` `n200_10seed`）。

---

## 4. 抑制系の効きと限界（Layer -1・サニティ/構造ガード・状態チェック・カナリア・ロールバック）

### 4.1 サニティガード・構造/状態ガード・OOS 負例バンクの寄与
- **異常入力サニティガード**: 空文字・絵文字のみ・120 文字超スパム等の異常入力 10 種に対し、誤実行を **`2/10 → 0/10`**（PyTorch・ONNX 双方）へ抑制した（[PAPER_JA.md](PAPER_JA.md) §5.6、[README.md](../README.md) §主要検証結果）。
- **Leave-One-Out アブレーション（N=200、3 シード `42..44`）**（[PAPER_JA.md](PAPER_JA.md) §5.3）:

| 構成 | N=200 Overall | In-Scope | FP 率 | 否定 / 過去形 / Hard OOS |
| :--- | :---: | :---: | :---: | :---: |
| **Full (`L2-SP + SelfKD + L_margin`)** | `87.0 ± 0.7%` | `68.9%` | `5.2 ± 0.7%` | `90% / 100% / 93%` |
| **w/o 構造・状態ガード** | **`71.0 ± 0.4%`** | `73.9%` | **`30.2 ± 1.2%`**（`5.2%` から悪化） | `90% / 100% / 93%` |
| **w/o OOS 負例バンク** | `81.7 ± 0.6%` | `66.7%` | **`11.9 ± 0.7%`** | `68% / 98% / 85%` |
| **w/o 意味レーン (`wb=1.0`)** | `85.0 ± 0.0%` | `80.0%` | **`12.9 ± 0.0%`** | `70% / 90% / 80%` |
| **w/o BM25s (`wb=0.0`)** | `80.0 ± 1.1%` | **`48.9%`** | `6.7 ± 0.9%` | `100% / 100% / 93%` |
| **w/o `L_margin` (`λ_m=0`, v2 採用)** | **`88.2 ± 0.8%`** | **`71.7%`** | **`4.8 ± 0.3%`** | **`92% / 100% / 90%`**（簡素化で改善） |

### 4.2 露骨汚染 vs 微細境界汚染とカナリアゲート（実験 C）
`experiments/verify_self_learning_loop.py`（`seed=42`）により、汚染の種類とカナリア重複度による遮断挙動が実測されている（[SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) §3.3）。

- **露骨汚染（Day 4 型）**: 通常回帰ゲート（`Orig 60`）のみで確実にロールバック（10 シード検証でも `10/10` 阻止）。
- **微細境界汚染（否定・過去形の誤ラベル）**:
  - **通常ゲートのみ (`Orig 60`)**: **Tx-1 が素通り（`Gen v2`）**し、`Held199` FP が `44.6% → 47.5%`（否定 `30% → 20%`、過去形 `20% → 15%`）へ悪化。
  - **通常 + 既知境界カナリア（`N=6`、汚染と 4/6 一致）**: 微細汚染を **Tx-1 で即座にロールバック阻止（`Gen v1` 維持）**し、続く回復サイクルで `Held199` `60.3%`（FP `38.1%`）へ成長。

### 4.3 未知汚染に対する抑制系の限界
同実験 C の対照検証（`DISJOINT_BOUNDARY_CANARY_SET`、`N=6`、汚染と `0/6` 一致）では、初期状態（Day 0）の `init_canary_fp = 2/6` に対し、**正常な Day 1・Day 2 の家電操作正例追加でも `CanaryFP = 3/6 > 2/6` となり過剰ロールバック（`Gen v0` 停止）**が発生した（[SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) §3.3）。したがって、境界適応前の少数カナリアは「監視リスト登録済みの既知境界発話の誤ラベル遮断」として位置づけるべきであり、未知の微細汚染表現に対する万能な汎化検知器ではない。

---

## 5. 意識（System 2）への上昇境界（ツール間マージン・棄却・エスカレーション特性）

### 5.1 2 段階安全ゲートと感度プラトー
`PhysicalAIRouter` は、(1) `top1_score >= tau_abs`（絶対確信度）、(2) `top1_score - top2_score >= tau_margin`（ツール間分離マージン）、(3) `top1_score - neg_max >= neg_margin`（負例バンク余裕）の 2 段階安全ゲートで、未達の場合は意識側（`escalate_system2`）へ上昇させる（[PAPER_JA.md](PAPER_JA.md) §3.2）。感度解析では `wb ∈ [0.50, 0.75]`、`tau_abs ∈ [0.10, 0.30]` に広い安定プラトーが確認されている。

### 5.2 N=200 におけるカバレッジ対実行精度・FP 率曲線および In-Scope 誤答分解
主結果である **N=200 10 シード（`seed=42..51`）** の標準成績は Overall **`88.35% ± 1.06%`**、In-Scope **`71.00% ± 2.25%`**、FP 率 **`4.21% ± 0.86%`**（否定 `93.00 ± 3.50%`、過去形 `100.00 ± 0.00%`、Hard OOS `92.00 ± 3.50%`）である（`experiments/colab_large_n_results.json` `n200_10seed`、[README.md](../README.md) §10シード）。

これに対し、運動反射の核心である「他ツール誤実行（Wrong-Tool）vs 安全側エスカレーション（Over-Escalation）」の分離と `tau_abs × tau_margin` 上昇境界を確認するため、`reproduce_critical_audit.py` と同一条件（`seed=42`, `epochs=40`, `l2sp=0.01`, `self_kd=0.50`, `margin_weight=0.0`）の **単一シード補助内訳** をコード無改変で実測した（§8 再現手順）。

**標準動作点（`tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02`、`seed=42` 補助内訳）**:
- 全体: Overall `89.00% (178/200)`, In-Scope `75.00% (45/60)`, FP `7/140 (5.00%)`, 実行カバレッジ `28.00% (56/200)`
- **全 8 サブカテゴリ内訳**: `colloquial_asr_indirect` `45/60 (75.0%)`, `deictic` `11/12 (91.7%)`, `hard_oos_overlap` `18/20 (90.0%)`, `monologue_tv_oos` `38/40 (95.0%)`, `multi_intent` `12/12 (100.0%)`, `negation_prohibition` `19/20 (95.0%)`, `past_tense_confirm` `20/20 (100.0%)`, `state_mismatch` `15/16 (93.8%)`
- **In-Scope 60 件の誤答分解（15 件）**:
  - **他ツール誤実行（`Wrong-Tool`）**: **`4/60 (6.67%)`**（`resume_motion→pause_motion` 2 件、`return_to_dock→pause_motion` 1 件、`report_status→patrol_room` 1 件）
  - **安全側エスカレーション（`Over-Escalation`）**: **`11/60 (18.33%)`**（`state_mismatch` 5 件、`deictic_guard` 4 件、`neg_bank_suppressed` 2 件）。In-Scope 誤答の `73.3% (11/15)` は安全側への過剰上昇であり、物理的誤実行ではない。

**`tau_abs × tau_margin` カバレッジ対実行精度・FP 率表（N=200, `seed=42` 補助内訳）**:

| `tau_abs` | `tau_margin` | カバレッジ (実行数/200) | 実行精度 (正実行/実行数) | In-Scope (/60) | Wrong-Tool | FP (/140) | Overall (/200) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10–0.25` | `0.00–0.05` | `56/200 (28.0%)` | `45/56 (80.4%)` | `45/60 (75.0%)` | `4` | `7/140 (5.00%)` | **`89.00%`** |
| `0.10–0.25` | `0.10` | `51/200 (25.5%)` | `42/51 (82.4%)` | `42/60 (70.0%)` | `3` | `6/140 (4.29%)` | `88.00%` |
| `0.10–0.25` | **`0.15`** | `49/200 (24.5%)` | **`41/49 (83.7%)`** | `41/60 (68.3%)` | `3` | **`5/140 (3.57%)`** | `88.00%` |
| `0.35` | `0.05` | `47/200 (23.5%)` | `37/47 (78.7%)` | `37/60 (61.7%)` | `4` | `6/140 (4.29%)` | `85.50%` |
| `0.35` | `0.15` | `42/200 (21.0%)` | `34/42 (81.0%)` | `34/60 (56.7%)` | `3` | `5/140 (3.57%)` | `84.50%` |
| `0.50` | `0.05` | `40/200 (20.0%)` | `32/40 (80.0%)` | `32/60 (53.3%)` | `3` | `5/140 (3.57%)` | `83.50%` |
| `0.50` | `0.15` | `38/200 (19.0%)` | `31/38 (81.6%)` | `31/60 (51.7%)` | **`2`** | `5/140 (3.57%)` | `83.00%` |

- `tau_abs ∈ [0.10, 0.25]` は完全なプラトーを形成し、ツール間マージン `tau_margin` を `0.05 → 0.15` へ引き上げると実行精度が `80.4% → 83.7%` へ上昇し、`Wrong-Tool`（`4 → 3`）と `FP`（`5.00% → 3.57%`）がともに減少する。

### 5.3 表層暗記ではない一般化と 404× 外部ベースライン比較・ONNX 展開
- **低表層類似度（Jaccard `< 0.35`, `n=144`）**: Overall **`86.1%`**, FP **`6.0%`**, 否定 **`92%`**, 過去形 **`100%`**, Hard OOS **`94%`**（[PAPER_JA.md](PAPER_JA.md) §5.6、[README.md](../README.md) §主要検証結果）。
- **404× 凍結（非FT）外部ベースライン比較（`ruri-v3-30m`, 36.7M params, `wb=0.50`）**: Overall `85.0%`, FP `21/140 (15.0%)`, 否定 `65%`, Colab CPU `16.01 ms` / T4 GPU `8.69 ms` (p95 `10.50 ms`)。対して本モデル（90.9K）は Day 7 ONNX 展開で判定 **`36/36 (100%)` 一致**、v2.1 監査 CPU **`0.450 ms`**（PyTorch `2.073 ms` 比 `4.61×`）、Colab CPU **`0.544 ms`** を達成（[README.md](../README.md) §10シード、`experiments/colab_large_n_results.json`）。※ TF-IDF+LogReg は Overall `79.0%` / FP `0.0%` だが InScope `30.0%` と過保守。

---

## 6. 弱点の定量化

| 弱点・失敗モード | 定量値 | 出典 |
| :--- | :--- | :--- |
| **否定・過去形の経験欠落低下** | 実験 A（通常ログのみ）で `Held199` 否定 `35.0% → 18.3%`、過去形 `20.0% → 18.3%` | `SELF_LEARNING_EVIDENCE_JA.md` §3.1 |
| **オンライン少量ログ vs バッチ学習のギャップ** | 実験 B Cycle 10 (`Held199` Overall `70.4%`, FP `24.5%`) vs N=200 バッチ (`88.35%`, FP `4.21%`) | `SELF_LEARNING_EVIDENCE_JA.md` §3.2, `colab_large_n_results.json` |
| **非重複カナリアの正常日過剰ロールバック** | 実験 C 対照 (`0/6` 重複) で Day 1/2 正常追加時に `CanaryFP 3/6 > 2/6` で `Gen v0` 停止 | `SELF_LEARNING_EVIDENCE_JA.md` §3.3 |
| **保守的 In-Scope 再現率と Wrong-Tool** | N=200 10 シード In-Scope **`71.00 ± 2.25%`**；`seed=42` 補助分解で Over-Esc `18.33%` / Wrong-Tool `6.67%` | `colab_large_n_results.json` (`n200_10seed`), §5.2 補助内訳 |
| **ASR スペース分断ノイズの残存 FP** | `strip_spaces=True` で低減するもスペース分断 FP **`6.4%`**（フィラー `5.0%`、ひらがな `3.6%`）が残存 | `PAPER_JA.md` §5.5 |

---

## 7. 未測定事項の一覧（現時点で主張できないこと）

以下の項目は現時点で未測定であり、本リポジトリの実測からは主張できない。

### 共通の未測定事項
1. **外部実運用ログ・複数話者・第三者作成データでの評価**（現行データセットは独立 held-out を含めすべて作成者による合成データ）。
2. **エッジ実機（Raspberry Pi 5 / Jetson Orin Nano 等 ARM64 CPU）での実測レイテンシ（p50/p95/p99）・メモリ・消費電力**（現行の v2.1 監査 CPU / Colab CPU とも CPU 型番未記録）。
3. **実 LLM ジャッジの誤り率を含む長期自己強化ドリフト**（夜間ログ収集・教師合成パイプラインのオンライン運用試験）。

### `atto-router-pilot` 固有の未測定事項
1. **実マイク・残響下での実 ASR パイプライン統合評価**（現行はテキスト規則摂動のみ）。
2. **20 ツール以上へのスケーリング時のツール間誤選択（Wrong-Tool）と OOS 誤実行の挙動**（現行は 10→12 スキル）。
3. **ツール別リスク階層（`read_only` vs 不可逆アクチュエーション）に基づく重み付き物理リスク評価、状態 TTL 鮮度切れ、および System 2 通信断時のオフライン縮退挙動**。
4. **境界適応後（例: バッチ FT 後・Cycle 7 以降）の状態に対する非重複カナリアの回帰検知特性**（実験 C は Day 0 未適応状態からのみ測定）。
5. **実ロボット制御（ROS 2 / スマート家電）および Layer -1 KWS との実測結合**。

---

## 8. 出典・再現コマンド一覧

- **一次出典**:
  - [PAPER_JA.md](PAPER_JA.md)（§1, §3.2, §5.1–5.7, §6）
  - [TECHNICAL_REPORT_JA.md](TECHNICAL_REPORT_JA.md)（サマリー・第2章）
  - [SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md)（§1–§4）
  - [README.md](../README.md)（主要検証結果・10シード統計検証）
  - `experiments/colab_large_n_results.json`（`stepc_10seed`, `n200_10seed`, `colab_external_baselines_n200`）
- **既存実験スクリプト**:
  - 一括検証: `.venv/bin/python experiments/verify_reproducibility.py --model-dir ./models`
  - 公開前監査: `.venv/bin/python experiments/reproduce_release_audit.py --model-dir ./models --cartridge-dir ./.tmp_verify_cartridge`
  - 批判的査読追試: `.venv/bin/python experiments/reproduce_critical_audit.py --model-dir ./models`
  - 自己学習ループ実地検証: `PYTHONPATH=src:experiments .venv/bin/python experiments/verify_self_learning_loop.py --model-dir ./models`
- **§5.2（`seed=42` 単一シード補助内訳：全 8 サブカテゴリ・Wrong-Tool vs Over-Escalation・`tau_abs × tau_margin` 表）のコード無改変再現コマンド**:
  ```bash
  PYTHONPATH=src:experiments .venv/bin/python -c '
  import json
  from collections import Counter
  from pathlib import Path
  from pico_intent_router import DreamingConfig, PhysicalAIRouter, PicoIntentEmbedder, contrastive_boundary_finetune, evaluate_router, load_jsonl
  from reproduce_n200_selfkd import build_training_corpus

  cand = json.loads(Path("configs/physical_ai_candidates.json").read_text(encoding="utf-8"))
  n200 = load_jsonl(Path("data/eval_physical_ai_v2_200.jsonl"))
  skills_tr, negs_tr = build_training_corpus(cand)
  base = PicoIntentEmbedder.from_pretrained("models/pico_intent_ja_sp.model", "models/pico_intent_ja_90.safetensors")
  ft, _ = contrastive_boundary_finetune(base, skills_tr, negs_tr, DreamingConfig(seed=42, epochs=40, self_kd_weight=0.50, l2sp_weight=0.01, margin_weight=0.00))
  r0 = PhysicalAIRouter(ft, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=0.25, tau_margin=0.05, neg_margin=-0.02)
  res = evaluate_router(r0, n200)
  print("Overall:", res["overall"], "InScope:", res["in_scope"], "FP:", res["fp"], res["fp_rate"])
  print("Subcats:", {k: "{}/{}".format(v["ok"], v["tot"]) for k, v in sorted(res["by_subcat"].items())})
  wt = [e for e in res["errors"] if e[1] != "escalate_system2" and e[2] != "escalate_system2"]
  oe = [e for e in res["errors"] if e[1] != "escalate_system2" and e[2] == "escalate_system2"]
  print("Wrong-Tool:", len(wt), "Over-Esc:", len(oe), Counter(e[3] for e in oe))
  for ta in (0.10, 0.20, 0.25, 0.35, 0.50):
      for tm in (0.00, 0.05, 0.10, 0.15):
          r = PhysicalAIRouter(ft, skills_tr, negs_tr, deictic_patterns=cand["deictic_patterns"], wb=0.50, tau_abs=ta, tau_margin=tm, neg_margin=-0.02)
          ex = ex_ok = wt_n = fp_n = ok_n = 0
          for it in n200:
              p = r.route(it["text"], it["robot_state"]).action; e = it["expected_action"]
              ok_n += (p == e)
              if p != "escalate_system2":
                  ex += 1; ex_ok += (p == e); wt_n += (e != "escalate_system2" and p != e); fp_n += (e == "escalate_system2")
          print(f"ta={ta:.2f} tm={tm:.2f} cov={ex}/200 prec={ex_ok}/{ex} wt={wt_n} fp={fp_n}/140 ov={ok_n}/200")
  '
  ```
