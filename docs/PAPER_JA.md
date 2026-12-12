# 極小日本語埋め込みモデルによる自律継続学習型フィジカル AI 意図ルーター：非対称 2 レーン構造・安全昇格ゲートおよび超小型領域のスケーリング特性（v2.1 公開版）

> **位置づけ（v2.1 稿と後続の境界評価）**: 本稿は v2.1 時点の凍結文書であり、v2.1 以降の自己学習ループの実装範囲・Held199 低下・カナリア境界および未測定領域の詳細は [SELF_LEARNING_EVIDENCE_JA.md](SELF_LEARNING_EVIDENCE_JA.md) と [REFLEX_FORMATION_EVAL_JA.md](REFLEX_FORMATION_EVAL_JA.md) を参照してください。

**Self-Learning Intent Routing for Physical AI via Ultra-Compact Japanese Embeddings: Asymmetric Two-Lane Architecture, Decoupled Promotion Gates, and Sub-Million Parameter Scaling Laws (Version 2.1)**

- **日付**: 2026年12月（改訂版 v2.1 / GitHub 公開検証対応）
- **再現パッケージ**: 本リポジトリ v0.3.2（`pytest` 16/16 合格、`training/` ゼロからの3段階事前学習スクリプト・`experiments/verify_reproducibility.py`・`experiments/reproduce_critical_audit.py`・`experiments/reproduce_release_audit.py`・`examples/demo_cli.py` 同梱）
- **ライセンス**: コード Apache-2.0 / 学習済み重み（`models/`）CC BY-SA 4.0（詳細は `models/MODEL_CARD.md`）

---

## 概要（Abstract）

フィジカル AI（生活支援ロボット・実環境エージェント等）における自然言語意図ルーティングでは、ルールベースでは対処できない日本語の口語揺らぎやモダリティ境界（否定・過去形確認・語彙重複の範囲外発話）を安全に判定しつつ、毎回クラウド上の大規模言語モデル（System 2）へ依存せずにエッジ CPU 上で数ミリ秒・1 MB 未満で応答し、さらに日々の運用から壊れずに継続適応する機構が求められる。本論文では、90,912 パラメータ（約 366 KB）の極小日本語 Transformer 埋め込みモデル `PicoIntent-JA-90` と文字 2–3gram `BM25s-MaxP` を組み合わせた非対称 2 レーン構成（正例 Mean プロトタイプ＋負例 MaxP 抑制バンク）、ならびに System 2 の解決ログを夜間バッチで System 1 へ定着させる「分離 2 トランザクション Nightly Dreaming（Tx-1: インデックス・新スキル・負例バンク更新、Tx-2: L2-SP + 表現空間自己蒸留アンカー SelfKD による継続微調整）」を提案する。

批判的査読追試および公開前クリティカル監査に基づく改訂版（v2.1）では、(1) Leave-One-Out アブレーションにより冗長と判明した補助マージン損失 `L_margin` を除去して目的関数を `InfoNCE + L2-SP + SelfKD` へ簡素化し、(2) 境界保持カナリアゲート（Boundary Canary Gate）・学習推論一貫の空白正規化（`strip_spaces=True`）・異常入力サニティガード（空／非言語記号のみ／120文字超の安全棄却）を統合した。厳格なゼロリーク環境下での実験により、7 日間自律運用シミュレーションにおいて意図的な誤ラベル汚染を自動ロールバックしつつ最終未見 36 問で Overall 91.7%（FP 0/12、カートリッジ 0.77 MiB）を達成し、さらに微調整後カートリッジを FP32 ONNX へ展開することで判定一致率 36/36（100.0%）を保ったままエンドツーエンド CPU 中央値 **0.450 ms（4.61 倍高速化、v2.1 監査環境 CPU）** を実証した。研究用 4 軸境界ベンチマーク（N=200）では、正規表現ゼロで Overall 88.2 ± 0.8%、FP_Exec 4.8 ± 0.3%（否定 92%、過去形 100%、Hard OOS 90%）を達成し、表層重複の少ない低 Jaccard（`< 0.35`, n=144）層別スライスでも否定 92%・過去形 100%・Hard OOS 94%・FP 6.0% を維持した。約 404 倍規模の凍結（非FT）汎用埋め込みモデル `ruri-v3-30m`（FP_Exec 15.0%、CPU 5.45 ms）に対し、CPU 遅延約半分かつ誤実行率約 1/3 以下というパレート優位性を示すとともに、51K〜962K スケーリング検証と凍結 Adapter 拡張（`r=8..128`）を通じ、91K〜139K での非線形飽和と「PEFT 逆転現象」を明らかにした。

**Abstract (English)**: Intent routing for Physical AI systems requires fast, low-footprint on-device execution while strictly minimizing false-positive physical actions (`FP_Exec`) on linguistically nuanced out-of-scope (OOS) utterances such as Japanese negation, past-tense confirmations, and keyword-overlapping queries. We present a self-learning System 2-to-System 1 cognitive compiler built upon an ultra-compact 90K-parameter Japanese Transformer encoder (`PicoIntent-JA-90`, ~366 KB) fused with character n-gram `BM25s-MaxP`. Our architecture combines an asymmetric prototype design, deterministic input sanity and structural guards, post-scoring physical state precondition checks, and a decoupled two-transaction Nightly Dreaming loop (Tx-1 for frozen-weight index/skill/negative-bank updates; Tx-2 for contrastive boundary fine-tuning regularized by L2-SP and Functional Self-Distillation Anchor, SelfKD). Exporting the fine-tuned Day 7 cartridge to FP32 ONNX achieves 36/36 (100.0%) decision agreement with PyTorch on Day 7 Unseen 36 (Overall 91.7%, FP 0/12) at 0.450 ms CPU median latency (4.61x speedup, v2.1 single-CPU audit env; 0.705 ms / 4.76x in 2026-12-12 CPU rerun, batch=1). On a 200-sample Japanese semantic-boundary benchmark, our simplified objective (`InfoNCE + L2-SP + SelfKD`) achieves Overall 88.2 ± 0.8% and `FP_Exec` 4.8 ± 0.3% (3 seeds)—and retains 92% negation, 100% past-tense, and 94% Hard OOS rejection even on the low surface-overlap subset (max char n-gram Jaccard `< 0.35`, n=144)—outperforming a ~404x larger frozen (non-fine-tuned) general-purpose model (`ruri-v3-30m`, `FP_Exec` 15.0%, 5.45 ms) with half the latency and under one-third the error rate.

**キーワード**: フィジカル AI、意図ルーティング、極小埋め込みモデル、継続学習、破局的忘却防止、範囲外発話検出、スケーリング則、ONNX Runtime

---

## 1. はじめに

生活支援ロボットやスマート家電連携エージェントをはじめとするフィジカル AI が日常環境で継続稼働する際、自然言語による指示解釈には特有の制約が存在する。第一に、クラウド上の大規模言語モデル（LLM / VLM、以下 System 2）を毎発話呼び出す構成は、通信遅延・推論コスト・オフライン耐性の面で高頻度な操作指示に適さない。第二に、正規表現やキーワード一致によるルールベース実装は、口語表現・音声認識（ASR）の揺らぎ、さらには「エアコンは消さないで」（否定）や「さっき電気消したっけ？」（過去形確認）といった日本語特有のモダリティ境界に対して極めて脆弱である。第三に、物理世界へ直接作用するシステムでは、実行すべき指示を上位 LLM へ回す過保守エラーよりも、実行してはならない発話を誤って実行する誤実行（False Positive Execution: `FP_Exec`）のリスクが圧倒的に大きい。

本論文では、この「ルールでは解けず、かつ毎回汎用大型 LLM にも任せたくない」領域に対し、極小日本語埋め込みモデル（`PicoIntent-JA-90`）を核とした **System 2 → System 1 認知コンパイラ（Pico-Intent-Router）** を提案する。本研究で独自構築したベースモデル `PicoIntent-JA-90`（90,912 パラメータ、約 366 KB）は、NeuML 社が公開した英語向け極小埋め込みモデル（`NeuML/atto-90k-2048d-embeddings`, Apache-2.0）のアーキテクチャ設計を参考にしつつも、同社の公式モデルではなく、商標・帰属上の独立性を明確にするため独自名称を付与し、1024 次元化・日本語 SentencePiece Unigram（語彙 3,072, `byte_fallback=True`）・日本語 Wikipedia 6 万文 MLM・`cl-nagoya/ruri-v3-310m` からの JSNLI 汎用蒸留によって独自構築・学習したモデルである。また、緊急停止（Safety Preemption）を機械学習ルーティングのスコープから意図的に分離し、プロダクト実装における **Layer -1（決定論的インターロック・専用 KWS、`< 0.1 ms`）** として独立配置する 3 階層責務モデルを定義する。

本研究の主な貢献は以下の 4 点である。

1. **非対称 2 レーン・エッジ意図ルーターの設計と実装知見**: `PicoIntent-JA-90`（90,912 パラメータ）と文字 2–3gram `BM25s-MaxP` を組み合わせ、正例 Mean プロトタイプと負例 MaxP 抑制バンクの非対称設計、事前入力サニティ・構造ガード、事後状態前提チェックを統合した。バッチパディング長依存性を排除する Unpadded `batch=1` エンコードおよび一貫空白正規化（`strip_spaces=True`）、さらに FP32 ONNX 変換による 0.45 ms エンドツーエンド推論を確立した。
2. **分離 2 トランザクション Nightly Dreaming と境界カナリアゲート**: インデックス・新スキル・圧縮負例バンクの更新（Tx-1）と重み微調整（Tx-2）を分離し、汎用回帰セット（Orig 60）と境界保持カナリアセット（Boundary Canary Gate）による自動ロールバックと 0.77 MiB の可搬カートリッジ化を実現した。
3. **正規表現ゼロの意味境界分離・目的関数簡素化と表層一般化実証**: 否定・過去形・Hard OOS を含む N=200 ベンチマークにおいて、冗長なマージン損失を除去した簡素化目的関数（`InfoNCE + L2-SP + SelfKD`）により Overall 88.2 ± 0.8%、`FP_Exec` 4.8 ± 0.3% を達成し、低 Jaccard（`< 0.35`）層別評価でも真のモダリティ一般化を実証した。
4. **超小型ハイブリッド領域のスケーリング則と PEFT 逆転現象の解明**: Colab T4 GPU による統制汎用蒸留スケーリング（51K〜962K）と凍結 `PicoIntent-JA-90` への Adapter Rank 拡張（`r=8..128`）を通じ、Hybrid 構成は 91K〜139K で非線形に飽和すること、および 90K 級では凍結 Adapter よりアンカー付き全重み微調整（Full FT）が優位となる現象を実証した。

---

## 2. 関連研究

本研究は 5 つの先行研究系譜と交差する。

- **LLM クエリルーティング**: [RouteLLM (Ong et al., 2024)](https://arxiv.org/abs/2406.18665)、[Hybrid LLM (Ding et al., ICLR 2024)](https://openreview.net/forum?id=02f3mUtqnM)、および FrugalGPT は、嗜好データやクエリ難易度予測に基づき弱 LLM と強 LLM を動的に選択し API コストを削減する。しかしこれらはクラウド LLM 間の静的振り分けを目的としており、物理状態前提条件や、System 2 の解決結果を夜間学習でエッジ System 1 へ定着させる認知コンパイル機構を持たない。
- **セマンティックルーター**: [Aurelio Labs Semantic Router](https://github.com/aurelio-labs/semantic-router) や [Semantic Router for vLLM (2025)](https://arxiv.org/html/2510.08731v1) は、既製埋め込みモデル（数千万パラメータ）を凍結したまま登録例文との類似度で高速分岐を行う。しかし凍結埋め込み＋インデックス追記のみでは、日本語の否定・過去形や語彙重複 OOS に対して高い誤実行率を生じる点が本研究の実験で明らかとなった。
- **ロボティクスにおける Fast-Slow（System 1 / System 2）設計**: [RFST (Zhu et al., ICRA 2024)](https://arxiv.org/abs/2401.04181) や [TypeGo (2026)](https://arxiv.org/html/2607.05482v1) は、二重過程理論に基づき VLM による高次推論と高速な行動制御ループを協調させる。本研究は行動制御層ではなく、言語意図ルーティング層そのものに夜間自律継続学習と汚染ロールバックを導入する点で相補的である。
- **範囲外（OOS）意図検出と継続学習**: [Few-Shot Contrastive Intent Detection (Zhang et al., EMNLP 2021)](https://aclanthology.org/2021.emnlp-main.144.pdf) や [Multi-cluster Boundary Learning via MiniLM (2026)](https://arxiv.org/html/2607.07974v1) は英語閉世界での OOS 検出を扱う。一方、継続学習研究（例: [Catastrophic Forgetting Mitigation on CLINC150 (2026)](https://arxiv.org/html/2603.18641v1)）では OOS サンプルを除外して評価する例が多い。本研究は新スキル追加・話者適応の継続学習と日本語モダリティ OOS 検出を同時に評価する。
- **忘却防止正則化と超小型埋め込み**: 重み空間のアンカー正則化である [L2-SP (Li et al., 2018)](https://arxiv.org/pdf/1802.01483) と機能空間の蒸留である [Learning without Forgetting / LwF (Li & Hoiem, 2017)](https://arxiv.org/abs/1606.09282) を対照埋め込み空間へ統合した。超小型静的埋め込みの [Model2Vec](https://github.com/MinishLab/model2vec) 等は高速だが Bag-of-Words 的性質により文脈依存の否定・過去形表現に制約がある。2 層 Transformer 構造の `PicoIntent-JA-90`（約 366 KB）は小容量でありながら文脈境界を再構成できる。

---

## 3. 提案手法

### 3.1 3 階層システム責務モデル

- **Layer -1（安全工学層）**: 緊急停止語（「止まれ」「危ない」「非常停止」等）を専用 KWS および決定論的インターロックにより `< 0.1 ms` で最優先処理する。ML 層の誤判定が安全停止を阻害しない構造とする。
- **Layer 0 / System 1（本研究対象）**: `PicoIntent-JA-90` + `BM25s` による非対称 2 レーン意図ルーティング、事前サニティ・構造ガード、および事後状態前提チェック（PyTorch CPU 約 2 ms / ONNX Runtime FP32 約 0.45 ms）。
- **Layer 1 / System 2（汎用推論・夜間教師層）**: System 1 がエスカレーションした曖昧発話・未学習発話の解決、および夜間バッチでの教師データ合成。

### 3.2 非対称 2 レーン・スコアリングと 2 段階安全ゲート

入力発話 $x$ およびロボット状態 $s$ に対し、以下の順で判定する。

1. **事前入力サニティ・構造ガード**:
   - 空文字・空白のみ・言語文字（かな・漢字・英数字）を含まない記号／絵文字のみ入力（`invalid_or_empty_input`）、または長文入力（`len(x) > 120`, `input_too_long`）を即時 `escalate_system2` とする。
   - 指示代名詞パターン（「これ」「それ」「あれ」等）および複合指示パターン（「〜てから」「〜したあと」「〜してから」）に該当する場合も即時 `escalate_system2` を返す。
2. **Lane-A（意味レーン）**: `PicoIntentEmbedder`（または `OnnxPicoIntentEmbedder`）により、`strip_spaces=True` を適用した上でパディングなし `batch=1` で L2 正規化埋め込み $q = f_\theta(x) \in \mathbb{R}^d$ を抽出する。各スキル $k \in \{1, \dots, K\}$ は Mean プロトタイプ $c_k$ との内積 $s_A(k) = c_k^\top q$、OOS 負例バンク $\mathcal{N}$ は最大類似度（MaxP）$s_A(\text{neg}) = \max_j f_\theta(n_j)^\top q$ を算出する。
3. **Lane-B（語彙レーン）**: NFKC 正規化・空白除去・カタカナ→ひらがな統一を施した文字 2–3gram に対し、`BM25s`（Lucene 方式, $k_1=1.5, b=0.75$）でクラス内 MaxP スコア $s_B(k), s_B(\text{neg})$ を算出する。
4. **負例抑制・事後状態前提チェック・2 段階ゲート**:
   - 負例を含む $K+1$ 次元で min-max 正規化加重和 $F_{\text{ext}} = (1 - w_b)\,\text{mm}(s_{A,\text{ext}}) + w_b\,\text{mm}(s_{B,\text{ext}})$ を計算し、$F_{\text{ext}}(\text{neg}) \ge \max_k F_{\text{ext}}(k) - \text{neg\_margin}$ なら OOS として棄却する。
   - $K$ スキル再正規化後の Top-1 ($t_1$) について物理状態前提条件（`holding`, `paused`, `has_appliance`）を照合し、不整合なら `escalate_system2`。
   - 絶対類似度下限 $s_A(t_1) \ge \tau_{\text{abs}}$ およびマージン $F(t_1) - F(t_2) \ge \tau_{\text{margin}}$ をともに満たす場合のみ即時実行する。

### 3.3 分離 2 トランザクション Nightly Dreaming と忘却制御目的関数

夜間コンパイラ（`NightlyDreamingCompiler`）は以下を 2 つの独立トランザクションで実行する。

- **Tx-1（インデックス・新スキル・負例バンク更新、重み凍結）**: 新規負例をコサイン類似度 $\ge 0.92$ で重複排除・上限キャップ圧縮し、Orig 60 上で $J(\tau) = \text{Overall}(\tau) - 0.8 \cdot \text{FP\_rate}(\tau)$ を最大化する $\tau_{\text{abs}}$ を自動校正。Orig 60 および境界カナリアゲート（`canary_dataset`）の双方で FP 非悪化を満たす場合のみ昇格する。
- **Tx-2（対照境界微調整）**: Tx-1 昇格後に、簡素化目的関数で重み $\theta$ を更新し、同様に二重カナリア回帰ゲート判定を行う。

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{l2sp}} \sum \|\theta - \theta_0\|_2^2 + \lambda_{\text{kd}} \cdot \text{mean}_{x \in B_{\text{pos}}} \left(1 - f_\theta(x)^\top f_{\theta_0}(x)\right)$$

（v2 推奨設定: $\lambda_{\text{l2sp}} = 0.01$, $\lambda_{\text{kd}} = 0.50$, 補助マージン損失 $\lambda_m = 0.0$）

---

## 4. 実験設定

全実験で、学習・合成テキスト集合と評価データセット間の文字列完全一致重複が 0 件であることを `assert_zero_leakage` で自動検証した。

- **MASSIVE 18（ja-JP test, N=2,974）**: 汎用日本語 18 シナリオのゼロショット意図分類。
- **Orig 60（`data/eval_physical_ai_sample.jsonl`）**: 初期 10 スキル（34 問）＋エスカレーション（26 問）。回帰ゲート用。
- **Day 7 Final Unseen 36**: 動的追加 2 スキル（`clean_area`, `patrol_room`）含む全 12 スキル（24 問）＋ハード OOS・状態不一致・指示代名詞・複合指示（12 問）。
- **研究用 4 軸境界ベンチマーク N=200（`data/eval_physical_ai_v2_200.jsonl`）**: 意味境界 60 問（否定・禁止 20、過去形・確認 20、語彙重複 Hard OOS 20）、未見 InScope 60 問、状態不一致・指示代名詞・複合指示 40 問、独り言・TV 音声・純 OOS 40 問。

---

## 5. 実験結果と分析

### 5.1 凍結（非FT）外部ベースライン比較（同一 CPU・Orig 60 & N=200）

| モデル手法 | パラメータ数 | Orig 60 | N=200 Overall | N=200 InScope | N=200 FP_Exec | CPU p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + L2 LogReg (`C=8.0, p>=0.50`) | 32,045 | 68.3% (FP 0/26) | 79.0% | 30.0% | 0.0% (0/140) | 0.03 ms |
| `ruri-v3-30m` Frozen / 非FT (`wb=0.00`) | 36,705,536 | 88.3% (FP 1/26) | 70.0% | 66.7% | 28.6% (40/140) | 5.59 ms |
| `ruri-v3-30m` Frozen / 非FT (`wb=0.50`) | 36,705,536 | 98.3% (FP 1/26) | 85.0% | 85.0% | 15.0% (21/140) | 5.45 ms |
| 提案手法 初期版 (`λ_m=0.50`, 3シード) | 90,912 | 94.4 ± 0.8% | 87.0 ± 0.7% | 68.9% | 5.2 ± 0.7% | 2.54 ms |
| **提案手法 改訂版 (`λ_m=0.0`, 3シード)** | **90,912** | **93.3 ± 1.4%** | **88.2 ± 0.8%** | **71.7%** | **4.8 ± 0.3%** | **2.54 ms** |

> **注（レイテンシ計測環境・再現範囲）**: 表 5.1 および §5.2・§5.4・§5.6 の CPU p50 値は v2.1 監査時の CPU 環境での実測値（CPU 機種名未記録、出典: `experiments/reproduce_critical_audit.py`, `experiments/reproduce_release_audit.py` 等）であり、§5.7 の v0.3.2 Colab 追試環境（`16.01 ms` / `8.69 ms` / `0.544 ms`）とは別環境である。なお、同梱の `experiments/reproduce_scaling_law.py` は §5.4 のうち凍結 Adapter（`r=8..128`）およびランダム初期化スクラッチ（48K–1.41M）のスケーリングを再現するものであり、表 5.4 の Colab T4 統制蒸留（51K–962K）および MASSIVE 18 評価の学習・計測スクリプトおよび結果ログは本凍結リポジトリには未同梱である。

### 5.2 7 日間自律運用シミュレーション（Step C）

| 時点 | アクティブ世代 | スキル / 負例 | Orig 60（回帰ゲート） | Day 7 Unseen 36（Overall / InScope / FP） | ゲート判定 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Day 0（初期） | Gen v0 | 10 / 12 | 95.0%（FP 2/26） | 44.4% / 37.5% / 5/12（41.7%） | ベースライン（p50 2.12 ms） |
| Day 1〜3 | Gen v1→v3 | 11 / 23 | 96.7%（FP 1/26） | 80.6% / 75.0% / 1/12（8.3%） | 話者適応・`clean_area` 追加が昇格 |
| Day 4（汚染注入） | Gen v3 維持 | 11 / 23 | 候補: 90.0%（FP 6/26） | 80.6% / 75.0% / 1/12（8.3%） | **Tx-1 自動ロールバック（汚染遮断）** |
| Day 5〜6（最終） | Gen v6 | 12 / 26 | 96.7%（FP 1/26） | **91.7% / 87.5% / 0/12（0.0%）** | `patrol_room` 追加完了（カートリッジ 0.77 MiB） |

### 5.3 Leave-One-Out アブレーション & 5 シード安定性監査

| 構成（3 シード `42..44` 平均 ± SD） | Orig 60 | N=200 Overall | N=200 InScope | N=200 FP_Exec | 否定 / 過去形 / Hard OOS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full (`L2-SP + SelfKD + L_margin`) | 94.4 ± 0.8% | 87.0 ± 0.7% | 68.9% | 5.2 ± 0.7% | 90% / 100% / 93% |
| w/o `BM25s` (`wb=0.00`) | 78.9 ± 2.1% | 80.0 ± 1.1% | 48.9% | 6.7 ± 0.9% | 100% / 100% / 93% |
| w/o `PicoIntent-JA-90` (`wb=1.00`) | 96.7 ± 0.0% | 85.0 ± 0.0% | 80.0% | 12.9 ± 0.0% | 70% / 90% / 80% |
| w/o OOS 負例バンク | 91.7 ± 1.4% | 81.7 ± 0.6% | 66.7% | 11.9 ± 0.7% | 68% / 98% / 85% |
| w/o 構造・状態ガード | 65.6 ± 0.8% | 71.0 ± 0.4% | 73.9% | 30.2 ± 1.2% | 90% / 100% / 93% |
| **w/o `L_margin` (`λ_m=0.0`, v2 採用)** | **93.3 ± 1.4%** | **88.2 ± 0.8%** | **71.7%** | **4.8 ± 0.3%** | **92% / 100% / 90%** |

5 シード統計安定性監査（`seeds=42..46`）でも、`Full FT + L2-SP(0.01) + SelfKD(0.5)` は既存保持 **94.7 ± 0.7%**・FP_Exec 分散 **±0.6%** と最小分散を示した。

### 5.4 パラメータ・スケーリング則（51K–962K）と PEFT 逆転現象

| モデル構成（Colab T4 統制蒸留, 3 シード） | パラメータ数 | MASSIVE18 | FT Orig 60 | FT N=200 Hybrid | Hybrid FP_Exec | CPU p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 51K（1L, h24） | 51,248 | 74.1% | 91.1 ± 3.4% | 87.7 ± 0.6% | 5.0 ± 1.5% | 3.54 ms |
| **91K（2L, h32）** | **90,912** | **73.6%** | **93.3 ± 2.4%** | **90.5 ± 0.8%** | **3.3 ± 1.2%** | **5.30 ms** |
| **139K（2L, h48）** | **138,928** | **75.5%** | **90.0 ± 1.4%** | **90.7 ± 1.4%** | **3.6 ± 1.5%** | **5.88 ms** |
| 250K（3L, h64） | 249,856 | 75.2% | 91.7 ± 1.4% | 88.2 ± 0.5% | 4.8 ± 1.2% | 7.76 ms |
| 470K（3L, h96） | 469,504 | 74.9% | 89.4 ± 1.6% | 89.0 ± 0.7% | 2.9 ± 0.6% | 6.77 ms |
| 962K（4L, h128） | 962,432 | 74.9% | 93.9 ± 2.1% | 88.3 ± 0.8% | 4.0 ± 0.7% | 9.75 ms |

凍結 `PicoIntent-JA-90` 上の `ResidualBottleneckAdapter`（`r=8..128`, 17K→263K, 15倍拡張）は 81.3–83.3%（FP 7.9–9.0%）で完全に横ばいであり、90K 級ではプーリング前トークン表現を再配置できるアンカー付き Full FT が精度・容量双方で優位となる。

### 5.5 感度分析・逐次忘却・微細汚染・ASR 耐性

- **感度分析**: $w_b \in [0.50, 0.75]$ および $\tau_{\text{abs}} \in [0.10, 0.30]$ に平坦な最適プラトーを確認。
- **逐次 3 ラウンド忘却試験**（`R1:+Neg → R2:+Past → R3:+hOOS`）: ナイーブ逐次 FT は R2 で否定棄却率が `85% → 55%`（`-30pt`）へ崩壊した一方、提案構成は R3 完了時で N=200 87.5%・FP 3.6%（否定 90% / 過去形 100% / Hard OOS 95%）を維持。
- **微細汚染監査**: 境界負例の 10% / 20% 誤ラベル混入は Orig 60 のみではすり抜けるため、境界カナリアゲート（`canary_dataset`）による二重遮断を標準化。
- **ASR 摂動耐性**: `strip_spaces=True` により、フィラー前置（FP 5.0%）・ひらがな崩れ（FP 3.6%）・句読点欠落＋4文字毎スペース分断（FP 6.4%）の全摂動下で誤実行を抑制。

### 5.6 公開前クリティカル監査（v2.1 追加実証: `experiments/reproduce_release_audit.py`）

公開前に 3 つの追加反証仮説を検証し、実装へ反映した。

1. **微調整後 Day 7 カートリッジの FP32 ONNX 展開（End-to-End パリティ＆高速化）**:
   - Step C で生成した Day 7 カートリッジ（`weights.safetensors`）を FP32 ONNX へエクスポートし、`OnnxPicoIntentEmbedder` + `PhysicalAIRouter` で Day 7 未見 36 問を推論した結果、PyTorch 版との判定一致率は **36/36（100.0%、Overall 91.7%、FP 0/12）** を維持しつつ、エンドツーエンド CPU 中央値レイテンシは **2.073 ms → 0.450 ms（4.61 倍高速化）** を実証した。
2. **ニア・デュプリケート漏洩監査（文字 2–3gram 最大 Jaccard 層別一般化）**:
   - 完全一致ゼロリークを超えた表層類似性監査として、N=200 全サンプルと訓練コーパス間の文字 2–3gram 最大 Jaccard 類似度を算出した（中央値 `0.235`, p90 `0.500`）。表層重複の少ない **低類似度スライス（Jaccard `< 0.35`, n=144, 全体の 72%）** においても **Overall 86.1% / FP 6/100（6.0%）/ 否定 92%（11/12）/ 過去形 100%（5/5）/ Hard OOS 94%（17/18）** を達成し（高類似度スライス `>= 0.35`, n=56 は Overall 94.6% / FP 2.5%）、表層暗記ではなく真のモダリティ境界一般化であることを実証した。
3. **異常・敵対的入力サニティ監査と対策**:
   - 空文字・空白・絵文字のみ（`'🤖🔥⚡'`）・SQL インジェクション文字列・600〜700 文字超長文スパム等 10 種の異常入力を投入したところ、対策前は絵文字のみ（SentencePiece `byte_fallback` 経由）と 700 文字スパムの **2/10 で誤実行** が発生した。これを受け、`PhysicalAIRouter` に決定論的入力サニティガード（非言語文字のみ入力および `max_input_chars=120` 超過の即時エスカレーション）を導入し、PyTorch / ONNX 双方で **誤実行 0/10（0.0%）** を確認した。

### 5.7 10シード統計検証および Colab T4 GPU 凍結（非FT）外部ベースライン比較（v0.3.2 追試結果）

`seed=42..51` の 10 シード統計検証（t 分布 df=9 による 95% 信頼区間）および Google Colab（Tesla T4 GPU / Python 3.13.18 / PyTorch 2.14.1+cu130）上での `cl-nagoya/ruri-v3-30m`（凍結・非FT、36,705,536 パラメータ、約 404 倍規模）実測比較の結果は `experiments/colab_large_n_results.json` に記録している。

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

- **Colab T4 GPU 外部ベースライン比較（`cl-nagoya/ruri-v3-30m`, 36.7M パラメータ）**: `wb=0.50` 条件でも N=200 は **Overall 85.0% / FP 21/140（15.0%） / Neg 65%** に留まり、batch=1 推論レイテンシは Colab CPU（機種名未記録、`experiments/colab_large_n_results.json`）で **p50 16.01ms**、Tesla T4 GPU でも **p50 8.69ms（p95 10.50ms）** であった。90.9K パラメータの `pico-intent-router`（Colab CPU 上の ONNX FP32 ルーティング **p50 0.544ms**、CPU 機種名未記録；※`0.544 ms` は Colab 標準出力記録で `colab_large_n_results.json` には未保存、2026-12-12 CPU 再計測は `0.705 ms`, `experiments/cpu_rerun_20261212.json`）は、約 404 倍規模の凍結（非FT）汎用エンコーダーに対して GPU 推論比でも **約 16 倍高速**（2026-12-12 再計測では条件依存で 8.9x–17.8x；詳細: docs/MEASUREMENT_RERUN_20261212_JA.md §7.3）（`ruri` は T4 GPU 上 PyTorch eager、本手法は CPU 上 ONNX Runtime の異種環境比較）かつ N=200 誤発火率を **15.0% → 4.21%** へ大幅に低減している。

---

## 6. 考察と限界

- **91K〜139K 飽和の要因**: 文字 2–3gram `BM25s` が語彙一致を分担するため、意味レーンは言い換え補完とモダリティ境界分離に特化でき、2 層 91K で容量が飽和する。また数百件規模の夜間継続学習では過大なモデル容量は過学習と遅延増大を招く。
- **PEFT 逆転現象**: 90K 級では Max-Pooling 前のトークン表現（否定助動詞・過去形助動詞）の再配置が不可欠であり、さらに全重み（90K）が `rank=64` Adapter（132K）より小さいため、L2-SP + SelfKD 付き Full FT が合理的である。
- **ベース蒸留と推論時のパディング非対称性および FP32 採用根拠**: Stage 3 の汎用埋め込み蒸留（`training/distill_general.py`）は GPU スループットを優先しパディング付きミニバッチ学習を行う一方、推論および Nightly Dreaming（Tx-2）は Conv1d のパディング長ドリフトを排除するため Unpadded `batch=1` で統一し、夜間適応で推論条件へ整合させる設計とした。また ONNX 展開は FP32 のまま 693 KB・0.450 ms（PyTorch コサイン一致率 `1.000000`）に到達するため、90K 級で精度劣化リスクの高い INT8 量子化は不要と判断した。
- **限界**: 第一に、N=200 境界ベンチマークは単一作成者による合成データを含み、Jaccard `< 0.35` 層別監査で非表層一般化を検証したものの、今後は第三者公開日本語データセット（MASSIVE-JA 等）や複数話者発話での追加外部評価が望ましい。第二に、指示代名詞・多ターン文脈・視覚グラウンディングは System 2 へ委譲する前提であり、実機エッジ（Raspberry Pi / Jetson）および実環境マイク・残響下での長期 ASR 実測評価は今後の課題である。

---

## 7. 参考文献

1. I. Ong et al. *RouteLLM: Learning to Route LLMs with Preference Data*. arXiv:2406.18665, 2024.
2. D. Ding et al. *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*. ICLR 2024.
3. Aurelio Labs. *Semantic Router*. GitHub Repository.
4. *When to Reason: Semantic Router for vLLM*. arXiv:2510.08731, 2025.
5. M. Zhu et al. *Language-Conditioned Robotic Manipulation with Fast and Slow Thinking (RFST)*. ICRA 2024.
6. *TypeGo: An OS Runtime for Embodied Agents*. arXiv:2607.05482, 2026.
7. J. Zhang et al. *Few-Shot Intent Detection via Contrastive Pre-Training and Fine-Tuning*. EMNLP 2021.
8. Y. Xu and M. Kang. *A Multi-cluster Boundary Learning Method for Out-of-Scope Intent Detection via MiniLM Embedding*. arXiv:2607.07974, 2026.
9. *A Comparative Empirical Study of Catastrophic Forgetting Mitigation in Sequential Task Adaptation*. arXiv:2603.18641, 2026.
10. X. Li et al. *Explicit Inductive Bias for Transfer Learning with Convolutional Networks (L2-SP)*. ICML 2018.
11. Z. Li and D. Hoiem. *Learning without Forgetting (LwF)*. IEEE TPAMI / ECCV 2016.
12. MinishLab. *Model2Vec: Fast State-of-the-Art Static Embeddings*. GitHub Repository.
13. *Static Word Embeddings for Sentence Semantic Representation*. arXiv:2506.04624, 2025.
