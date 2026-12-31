# 125頭VLM予備実験（124頭・8完全レース）

**最新の決定:** ユーザー指示により、下記の固定分割案は採用せず、開催日単位の5分割クロスバリデーション（4日学習・1日テスト）に変更する。実装は [cv_pilot.py](../src/keiba_research/cv_pilot.py)。各外側foldの学習4日だけでさらに4分割し、内側のout-of-fold予測から着順別融合係数を学習。外側テストは係数・意味調整・PLS・回帰・LightGBMの学習に使用しない。LightGBMには最初の対象日前までの履歴と各foldの学習行を使用する（後日の学習行を許す回顧的CVであり、前向き評価ではない）。日数の比は8:2だが頭数・レース数は異なる。構文確認済み、実データ実行未確認。下記は旧提案の記録。

ユーザー提示の実測: VLM 125頭、768次元、専門家対応51頭。全出走馬が揃った8レース124頭（対応50頭）を暫定的な学習・評価対象として提案。1頭だけの不完全レースはレース内評価から除外する。235頭本実験の出力・分割は変更しない。

| 分割 | 日付（2026年） | レース数 | 頭数 | 対応コメント数 |
|---|---|---:|---:|---:|
| 学習 | 1/4、1/11、1/12 | 4 | 64 | 27 |
| 検証 | 1/18 | 2 | 28 | 11 |
| テスト | 1/25 | 2 | 32 | 12 |

頭数比は約52:23:26。日付単位の時系列分割で、同日をまたがない。選択は日付・頭数による。テスト2レースの結果は探索的であり、一般化の証拠とはしない。VLMを追加実行しない。元の実験とは別の local_results/pilot_* に保存する。

## 実行手順

1. VLM完了馬の analysis.json から sentence_ja とIDを保存する。
2. embed.py で sonoisa/sentence-bert-base-ja-mean-tokens-v2（revision 95600a1d6309f195dd596c974805f6ed9badf162）を使用して768次元化する。既存の専門家ベクトルとIDで照合する。
3. 全出走馬が揃ったレースだけを残し、上記の日付分割を別ファイルに記録する。着順ラベルは既定の (N-r)/(N-1)。
4. train.py を `--alignment residual-ridge --ridge-penalty 1 --pls-components 2 --regression fractional-logit --logit-penalty 0.01 --fusion-loss brier --lgbm-config private_data/lightgbm_initial.json --approve-experimental` で実行。引数 --entries は予備実験用CSV、--embeddings は既存npz、--race-history は private_data/history_features.csv、--out は新規予備実験結果フォルダ。LightGBMの履歴データは学習分割の最終日までに制限する。
5. cosine_summary.json（専門家との意味類似度の前後）、fusion_coefficients.json（着順別重み）、evaluation.json（A/CのBrier等、Bの正規化着順評価）、predictions.csv（個別確率、相対評価）を確認。

Ridgeは残差二乗誤差を最小化し、コサイン類似度は評価に使用。Bはレース内で正規化した相対評価であり、単独の校正済み着順別確率ではない。学習済みの意味調整・PLS・回帰は学習分割の専門家対応馬のみで学習し、検証・テストは全対象馬で実施する。

**状況:** ベクトル化と対応数はユーザー提示結果。上記分割は予備実験の提案、後段の計算結果は未確認。
