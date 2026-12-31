# 現行手順は [GPU実行手順](run_gpu.md) を参照

以下は初期設計の履歴（旧コード例）です。

# 実験手順

## 1. データの準備（外部・非公開）

過去のGoogle Driveの競走CSVとパドック映像を既存のGPU環境で用意する。初回対象は16レース235頭、専門家コメント照合済み94頭。元データの利用権限を確認し、GitHubへファイルやコメント本文を公開しない。Driveからの自動取得、スクレイピング、元データの特徴量生成、既存G+の移植はまだ実装されていない。Gemini呼び出し候補は下記。

`private_data/entries.csv` には完全レース1頭1行で以下を入力する。
- race_id (12桁文字列), horse_id (10桁文字列), race_date, field_size（実出走頭数）, finish_rank, split（train/validation/test）
- config/features.csv の column に列挙した29列。馬場状態は 良/稍重/重/不良、その他は数値。欠損は空欄であり0を代入しない。
- 同じレースを複数splitに分けない。時系列順。タイや中止等の処理は承認が必要なため現実装は停止する。
- 予測時点より前の履歴のみで算出済みであることを別途監査する。本コードはその履歴を再計算するものではない。

## 2. 映像・VLM出力

既存GPU環境で骨格動画、輪郭画像、局所相対輝度を生成する。VLM①は元映像のみ、VLM②は抽出した3資料のみ。prompts/ のテキストをそのまま保存し、モデル名・日付・API使用状況・入力ハッシュを別途記録する。Gemini は次の候補コマンドで実行準備できる。モデルIDは明示し、初回は送信フラグなしで確認する。実行環境の無料枠・権限は自身で確認し、APIキーはローカル環境変数に設定。
```bash
python -m pip install -r requirements-vlm.txt
python -m src.keiba_research.gemini --original private_data/original.mp4 --skeleton private_data/skeleton.mp4 --contour private_data/contour.png --luminance private_data/luminance.png --model YOUR_APPROVED_GEMINI_MODEL --out local_results/dry_run
```

送信する場合は権限・無料枠を確認し、別の新規出力ディレクトリを指定して `--send --confirm-free-and-rights` を付ける。1頭あたり2回の独立したAPIメソッド呼び出しを行い、エラー後は自動繰り返しをしない。SDK側の内部通信回数や無料枠は保証しない。API実行は未検証。
[動画入力の公式資料](https://ai.google.dev/gemini-api/docs/video-understanding) / [構造化出力の公式資料](https://ai.google.dev/gemini-api/docs/structured-output)。
既存の外部API応答JSONを用意した場合は、以下の検証・統合コマンドも使用可能。


```bash
python -m src.keiba_research.vlm --behavior private_data/behavior.json --appearance private_data/appearance.json --out local_results/example/vlm/horse
```

このコマンドはAPIに通信しない。結果の analysis.json と使用プロンプトを保存する。各動画について別ディレクトリを使う。
入力文章を作成する際は、sentence_ja に analysis.json の最終文を、expert_comment に同一レース・同一馬の専門家コメントを（ある場合だけ）入れたCSVを用意する。race_id,horse_id も必須。コメントは個人利用の非公開領域に置く。文章の収集・結合は手動または既存の承認済み処理で行う。

## 3. エンコード

```bash
python -m pip install -r requirements-train.txt
python -m src.keiba_research.embed --texts private_data/texts.csv --model YOUR_APPROVED_JAPANESE_SBERT --device cpu --out local_results/embeddings_run
```

モデルIDは未確定。初回はモデル取得が発生し得る。同じエンコーダで両文を変換する。コメントなしの馬は expert 配列をNaNにする。生成したembeddings.npz と manifest はローカル保持。

## 4. モデルと統合（未決定項目を承認後のみ）

実行例にある設定は採用済みの値ではない。決定事項を読み、すべての引数を承認してから実行。LightGBM設定ファイルは binary classifier のキーワード引数を記したJSON。random_stateを必ず指定。
例示の成分数・ペナルティは決定値ではない。

```bash
python -m src.keiba_research.train \
  --entries private_data/entries.csv \
  --embeddings local_results/embeddings_run/embeddings.npz \
  --out local_results/experiment_001 \
  --alignment residual-ridge --ridge-penalty 1 \
  --pls-components 2 --regression fractional-logit --logit-penalty 0.01 \
  --fusion-loss brier --lgbm-config private_data/lightgbm_approved.json \
  --approve-experimental
```

このCLIはコメントのない馬も含む完全レース用。全馬のVLM埋め込みが不足していた場合停止する。コメント学習は train のペアのみ。検証で係数、テストで最終評価。モデル・特徴量・各予測・コサイン類似・PLSを保存。Bのスコアと確率を区別して評価する。モデル設定をテストで選び直さない。

## 5. 結果ダッシュボード（オフラインHTML）

```bash
python -m src.keiba_research.report --results local_results/experiment_001 --out local_results/experiment_001/index.html
```

ブラウザで index.html を開く。未生成の工程は「未生成」と表示。vision/に各馬の抽出画像・動画、vlm/にanalysis.jsonを配置すると確認できる。出力は個人用であり公開しない。既存実験を上書きしない。
