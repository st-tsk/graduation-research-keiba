# 競馬予測研究 — 競走データ × パドック映像

過去の競走データによる基礎能力の評価に、パドック映像から推定した当日の様子・見た目を加え、着順確率が改善するかを検証する研究。

**競走モデルA・専門家意味ベクトル生成を実行済み。GPU上で235頭の画像・動画準備が完了（ユーザー実行の監査集計：対象235、完了235、未完了なし。監査JSON本体は未受領）。VLM以降の実験は進行中。最終統合結果は未確認です。** 未確定の分析条件は [決定事項](docs/decisions.md) を確認してください。

## 全体像

```mermaid
flowchart TD
    A[過去の競走データ] --> B[確定29特徴量]
    B --> C[LightGBM]
    C --> D[1着・2着・3着予測確率]
    E[パドック元映像] --> F[VLM 1: 様子]
    E --> G[骨格・輪郭・局所相対輝度]
    G --> H[VLM 2: 見た目]
    F --> I[自然言語を一文に統合]
    H --> I
    I --> J[日本語Sentence-BERT]
    K[専門家コメント] --> L[同じSentence-BERT]
    L -. 学習時のみ .-> M[意味ベクトル調整]
    J --> M
    M --> N[PLS]
    N --> O[回帰: 正規化着順 0〜1]
    O --> P[レース内の相対評価]
    P --> Q[着順別の加重平均]
    D --> Q
    Q --> R[1・2・3着の統合確率]
    R --> S[未学習レースで比較・評価]
```

- **[工程別の詳しい図解・実測結果](docs/pipeline_visual.md)**
- [研究設計・評価方法](docs/research_design.md)
- [29種類の競走特徴量](config/features.csv)
- [VLM① 様子プロンプト](prompts/behavior.txt) / [VLM② 見た目プロンプト](prompts/appearance.txt)
- [現行GPU版（235頭・VLM〜最終統合）](docs/run_gpu_vision_03.md)
- [映像前処理のソースコード](vision_source/README.md)
- [CPU版](docs/run_cpu.md) / [旧GPU手順](docs/run_gpu.md)
- [入力データ・実行手順](docs/run.md)
- [決定事項・未確定事項](docs/decisions.md)
- [結果の保存場所と現時点の状況](results/README.md)

## 今回実装した範囲

| 工程 | 状態 |
|---|---|
| 29特徴量の定義 | 実データ235頭で29列生成（旧30列から潜在能力を削除）。水分割合のみ全欠損 |
| SuperAnimal-Quadruped G+ / 固定点追跡・共通姿勢・局所相対輝度 | 原コードZIPを回収。固定35点・近似姿勢→可視フレームの接続CLIを追加。実行時監査集計で235/235完了（ユーザー提示、個別の解剖学的品質は未検証） |
| VLM 2段階ではなく独立2視点・JSON記録 | プロンプト・Gemini実行候補・結果JSON検証・自然文統合実装（API未実行） |
| Sentence-BERT | 専門家94件を768次元でエンコード済み。VLM側未生成 |
| ベクトル調整 | 残差Ridge候補（明示指定時のみ） |
| PLS＋回帰 | 分数ロジット候補（明示指定時のみ） |
| LightGBM・着順別加重平均 | LightGBM Aの実測を実行済み。融合係数は未生成 |
| 結果の閲覧 | HTMLレポート生成コード |
| 実験結果 | 235映像・94コメント照合、A実測。B/C未生成 |

学習前に未確定事項と入力データを確認すること。コメントのない馬も含む全出走馬での確率評価は承認済み。コードは選択を明示するまで実学習・API送信を行わない設計とする。

## 初期動作確認

Python 3.12 を推奨（既存GPU環境と同じ系統）。

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
python -m unittest discover -s tests -v
python -m src.keiba_research.report --out local_results/index.html
```

実データの学習には [追加の実行手順](docs/run.md) を参照。テスト用の仮想データは研究結果に含めない。

## データ・公開範囲

このリポジトリは公開。元動画、第三者コメント本文、個人のDriveリンク、認証ファイル、APIキー、未公開の個別データを登録しない。データはローカルの `private_data/`、出力は `local_results/` に保存し、公開可能な集計のみ別途選定する。第三者データは利用条件と権限を確認する。APIキーは設定していない。Gemini実行コードは明示的な送信フラグがない限り通信しない。無料枠や利用権限は実行者が確認する。

## GPU映像前処理の再開記録

初回231/235完了。残り4頭は元動画の再取得に伴うDrive OAuth更新失敗で中断。読み取り専用トークンを再発行し、同じ出力先で再開。ユーザー提示の監査集計で対象235、完了235、未完了なし。既存231頭を再処理せず再利用する設計。個別の画像・骨格の品質監査は未実施。次工程はVLM独立2視点の2頭テスト。
