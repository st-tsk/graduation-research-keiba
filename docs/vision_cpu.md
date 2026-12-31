# CPU実行：235頭の3資料をVLMとは独立して保存する

旧G+データを先に取得する。旧データの上書きなし。手順は docs/run_cpu.md の1〜3。既存結果があるなら RESULTS をそのパスにする。全235頭の元データは現時点の作業環境にないため、全頭処理は未実行。

## 追加した処理
- 固定35点・左足優先 v3 の動画、座標、観測/補完フラグ、品質を各馬フォルダに保存。
- 既存輪郭・局所相対輝度が存在する場合はそのままコピー。
- 共通姿勢がない場合、まず元の姿勢評価に最も近い実測フレームを選択。
- それも無理なら馬の可視範囲、観測点、画面内の大きさを重視して実フレームを選択。全て不明なら中央フレームを候補にする。最大12候補で既存のMask R-CNN＋GrabCutを試す。
- 輝度は必ず同じ選択フレーム、同じマスクから算出する。選択フレームで背軸長が得られない場合は他の実測フレームの背軸長中央値を使用し、その旨を記録。輪郭が得られない場合は実フレームを保存し、輪郭・輝度を捏造しない。
- 観測が不足する場合やモデルが実行できない場合はエラー・未完了を保存。マーカーの補完は解剖学的な正解の保証ではない。

## 先に画像・動画だけ作成する（Gemini呼出0）

```python
# docs/run_cpu.md の PROJECT/PYTHON/RESULTS/TOKEN を設定済みとする
VISION = PROJECT / "local_results/vision_02"
VISION_CMD = [PYTHON, "-m", "src.keiba_research.vision_prepare",
              "--old-results", str(RESULTS), "--out", str(VISION),
              "--token", str(TOKEN)]
# まず2頭
subprocess.run(VISION_CMD + ["--limit", "2"], cwd=PROJECT, check=True)
# 確認後全頭
# subprocess.run(VISION_CMD, cwd=PROJECT, check=True)
```

旧3資料が揃う馬は原動画を再取得しない。共通姿勢のない馬のみ元動画を読み込む（読み取り専用Driveトークンまたは --video-dir で提供）。以前 compact によって phase_cache.npz が削除されていても、Gplus_coordinates.npz 内の元推定座標から再構成する。出力は local_results/vision_02/<race_id>/<horse_id>/。vision_audit.json に全頭の成否を保存する。未完了の再実行は元ファイルを確認し、別出力先を使用。

## VLM
全235頭の完了確認後、docs/run_cpu.md の CMD に ["--prepared-vision", str(VISION)] を追加して実行する。VLMは保存済みの新3資料を読み込む。API認証・枠確認は従来どおり。

## CPUによる確認結果
保存されていた旧ケイアイセナの比較用座標を用いて、固定35点を333/333フレームで生成した。約24%が補完点。比較動画から切り出された再圧縮素材に由来し、235頭の元動画とSHA一致確認をしていないため、このサンプルはモデル学習に混ぜない。個別座標の正確性は未検証。共通姿勢なしの4頭への実画像処理はモデル・既存データを取得後に実施。計算テスト12件を通過。
