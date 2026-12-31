# GPUサーバーの最終一括実験
旧結果を変更しない。235頭の固定35点・輪郭・輝度を独立保存し、VLM・埋め込み・PLS・回帰・融合へ進む。輪郭の既存データは再利用、共通姿勢なしは近似姿勢→可視フレームへフォールバック。固定点補完および動画エンコードはCPU、モデル推論はGPU。

1. ZIPを /home/jovyan/work にアップロードする。別フォルダに展開。
2. 以前の環境のPythonを使用。必要に応じてrequirements-train.txt と requirements-vlm.txt をインストール。
3. 旧235頭の source.json と Gplus_coordinates.npz の存在を確認。不足があれば旧結果を上書きせず、別ディレクトリでGPU抽出を補う。
4. vision_prepare --device cuda --old-results OLD --out NEW --token TOKEN で全頭の新資料を保存。2頭の試行は --limit 2。完了数が235であることを vision_audit.json で確認する。
5. server_run --device cuda --old-results OLD --prepared-vision NEW --token TOKEN --limit 2 でAPI送信なしの準備。無料枠と利用権限の確認後、--send --confirm-free-and-rights を追加し2頭を試行。確認後 --limit 2 を外す。
6. 全頭のVLMが終わると Sentence-BERT、意味調整、PLS、分数ロジット、LightGBM、統合、評価HTMLまで連続実行。結果は local_results/integrated_01/ に保存。
API実行時は予約台帳付き。同じ実験の完了済み馬は再送しない。未知のAPIエラーは自動再試行しない。既存APIキーをチャットやGitに貼らない。ローカル上限は14MB（原動画最大12.52MBを再圧縮せず扱うため）。固定35点の補完は解剖学的精度保証ではない。GPU実映像の全体統合・API接続はまだ未検証。
