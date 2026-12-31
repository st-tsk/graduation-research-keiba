# 映像前処理の再現用ソース
実験パケットに含まれる G+、固定35点・左脚優先、共通姿勢、Mask R-CNN＋GrabCut、局所相対輝度のコード。公開版では個人のDriveフォルダIDを環境変数 PADDOCK_DRIVE_FOLDER_ID に置き換え、比較映像の参照データを除外した。未承認の新しい分析方法は追加していない。

実行時の配置: このディレクトリの marker_v3_package と paddock_gpu_pipeline を private_data/legacy/ にコピーする。固定35点で必要な reference_pose.npz（旧座標から得た初期姿勢テンプレート）はユーザーの非公開実験パケットから供給する。デモ用の元座標・source.json も非公開。公開コードだけでは元データを再現できないことに注意。通常推論はデモ参照データを読み込まない。実行手順は [GPU実験](../docs/run_gpu_vision_03.md)。
