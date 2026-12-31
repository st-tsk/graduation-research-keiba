# 既存GPUサーバーで続ける手順

公開リポジトリと非公開実験用パケットを組み合わせる。パケットには旧235頭対応表、29特徴量、専門家の意味ベクトル94件（本文は含めない）、以前のGPU・Fixed35コードを同梱。旧プロジェクトや結果は上書きしない。APIキーとDrive認証は同梱しない。

## 1. ZIPを展開・依存関係を追加

Jupyterサーバーの /home/jovyan/work に keiba_integrated_trial_01.zip をアップロードする。

```python
from pathlib import Path
import zipfile, subprocess, os
WORK = Path.home() / "work"
PREV = WORK / "keiba_kenkyu_gpu"
PROJECT = WORK / "keiba_integrated_trial_01"
ZIP = WORK / "keiba_integrated_trial_01.zip"
PYTHON = str(PREV / "env/bin/python")
assert ZIP.is_file() and Path(PYTHON).is_file()
assert not PROJECT.exists(), "展開済みならこのセルを再実行しない"
with zipfile.ZipFile(ZIP) as z:
    z.extractall(PROJECT)
subprocess.run([PYTHON, "--version"], check=True)
subprocess.run([PYTHON, "-m", "pip", "install", "-r", str(PROJECT / "requirements-train.txt"), "-r", str(PROJECT / "requirements-vlm.txt")], check=True)
CMD = [PYTHON, "-m", "src.keiba_research.server_run", "--old-project", str(PREV)]
subprocess.run(CMD + ["--inspect-only"], cwd=PROJECT, check=True)
```

Gplusが235未満なら旧結果の実際の場所を確認し、不足を以前のGPU抽出で補う。

## 2. 認証・2頭で試す

```python
from getpass import getpass
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    os.environ["GEMINI_API_KEY"] = getpass("Gemini API key (表示しません): ")
TOKEN = WORK / "token.json"  # 以前の有効な読み取り専用トークンの実際の場所に変更
assert TOKEN.is_file(), "Drive読み取り専用トークンを指定"
CMD += ["--token", str(TOKEN)]
subprocess.run(CMD + ["--limit", "2"], cwd=PROJECT, check=True)
```

上のセルは元動画のSHA検証と固定35点の準備まで。Gemini APIは呼ばない。API無料枠と動画を送信する権限を確認した上で次を実行する。

```python
SEND = ["--send", "--confirm-free-and-rights"]
subprocess.run(CMD + SEND + ["--limit", "2"], cwd=PROJECT, check=True)
```

2頭の出力は local_results/study_01/vlm/<race_id>/<horse_id>/analysis.json。観察根拠と2種類の最終一言を見る。

## 3. 全頭のVLM → 意味ベクトル → PLS・回帰 → LightGBM → 融合 → HTML

```python
subprocess.run(CMD + SEND, cwd=PROJECT, check=True)
```

最大470 APIメソッド呼出し（5 RPMで送信間隔を制限）。同じ実験の完了済みの馬は再送信しない。曖昧な失敗を自動再試行しない。途中で止まればログを確認する。同一実験のバッチを並行実行しない。全235頭の有効なVLM結果がない限り後段で停止する。

出力：local_results/integrated_01/index.html、predictions.csv、evaluation.json、fusion_coefficients.json、cosine_summary.json。元の固定35骨格は local_results/fixed35、近似姿勢は study_01/closest_pose に保存する。Bは正規化着順をレース内相対値としたもので、真の着順確率とは区別する。Ridge正則化1、分数ロジット正則化0.01、100木は初回比較の固定候補であり最適性を主張しない。
