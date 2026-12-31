# CPUのみで実験を続ける

GPUのないPCでも同じ手法で実行する。Geminiは外部APIで実行され、ローカルではGPUを使わない。旧抽出結果があれば再利用可能。実験方法・235頭・分割・モデル・プロンプトの変更なし。CPU版の実映像・API接続は未検証。

## 1. Python環境と必要ライブラリ
Python 3.12 の仮想環境を作成して有効化する。FFmpegとffprobeがPATH上に必要。展開先をカレントディレクトリとする。Windows/LinuxのCPU版PyTorchを使用する。

```text
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt -r requirements-vlm.txt
python -m pip install -r private_data/legacy/paddock_gpu_pipeline/g/requirements-model.txt -r private_data/legacy/paddock_gpu_pipeline/requirements-drive.txt matplotlib pillow
```

macOSでは最初のコマンドの --index-url 以下を除く。初回はモデル重みの取得に外部接続が必要。実際に利用するPythonとpipを一致させる。旧サーバーのPython環境は必須ではない。

## 2. 既存抽出があるか確認（通信なし）

```python
from pathlib import Path
import os, subprocess, sys
PROJECT = Path.cwd()
assert (PROJECT / "private_data/manifest_235.csv").is_file()
PYTHON = sys.executable
os.environ["PADDOCK_DEVICE"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# 既存の results_gpu/results_drive をコピー済みならそのディレクトリへ変更
RESULTS = PROJECT / "local_results/extracted_cpu"
CMD = [PYTHON, "-m", "src.keiba_research.server_run",
       "--device", "cpu", "--old-results", str(RESULTS)]
subprocess.run(CMD + ["--inspect-only"], cwd=PROJECT, check=True)
```

## 3. 旧抽出結果がない場合だけ、CPUで全頭の抽出
有効な読み取り専用Driveトークンを選択する（チャットやGitHubには貼らない）。
以下をまず2頭で実行。成功と画質を確認してから、--limit 2 を除いて235頭を実行。
--keep-review は近似姿勢生成用の phase_cache.npz を保持するため必須。

```python
TOKEN = Path.home() / "Downloads/drive-token-new.json"  # 実際のパスへ変更
assert TOKEN.is_file()
EXTRACT = [PYTHON, str(PROJECT / "private_data/legacy/paddock_gpu_pipeline/batch_drive.py"),
           "--manifest", str(PROJECT / "private_data/manifest_235.csv"),
           "--token", str(TOKEN), "--out", str(RESULTS),
           "--threads", "4", "--keep-review"]
subprocess.run(EXTRACT + ["--limit", "2"], cwd=PROJECT, check=True)
# 2頭を確認した後: subprocess.run(EXTRACT, cwd=PROJECT, check=True)
```

既存GPU出力の再利用時、近似姿勢が必要な馬で phase_cache.npz が残っていない場合は追加抽出が必要。旧データを上書きしない。旧データの一部だけある場合は出力の混在や取り違えを避けるため先に相談。

## 4. VLM・Sentence-BERT・PLS・統合
GPUは不要。キーをローカルで入力する。無料枠と動画送信権限を確認してから送信フラグを使う。

```python
from getpass import getpass
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    os.environ["GEMINI_API_KEY"] = getpass("Gemini API key: ")
CMD += ["--token", str(TOKEN)]
subprocess.run(CMD + ["--limit", "2"], cwd=PROJECT, check=True)
# 上は通信準備（Gemini呼出なし）
SEND = ["--send", "--confirm-free-and-rights"]
# 無料枠・権限確認後:
# subprocess.run(CMD + SEND + ["--limit", "2"], cwd=PROJECT, check=True)
# 2頭の応答確認後:
# subprocess.run(CMD + SEND, cwd=PROJECT, check=True)
```

完了後の local_results/integrated_01/index.html を開く。235頭の有効なVLM出力が揃う前に学習を実行しない。CPUの動画抽出は以前の2頭で約2分強/頭だったため、全頭で約9時間が参考目安（PC・映像・近似姿勢処理などで変動）。Geminiの所要時間は追加。既存抽出を再利用すれば短縮できる。

## このパケットでの実測検証
現在のCPU環境では235頭の競走予測Aと94×768専門家ベクトルを検査し、Aの精度を再算出した。local_results/cpu_audit.json を参照。新規VLM呼出は0件。現在の環境には抽出済み235頭のデータ・Geminiキー・姿勢モデルがないため、B/C未学習。
