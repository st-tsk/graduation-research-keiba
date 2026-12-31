"""Run the authorized experiment on CPU or the configured GPU server."""
import argparse, os, subprocess, sys
from pathlib import Path
import pandas as pd
from .core import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-project",type=Path)
    p.add_argument("--old-results",type=Path,help="Exact directory of extracted G+ results")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--token",type=Path)
    p.add_argument("--prepared-vision",type=Path)
    p.add_argument("--inspect-only",action="store_true")
    p.add_argument("--send",action="store_true")
    p.add_argument("--confirm-free-and-rights",action="store_true")
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.old_results is None and a.old_project is None:p.error("Specify --old-results or --old-project")
    old_results=a.old_results if a.old_results is not None else a.old_project/"results_gpu"
    os.environ["PADDOCK_DEVICE"]=a.device
    if a.device=="cpu":os.environ["CUDA_VISIBLE_DEVICES"]=""
    print("Execution device:",a.device,flush=True)
    root=ROOT;priv=root/"private_data";local=root/"local_results";study=local/"study_01"
    model="sonoisa/sentence-bert-base-ja-mean-tokens-v2";revision="95600a1d6309f195dd596c974805f6ed9badf162"
    def run(module,argv):
        subprocess.run([sys.executable,"-m","src.keiba_research."+module,*map(str,argv)],cwd=root,check=True)
    cmd=["--manifest",priv/"manifest_235.csv","--comments",priv/"comment_index_235.csv","--legacy",priv/"legacy",
        "--old-results",old_results,"--fixed-results",local/"fixed35","--study",study,
        "--model","gemini-3.1-flash-lite","--closest-pose-fallback","--rpm","5","--max-calls","470"]
    if a.prepared_vision:cmd+=["--prepared-vision",a.prepared_vision]
    if a.inspect_only:
        if a.send:p.error("Do not combine inspect and send")
        run("gpu_batch",cmd+["--inspect-only"]);return
    if not a.token or not a.token.is_file():p.error("Valid Drive read-only token required")
    cmd+=["--token",a.token]
    if a.limit is not None:cmd+=["--limit",a.limit]
    if a.send:
        if not a.confirm_free_and_rights:p.error("Explicit authorization for free quota and upload rights required")
        cmd+=["--send","--confirm-free-and-rights"]
    run("gpu_batch",cmd)
    if not a.send or a.limit is not None:return
    texts=study/"texts.csv"
    if len(pd.read_csv(texts))!=235:raise RuntimeError("All 235 VLM pairs required before training")
    emb=local/"embeddings_01";out=local/"integrated_01"
    if not (emb/"embeddings.npz").exists():
        run("embed",["--texts",texts,"--expert-embeddings",priv/"expert_embeddings.npz","--model",model,
            "--revision",revision,"--device",a.device,"--out",emb])
    if not (out/"manifest.json").exists():
        run("train",["--entries",priv/"entries.csv","--race-history",priv/"history_features.csv","--embeddings",emb/"embeddings.npz",
             "--out",out,"--alignment","residual-ridge","--ridge-penalty","1","--pls-components","2",
             "--regression","fractional-logit","--logit-penalty","0.01","--fusion-loss","brier",
             "--lgbm-config",priv/"lightgbm_initial.json","--approve-experimental"])
    if not (out/"index.html").exists():
        run("report",["--results",out,"--study",study,"--feature-audit",priv,"--baseline",local/"baseline","--out",out/"index.html"])
    print("Completed:",out)
if __name__=="__main__":main()
