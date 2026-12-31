"""Explicitly selected experimental pipeline on prepared data; no external API."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from .core import (KEY, features, read_entries, normalize_by_race, rank_labels,
                    fuse, fit_alpha, metrics, cosine_rows, ResidualRidge,
                    FractionalLogit, write_json)

def load_embeddings(path,d):
    with np.load(path,allow_pickle=False) as f:
        keys=pd.DataFrame({k:f[k].astype(str) for k in KEY})
        x,y=f["vlm"],f["expert"]
    if len(x)!=len(keys) or x.ndim!=2 or y.shape!=x.shape or keys.duplicated(KEY).any():
        raise ValueError("Embedding keys or shapes incorrect")
    lookup=keys.assign(ix=np.arange(len(keys)))
    merged=d[KEY].merge(lookup,on=KEY,how="left",validate="one_to_one")
    ix=merged.ix
    if ix.isna().any():
        raise ValueError("Missing VLM embeddings: complete races required for this experiment")
    x,y=x[ix.to_numpy(int)],y[ix.to_numpy(int)]
    if not np.isfinite(x).all():
        raise ValueError("VLM embeddings must be finite")
    if not np.all(np.isfinite(y).all(axis=1)|np.isnan(y).all(axis=1)):
        raise ValueError("Expert embedding must be all finite or all missing per row")
    return x,y

def rank_corr(score,target,races):
    vals=[]
    for r in pd.unique(races):
        ix=np.flatnonzero(np.asarray(races)==r)
        a,b=np.asarray(score)[ix],np.asarray(target)[ix]
        if len(set(a))>1 and len(set(b))>1:
            vals.append(float(spearmanr(a,b).statistic))
    return {"mean_spearman":float(np.mean(vals)) if vals else None,"races":len(vals)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--entries",type=Path,required=True)
    p.add_argument("--embeddings",type=Path,required=True)
    p.add_argument("--race-history",type=Path,help="Full feature table, strictly cut off at final training date")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--alignment",choices=["residual-ridge"],required=True)
    p.add_argument("--ridge-penalty",type=float,required=True)
    p.add_argument("--pls-components",type=int,required=True)
    p.add_argument("--regression",choices=["fractional-logit"],required=True)
    p.add_argument("--logit-penalty",type=float,required=True)
    p.add_argument("--fusion-loss",choices=["brier","logloss"],required=True)
    p.add_argument("--lgbm-config",type=Path,required=True,help="Approved classifier kwargs JSON")
    p.add_argument("--approve-experimental",action="store_true",
                   help="Confirms pending choices incl. NaN, complete-race evaluation and relative score normalization")
    args=p.parse_args()
    if not args.approve_experimental:
        p.error("Review docs/decisions.md; explicit approval of candidate settings is required")
    if args.out.exists():
        p.error("Output must be a new directory")
    d=read_entries(args.entries)
    x,e=load_embeddings(args.embeddings,d)
    paired=np.isfinite(e).all(axis=1)
    tr=(d.split=="train").to_numpy()
    use=tr&paired
    va=(d.split=="validation").to_numpy()
    if use.sum()<3:
        raise ValueError("Not enough training comment pairs")
    if args.pls_components<1 or args.pls_components>min(use.sum()-1,x.shape[1]):
        raise ValueError("Infeasible PLS dimensions")
    settings=json.loads(args.lgbm_config.read_text(encoding="utf-8"))
    if not isinstance(settings,dict) or settings.get("objective","binary")!="binary":
        raise ValueError("One binary LightGBM model per rank")
    if "random_state" not in settings:
        raise ValueError("Explicit LightGBM random_state required")
    from lightgbm import LGBMClassifier
    import joblib
    col=features()
    X=d[col]; labels=rank_labels(d.finish_rank)
    mapper=ResidualRidge().fit(x[use],e[use],args.ridge_penalty)
    adjusted=mapper.transform(x)
    pls=PLSRegression(n_components=args.pls_components).fit(adjusted[use],d.target_rank_01.to_numpy()[use])
    z=pls.transform(adjusted)
    reg=FractionalLogit().fit(z[use],d.target_rank_01.to_numpy()[use],args.logit_penalty)
    scores=reg.predict(z)
    q=normalize_by_race(scores,d.race_id)
    from .baseline import fit_racing
    models,a,racing_training=fit_racing(d,settings,args.race_history)
    alpha=fit_alpha(a[va],q[va],labels[va],args.fusion_loss)
    c=fuse(a,q,alpha)
    # Preserve per-stage numerical outputs as well as evaluation.
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    d.to_csv(out/"entries_features.csv",index=False)
    d[KEY+["split"]].assign(expert_available=paired).to_csv(out/"cohort.csv",index=False)
    audit=pd.DataFrame({"feature":col,"missing":[int(X[k].isna().sum()) for k in col]})
    audit.to_csv(out/"feature_missing.csv",index=False)
    np.savez_compressed(out/"adjusted_embeddings.npz",race_id=d.race_id.to_numpy(str),
        horse_id=d.horse_id.to_numpy(str),before=x,after=adjusted,pls=z)
    cos=d.loc[paired,KEY+["split"]].copy()
    cos["cosine_before"]=cosine_rows(x[paired],e[paired])
    cos["cosine_after"]=cosine_rows(adjusted[paired],e[paired])
    cos.to_csv(out/"cosine_pairs.csv",index=False)
    cosine_summary={}
    for s in ("train","validation","test"):
        g=cos[cos.split==s]
        cosine_summary[s]={"paired_count":len(g),
            "before":float(g.cosine_before.mean()) if len(g) else None,
            "after":float(g.cosine_after.mean()) if len(g) else None}
    write_json(out/"cosine_summary.json",cosine_summary)
    pred=d[KEY+["race_date","split","finish_rank","field_size","target_rank_01"]].copy()
    pred["paddock_expected_rank_01"]=scores
    pred["paddock_relative_q"]=q
    for k in range(3):
        pred[f"A_{k+1}"]=a[:,k];pred[f"C_{k+1}"]=c[:,k]
        pred[f"A_rank_{k+1}"]=pred.groupby("race_id")[f"A_{k+1}"].rank(ascending=False,method="min")
        pred[f"C_rank_{k+1}"]=pred.groupby("race_id")[f"C_{k+1}"].rank(ascending=False,method="min")
    pred.to_csv(out/"predictions.csv",index=False)
    imp=pd.DataFrame({"feature":col})
    for k,m in enumerate(models,1): imp[f"rank{k}_split_importance"]=m.feature_importances_
    imp.to_csv(out/"feature_importance.csv",index=False)
    pd.DataFrame(pls.x_weights_,columns=[f"component_{i+1}" for i in range(z.shape[1])]).to_csv(out/"pls_weights.csv",index=False)
    results={}
    for s in ("train","validation","test"):
        mask=(d.split==s).to_numpy(); races=d.race_id[mask]
        results[s]={"A":metrics(a[mask],labels[mask],races),"C":metrics(c[mask],labels[mask],races),
            "B":{"mae_normalized_rank":float(np.abs(scores[mask]-d.target_rank_01.to_numpy()[mask]).mean()),
                 "rmse_normalized_rank":float(np.sqrt(np.mean((scores[mask]-d.target_rank_01.to_numpy()[mask])**2))),
                 **rank_corr(scores[mask],d.target_rank_01[mask],races)}}
        for model,prob in (("A",a),("C",c)):
            results[s][model]["winner_probability_rank_correlation"]=rank_corr(prob[mask,0],d.target_rank_01[mask],races)
    write_json(out/"evaluation.json",results)
    write_json(out/"fusion_coefficients.json",{"loss":args.fusion_loss,"learned_on":"validation",
        "alpha_racing":dict(zip(["1","2","3"],alpha.tolist())),
        "alpha_paddock":dict(zip(["1","2","3"],(1-alpha).tolist()))})
    joblib.dump({"lgbm":models,"alignment":mapper,"pls":pls,"regression":reg,"alpha":alpha},out/"models.joblib")
    write_json(out/"manifest.json",{"status":"completed_exploratory","paired_train":int(use.sum()),
        "entries_sha256":hashlib.sha256(args.entries.read_bytes()).hexdigest(),
        "embeddings_sha256":hashlib.sha256(args.embeddings.read_bytes()).hexdigest(),
        "lgbm_config":settings,"racing_training":racing_training,"config":{k:str(v) for k,v in vars(args).items()},
        "note":"B is normalized finishing-rank estimate, not a calibrated rank probability. No confirmation of cross-rank coherence; see metrics."})
    print(f"Exploratory results saved: {out}")
if __name__=="__main__": main()
