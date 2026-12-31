"""Exploratory nested five-fold date-grouped CV, using complete races only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from lightgbm import LGBMClassifier
from .core import (KEY, features, read_entries, rank_labels, normalize_by_race,
                   ResidualRidge, FractionalLogit, fit_alpha, fuse, metrics,
                   cosine_rows, write_json)
from .train import load_embeddings, rank_corr
from .baseline import historical_training

def run(args):
    d=read_entries(args.entries)
    with np.load(args.embeddings,allow_pickle=False) as z:
        keys=pd.DataFrame({k:z[k].astype(str) for k in KEY})
    if keys.duplicated(KEY).any(): raise ValueError("Duplicate embeddings")
    d=d.merge(keys,on=KEY,how="inner",validate="one_to_one")
    d=d.groupby("race_id",sort=False).filter(lambda g: len(g)==g.field_size.iloc[0]).reset_index(drop=True)
    x,e=load_embeddings(args.embeddings,d)
    paired=np.isfinite(e).all(axis=1)
    dates=sorted(d.race_date.unique())
    if len(dates)!=5: raise ValueError("Expected exactly five distinct dates for this pilot")
    history,history_info=historical_training(args.history,pd.Timestamp(dates[0])-pd.Timedelta(days=1))
    cols=features()
    settings=json.loads(args.config.read_text())
    if settings.get("objective","binary")!="binary" or "random_state" not in settings: raise ValueError("Invalid baseline settings")
    labels=rank_labels(d.finish_rank)
    target=d.target_rank_01.to_numpy()
    day=d.race_date.to_numpy()
    if len(d)!=124 or d.race_id.nunique()!=8: raise ValueError("Expected pilot cohort of 124 horses and 8 races")
    if args.out.exists(): raise FileExistsError(args.out)

    def fit_predict(train,test):
        tr=np.flatnonzero(train); te=np.flatnonzero(test)
        use=tr[paired[tr]]
        if len(use)<3: raise ValueError("Not enough paired training rows for 2-component PLS")
        mapper=ResidualRidge().fit(x[use],e[use],1.)
        zz=mapper.transform(x[use])
        pls=PLSRegression(n_components=2).fit(zz,target[use])
        reg=FractionalLogit().fit(pls.transform(zz),target[use],.01)
        adjusted=mapper.transform(x[te])
        score=reg.predict(pls.transform(adjusted))
        q=normalize_by_race(score,d.race_id.iloc[te])
        td=pd.concat([history[KEY+cols+["finish_rank"]],d.iloc[tr][KEY+cols+["finish_rank"]]],ignore_index=True)
        if td.duplicated(KEY).any(): raise ValueError("Duplicate baseline training rows")
        td["going"]=pd.Categorical(td["going"],categories=["良","稍重","重","不良"])
        ys=rank_labels(td.finish_rank)
        ps=[]
        for k in range(3):
            m=LGBMClassifier(**settings).fit(td[cols],ys[:,k])
            ps.append(m.predict_proba(d.iloc[te][cols])[:,1])
        a=normalize_by_race(np.column_stack(ps),d.race_id.iloc[te])
        return te,a,q,score,adjusted,len(use)

    n=len(d)
    apos=np.full((n,3),np.nan); cpos=apos.copy()
    qpos=np.full(n,np.nan); scores=qpos.copy()
    before=qpos.copy(); after=qpos.copy()
    foldnum=np.zeros(n,int)
    foldrows=[]; all_alpha=[]
    for k,held in enumerate(dates,1):
        outer_test=day==held; outer_train=~outer_test
        ai=[]; qi=[]; yi=[]
        for inner in dates:
            if inner==held: continue
            v=outer_train&(day==inner)
            tr=outer_train&~v
            ix,a,q,_,_,_=fit_predict(tr,v)
            ai.append(a);qi.append(q);yi.append(labels[ix])
        alpha=fit_alpha(np.concatenate(ai),np.concatenate(qi),np.concatenate(yi),"brier")
        ix,a,q,score,adj,num_pairs=fit_predict(outer_train,outer_test)
        c=fuse(a,q,alpha)
        apos[ix]=a;cpos[ix]=c;qpos[ix]=q;scores[ix]=score;foldnum[ix]=k
        ok=paired[ix]
        if ok.any():
            before[ix[ok]]=cosine_rows(x[ix[ok]],e[ix[ok]])
            after[ix[ok]]=cosine_rows(adj[ok],e[ix[ok]])
        result={"fold":k,"test_date":str(pd.Timestamp(held).date()),
                "train_horses":int(outer_train.sum()),"test_horses":len(ix),
                "paired_train":num_pairs,"paired_test":int(ok.sum()),
                "cosine_before":float(np.mean(before[ix[ok]])) if ok.any() else None,
                "cosine_after":float(np.mean(after[ix[ok]])) if ok.any() else None,
                "alpha_paddock":dict(zip(["1","2","3"],(1-alpha).tolist())),
                "A":metrics(a,labels[ix],d.race_id.iloc[ix]),
                "C":metrics(c,labels[ix],d.race_id.iloc[ix]),
                "B":{"mae_normalized_rank":float(np.mean(np.abs(score-target[ix]))),
                     **rank_corr(score,target[ix],d.race_id.iloc[ix])}}
        foldrows.append(result);all_alpha.append(1-alpha)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    if not np.isfinite(apos).all() or not np.isfinite(cpos).all() or not np.isfinite(scores).all() or not (foldnum>0).all():
        raise ValueError("Incomplete outer predictions")
    pred=d[KEY+["race_date","finish_rank","field_size","target_rank_01"]].copy()
    pred["fold"]=foldnum;pred["expert_available"]=paired
    pred["cosine_before"]=before;pred["cosine_after"]=after
    pred["paddock_expected_rank_01"]=scores;pred["paddock_relative_q"]=qpos
    pred["B_rank"]=pred.groupby("race_id")["paddock_relative_q"].rank(ascending=False,method="min")
    for j in range(3):
        pred[f"A_{j+1}"]=apos[:,j];pred[f"C_{j+1}"]=cpos[:,j]
        for m in ("A","C"):
            pred[f"{m}_rank_{j+1}"]=pred.groupby("race_id")[f"{m}_{j+1}"].rank(ascending=False,method="min")
    result={"horses":len(d),"races":int(d.race_id.nunique()),"fold_count":len(dates),"paired":int(paired.sum()),
            "cosine_before":float(np.mean(before[paired])),"cosine_after":float(np.mean(after[paired])),
            "mean_alpha_paddock":dict(zip(["1","2","3"],np.mean(all_alpha,axis=0).tolist())),
            "A":metrics(apos,labels,d.race_id),"C":metrics(cpos,labels,d.race_id),
            "B":{"mae_normalized_rank":float(np.mean(np.abs(scores-target))),
                 "rmse_normalized_rank":float(np.sqrt(np.mean((scores-target)**2))),
                 **rank_corr(scores,target,d.race_id)},
            "baseline_history":history_info,
            "warning":"Retrospective grouped CV, not prospective backtest. Later training dates may follow held-out dates. Historical baseline uses only dates before initial pilot plus fold-training rows. B is a relative distribution, not calibrated rank probability."}
    args.out.mkdir(parents=True,exist_ok=False)
    pred.to_csv(args.out/"predictions_oof.csv",index=False)
    write_json(args.out/"evaluation_oof.json",result)
    write_json(args.out/"fold_results.json",foldrows)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("entries","embeddings","history","config","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__": main()
