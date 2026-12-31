"""Train the racing-only LightGBM baseline and preserve the fixed pilot probabilities."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .core import features, read_entries, rank_labels, normalize_by_race, metrics, write_json

def historical_training(history, cutoff):
    d=pd.read_csv(history,dtype={"race_id":str,"horse_id":str},parse_dates=["race_date"])
    d=d[d.race_date<=cutoff].copy()
    # Preserve complete, untied races so labels for all three positions are unambiguous.
    valid=[]
    for _,g in d.groupby("race_id"):
        n=len(g)
        if n>=3 and g.field_size.eq(n).all() and set(g.finish_rank)==set(range(1,n+1)):
            valid.extend(g.index)
    x=d.loc[valid].copy()
    if x.empty:raise ValueError("No complete historical training races")
    x["going"]=pd.Categorical(x["going"],categories=["良","稍重","重","不良"])
    return x,{"raw_rows_before_cutoff":len(d),"training_rows":len(x),"training_races":int(x.race_id.nunique()),
              "cutoff":str(cutoff.date()),"excluded_rows":len(d)-len(x)}

def fit_racing(d, settings, history=None):
    from lightgbm import LGBMClassifier
    tr=(d.split=="train").to_numpy()
    td,info=historical_training(history,d.loc[tr,"race_date"].max()) if history else (d.loc[tr],{"training_rows":int(tr.sum()),"training_races":int(d.loc[tr,"race_id"].nunique()),"cutoff":str(d.loc[tr,"race_date"].max().date())})
    if "random_state" not in settings:raise ValueError("Specify random_state")
    col=features(); labels=rank_labels(td.finish_rank)
    models=[];raw=[]
    for k in range(3):
        model=LGBMClassifier(**settings).fit(td[col],labels[:,k])
        models.append(model);raw.append(model.predict_proba(d[col])[:,1])
    return models,normalize_by_race(np.column_stack(raw),d.race_id),info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("entries","history","config","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    import joblib
    d=read_entries(a.entries);settings=json.loads(a.config.read_text())
    models,prob,info=fit_racing(d,settings,a.history);labels=rank_labels(d.finish_rank)
    a.out.mkdir(parents=True,exist_ok=False)
    pred=d[["race_id","horse_id","split","finish_rank"]].copy()
    for i in range(3):
        pred[f"A_{i+1}"]=prob[:,i]
        pred[f"A_rank_{i+1}"]=pred.groupby("race_id")[f"A_{i+1}"].rank(ascending=False,method="min")
    pred.to_csv(a.out/"predictions_A.csv",index=False)
    write_json(a.out/"evaluation_A.json",{s:metrics(prob[d.split==s],labels[d.split==s],d.loc[d.split==s,"race_id"]) for s in ("train","validation","test")})
    write_json(a.out/"training_A.json",{**info,"settings":settings,"warning":"Historical CSV coverage starts 2025; training split metrics in-sample; validation/test are exploratory."})
    joblib.dump(models,a.out/"models_A.joblib")
if __name__=="__main__":main()
