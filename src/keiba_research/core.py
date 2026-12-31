"""Confirmed formulas and strict input checks. No implicit imputation."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ["race_id", "horse_id"]
RANKS = (1, 2, 3)

def features():
    cols = pd.read_csv(ROOT / "config/features.csv")["column"].tolist()
    if len(cols) != 29 or len(set(cols)) != 29:
        raise ValueError("Expected the approved 29-feature registry")
    return cols

def rank_target(rank, size):
    r, n = np.asarray(rank, float), np.asarray(size, float)
    if (not np.isfinite(r).all() or not np.isfinite(n).all()
            or np.any(n <= 1) or np.any(r < 1) or np.any(r > n)
            or np.any(r != np.floor(r)) or np.any(n != np.floor(n))):
        raise ValueError("Invalid finishing rank or field size")
    return (n-r)/(n-1)

def read_entries(path):
    d = pd.read_csv(path, dtype={"race_id":str, "horse_id":str, "split":str})
    must = KEY + ["race_date", "finish_rank", "field_size", "split"] + features()
    missing = set(must)-set(d.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if d.empty or d[KEY].isna().any().any() or d.duplicated(KEY).any():
        raise ValueError("Empty dataset, invalid IDs, or duplicate IDs")
    if not d.race_id.str.fullmatch(r"\d{12}").all() or not d.horse_id.str.fullmatch(r"\d{10}").all():
        raise ValueError("Use exact 12-digit race ID and 10-digit horse ID")
    d["race_date"] = pd.to_datetime(d.race_date, errors="raise").dt.normalize()
    if d.race_date.isna().any():
        raise ValueError("Missing race date")
    for rid,g in d.groupby("race_id"):
        if g.field_size.nunique()!=1 or g.field_size.iloc[0]!=len(g) or len(g)<3:
            raise ValueError(f"Incomplete race or inconsistent head count: {rid}")
        if g.race_date.nunique()!=1 or g.split.nunique()!=1:
            raise ValueError(f"Race spans dates or splits: {rid}")
        if set(g.finish_rank)!=set(range(1,len(g)+1)):
            raise ValueError(f"Ties / invalid finishing positions need reviewed handling: {rid}")
    if set(d.split)!={"train","validation","test"}:
        raise ValueError("Require all three predeclared splits")
    tr,va,te=(d[d.split==s].race_date for s in ("train","validation","test"))
    if not (tr.max()<va.min() and va.max()<te.min()):
        raise ValueError("Require strictly chronological non-overlapping date splits")
    for c in features():
        if c=="going":
            valid={"良","稍重","重","不良"}
            if not set(d[c].dropna()).issubset(valid):
                raise ValueError("going must be 良/稍重/重/不良 or missing")
            d[c]=pd.Categorical(d[c],categories=["良","稍重","重","不良"])
        else:
            d[c]=pd.to_numeric(d[c], errors="raise")
            if np.isinf(d[c]).any():
                raise ValueError(f"Infinite feature {c}")
    d["target_rank_01"]=rank_target(d.finish_rank,d.field_size)
    return d.reset_index(drop=True)

def normalize_by_race(values, races):
    """For finite nonnegative values, group-sum normalization; never fill missing."""
    p=np.asarray(values,float)
    if p.ndim not in (1,2) or len(p)!=len(races) or not np.isfinite(p).all() or np.any(p<0):
        raise ValueError("Expected finite nonnegative complete-race scores")
    out=p.copy()
    for rid in pd.unique(np.asarray(races)):
        ix=np.flatnonzero(np.asarray(races)==rid)
        s=p[ix].sum(axis=0)
        if np.any(s<=0):
            raise ValueError(f"Zero sum in race {rid}")
        out[ix]=p[ix]/s
    return out

def fuse(a, q, alpha):
    a,q,w=np.asarray(a,float),np.asarray(q,float),np.asarray(alpha,float)
    if a.ndim!=2 or a.shape[1]!=3 or q.shape!=(len(a),) or w.shape!=(3,):
        raise ValueError("A must be n x 3; q must be n; alpha must have three elements")
    if any(not np.isfinite(x).all() or np.any(x<0) or np.any(x>1) for x in (a,q,w)):
        raise ValueError("Inputs must be in [0,1]")
    return w*a+(1-w)*q[:,None]

def rank_labels(rank):
    return (np.asarray(rank)[:,None]==np.asarray(RANKS)[None,:]).astype(float)

def fit_alpha(a,q,y,metric):
    """Learn on validation only. Brier optimum analytic; log loss bounded scalar."""
    a,q,y=np.asarray(a,float),np.asarray(q,float),np.asarray(y,float)
    if a.shape!=y.shape or not len(a):
        raise ValueError("Empty or inconsistent validation arrays")
    fuse(a,q,np.zeros(3))
    if not np.isin(y,[0,1]).all():
        raise ValueError("Expected binary labels")
    z=a-q[:,None]
    if metric=="brier":
        den=np.sum(z*z,axis=0)
        # If equal predictions, weights unidentifiable; explicitly prefer unchanged A.
        return np.clip(np.divide(np.sum(z*(y-q[:,None]),axis=0),den,
                                 out=np.ones(3),where=den>0),0,1)
    if metric=="logloss":
        from scipy.optimize import minimize_scalar
        w=[]
        for k in range(3):
            if np.allclose(z[:,k],0):
                w.append(1.); continue
            def objective(t):
                p=np.clip(q+t*z[:,k],1e-12,1-1e-12)
                return -np.mean(y[:,k]*np.log(p)+(1-y[:,k])*np.log1p(-p))
            opt=minimize_scalar(objective,bounds=(0,1),method="bounded")
            if not opt.success:
                raise RuntimeError("Coefficient optimization failed")
            w.append(min([0.,1.,opt.x],key=objective))
        return np.array(w)
    raise ValueError("Choose brier or logloss")

def metrics(p,y,races):
    p,y=np.asarray(p,float),np.asarray(y,float)
    safe=np.clip(p,1e-12,1-1e-12)
    err=np.mean((p-y)**2,axis=0)
    ll=-np.mean(y*np.log(safe)+(1-y)*np.log1p(-safe),axis=0)
    groups=[np.flatnonzero(np.asarray(races)==r) for r in pd.unique(np.asarray(races))]
    maxdev=max(float(np.abs(p[ix].sum(axis=0)-1).max()) for ix in groups)
    hit=np.mean([y[ix[np.argmax(p[ix,0])],0] for ix in groups])
    return {"horses":len(p),"races":len(groups),
            "brier":dict(zip(map(str,RANKS),err.tolist())),
            "logloss":dict(zip(map(str,RANKS),ll.tolist())),
            "top1_accuracy":float(hit),"max_column_sum_error":maxdev,
            "horses_row_sum_over_1":int(np.sum(p.sum(axis=1)>1+1e-9))}

def cosine_rows(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2:
        raise ValueError("Cosine requires matching matrices")
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    if np.any(denom<=0) or not np.isfinite(denom).all():
        raise ValueError("Zero or nonfinite embedding")
    return np.sum(a*b,axis=1)/denom

def unit(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Embedding must be a finite matrix")
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if np.any(norm<=0): raise ValueError("Zero embedding")
    return x/norm

class ResidualRidge:
    """Candidate mapping. Minimize squared residual on unit training embeddings.
    Cosine is evaluation, NOT the optimized loss. No use of validation/test pairs."""
    def fit(self,x,y,penalty):
        if penalty<=0: raise ValueError("Positive ridge penalty required")
        self.x=unit(x); y=unit(y)
        if self.x.shape!=y.shape: raise ValueError("Matching dimension required")
        self.dual=np.linalg.solve(self.x@self.x.T+penalty*np.eye(len(self.x)),y-self.x)
        return self
    def transform(self,x):
        x=unit(x)
        return unit(x+(x@self.x.T)@self.dual)

class FractionalLogit:
    """Candidate logistic-link model for fractional target y in [0,1]."""
    def fit(self,x,y,penalty):
        from scipy.optimize import minimize
        from scipy.special import expit
        x,y=np.asarray(x,float),np.asarray(y,float)
        if penalty<0 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any((y<0)|(y>1)):
            raise ValueError("Invalid fractional targets or penalty")
        if len(x)!=len(y) or len(x)<2: raise ValueError("Need matching nonempty data")
        z=np.column_stack([np.ones(len(x)),x])
        def fun(w):
            eta=z@w
            loss=np.mean(np.logaddexp(0,eta)-y*eta)+penalty*np.dot(w[1:],w[1:])/2
            grad=z.T@(expit(eta)-y)/len(y)
            grad[1:]+=penalty*w[1:]
            return loss,grad
        res=minimize(fun,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B")
        if not res.success: raise RuntimeError(res.message)
        self.coef_=res.x
        return self
    def predict(self,x):
        from scipy.special import expit
        return expit(np.column_stack([np.ones(len(x)),x])@self.coef_)

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
