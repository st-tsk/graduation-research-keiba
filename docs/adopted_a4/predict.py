"""Adopted Method 1 (A4 + exact Plackett-Luce marginals)."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
BETA = 0.7998308851361366
KEY = ["race_id", "horse_id"]
CATEGORIES = ["良", "稍重", "重", "不良"]

def plackett_luce(p):
    """P(exact rank 1, 2, 3), per horse, without replacement."""
    p = np.asarray(p, dtype=float)
    if len(p) < 3 or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Three or more horses and strictly positive finite weights required")
    p = p / p.sum()
    q = np.zeros((len(p), 3))
    q[:, 0] = p
    for i in range(len(p)):
        remaining = p.copy()
        remaining[i] = 0
        remaining /= remaining.sum()
        q[:, 1] += p[i] * remaining
        for j in range(len(p)):
            if i == j:
                continue
            last = p.copy()
            last[[i, j]] = 0
            last /= last.sum()
            q[:, 2] += p[i] * remaining[j] * last
    assert np.allclose(q.sum(axis=0), 1.0, atol=1e-12)
    assert (q.sum(axis=1) <= 1 + 1e-12).all()
    return q

def probabilities_from_scores(scores, beta=BETA):
    return plackett_luce(softmax(beta * np.asarray(scores, float)))

def predict(data, model_path, feature_path, beta=BETA):
    import lightgbm as lgb
    columns = pd.read_csv(feature_path).column.tolist()
    if data.duplicated(KEY).any():
        raise ValueError("Duplicate race_id/horse_id")
    x = data[columns].copy()
    for c in columns:
        if c == "going":
            x[c] = pd.Categorical(x[c], categories=CATEGORIES)
        else:
            x[c] = pd.to_numeric(x[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    model = lgb.Booster(model_file=str(model_path))
    if model.feature_name() != columns:
        raise ValueError("Feature order is different from the frozen A4 model")
    out = data[KEY].copy()
    out["eligible"] = x["previous_distance_standardized_time"].notna()
    out["status"] = np.where(out.eligible, "pending", "no_usable_prior_time")
    for c in ["score", "P1", "P2", "P3"]:
        out[c] = np.nan
    for _, g in out.groupby("race_id"):
        idx = g.index[g.eligible]
        if len(idx) < 3:
            out.loc[idx, "status"] = "fewer_than_3_eligible"
            continue
        s = model.predict(x.loc[idx, columns])
        out.loc[idx, "score"] = s
        out.loc[idx, ["P1", "P2", "P3"]] = probabilities_from_scores(s, beta)
        out.loc[idx, "status"] = "predicted"
    return out

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--features", type=Path, required=True, help="One row per horse and race; pre-race features only")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--model", type=Path, default=ROOT/"A4.txt")
    a.add_argument("--feature-spec", type=Path, default=ROOT/"features.csv")
    a.add_argument("--beta", type=float, default=BETA)
    args = a.parse_args()
    d = pd.read_csv(args.features, dtype=dict.fromkeys(KEY, str))
    o = predict(d, args.model, args.feature_spec, args.beta)
    o.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(o.status.value_counts().to_string())

if __name__ == "__main__":
    main()
