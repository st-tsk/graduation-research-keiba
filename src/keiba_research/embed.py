"""Encode validated VLM text and optional paired expert text with one explicit model."""
import argparse, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .core import KEY, write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--texts",type=Path,required=True,help="CSV IDs, sentence_ja, expert_comment")
    p.add_argument("--model",required=True,help="Approved Japanese Sentence-BERT model or local path")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--expert-embeddings",type=Path,help="Previously encoded private comment vectors; no comment text needed")
    args=p.parse_args()
    d=pd.read_csv(args.texts,dtype={k:str for k in KEY})
    if d.empty or d.duplicated(KEY).any() or d[KEY].isna().any().any():
        raise ValueError("Unique exact race/horse IDs required")
    if d.sentence_ja.fillna("").str.strip().eq("").any():
        raise ValueError("No missing VLM text permitted")
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(args.model,revision=args.revision,device=args.device,trust_remote_code=False)
    x=model.encode(d.sentence_ja.tolist(),normalize_embeddings=True)
    y=np.full_like(x,np.nan)
    if args.expert_embeddings:
        with np.load(args.expert_embeddings,allow_pickle=False) as f:
            if str(f["model"])!=args.model or str(f["revision"])!=args.revision:
                raise ValueError("Expert vectors use a different model or revision")
            keys=pd.DataFrame({k:f[k].astype(str) for k in KEY})
            values=f["expert"]
        if keys.duplicated(KEY).any() or values.ndim!=2 or values.shape!=(len(keys),x.shape[1]):
            raise ValueError("Invalid expert vector table")
        ix=d[KEY].merge(keys.assign(expert_index=np.arange(len(keys))),on=KEY,how="left",validate="one_to_one").expert_index
        paired=ix.notna().to_numpy()
        y[paired]=values[ix[paired].to_numpy(int)]
    else:
        comments=d.expert_comment.fillna("").astype(str)
        paired=comments.str.strip().ne("").to_numpy()
        if paired.any():
            y[paired]=model.encode(comments[paired].tolist(),normalize_embeddings=True)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/"embeddings.npz",race_id=d.race_id.to_numpy(dtype=str),
                        horse_id=d.horse_id.to_numpy(dtype=str),vlm=x,expert=y)
    write_json(args.out/"embedding_manifest.json",{"model":args.model,"revision":args.revision,"device":args.device,
        "rows":len(d),"paired":int(paired.sum()),"dimension":x.shape[1],
        "input_sha256":hashlib.sha256(args.texts.read_bytes()).hexdigest()})
if __name__=="__main__": main()
