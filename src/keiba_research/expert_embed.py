"""Encode authorized expert comments privately; emit vectors and IDs, not comment text."""
import argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .core import KEY, write_json
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comments",type=Path,required=True);p.add_argument("--model",required=True)
    p.add_argument("--revision",required=True);p.add_argument("--device",default="cpu");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    from sentence_transformers import SentenceTransformer
    d=pd.read_csv(a.comments,dtype={k:str for k in KEY})
    d=d[d.expert_comment.fillna("").str.strip().ne("")].copy()
    if d.empty or d.duplicated(KEY).any():raise ValueError("Invalid expert pairs")
    model=SentenceTransformer(a.model,revision=a.revision,device=a.device,trust_remote_code=False)
    y=model.encode(d.expert_comment.tolist(),normalize_embeddings=True,show_progress_bar=True)
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/"expert_embeddings.npz",race_id=d.race_id.to_numpy(str),horse_id=d.horse_id.to_numpy(str),expert=y,
        model=np.asarray(a.model),revision=np.asarray(a.revision))
    write_json(a.out/"expert_manifest.json",{"model":a.model,"revision":a.revision,"rows":len(d),"dimension":y.shape[1],
        "input_sha256":hashlib.sha256(a.comments.read_bytes()).hexdigest(),"note":"Expert text not distributed; vectors for local research only."})
if __name__=="__main__":main()
