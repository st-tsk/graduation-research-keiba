"""Validate external VLM JSON; never invoke an API or upload a video."""
import argparse
import json
from pathlib import Path
from .core import write_json, ROOT

def validate(data,view):
    if not isinstance(data,dict) or data.get("view")!=view:
        raise ValueError(f"Expected {view}")
    j=data.get("judgment")
    if not isinstance(j,str) or not j.strip() or len(j)>80 or "\n" in j:
        raise ValueError("Judgment must be a short single phrase")
    obs=data.get("observations")
    if not isinstance(obs,list) or not obs:
        raise ValueError("Require observation evidence")
    for row in obs:
        if not isinstance(row,dict):
            raise ValueError("Invalid observation")
        fields=("region","fact","interpretation","relation","uncertainty")
        if any(not isinstance(row.get(k),str) or not row[k].strip() for k in fields):
            raise ValueError("Incomplete observation")
        if row["relation"] not in ("支持","反対","判断保留"):
            raise ValueError("Invalid relation")
        if view=="appearance" and row.get("source") not in ("skeleton","contour","local_relative_luminance"):
            raise ValueError("Invalid image source")
    return j.strip().rstrip("。．.")

def combine(behavior,appearance):
    b=validate(behavior,"behavior")
    a=validate(appearance,"appearance")
    # Preserve the two outputs without a third model inventing connective meaning.
    return f"様子は「{b}」、見た目は「{a}」。"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--behavior",type=Path,required=True)
    p.add_argument("--appearance",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    b=json.loads(args.behavior.read_text(encoding="utf-8"))
    a=json.loads(args.appearance.read_text(encoding="utf-8"))
    sentence=combine(b,a)
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/"analysis.json",{"behavior":b,"appearance":a,"sentence_ja":sentence})
    for n in ("behavior","appearance"):
        (args.out/f"prompt_{n}.txt").write_bytes((ROOT/"prompts"/f"{n}.txt").read_bytes())
    print(sentence)
if __name__=="__main__": main()
