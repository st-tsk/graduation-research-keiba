"""Two independent Gemini Interactions requests. Default is a local dry run."""
import argparse
import base64
import hashlib
import json
import os
import time
from pathlib import Path
from .core import ROOT, write_json
from .vlm import combine, validate

MIME={".mp4":("video","video/mp4"),".png":("image","image/png"),
      ".jpg":("image","image/jpeg"),".jpeg":("image","image/jpeg")}
# Local conservative cap; base64 overhead and JSON are additional.
MAX_BYTES=14_000_000

def make_schema(view):
    names=["region","fact","interpretation","relation","uncertainty"]
    if view=="appearance": names.append("source")
    return {"type":"object","properties":{"view":{"type":"string","enum":[view]},
        "judgment":{"type":"string"},"observations":{"type":"array","items":{
        "type":"object","properties":{k:{"type":"string"} for k in names},"required":names}}},
        "required":["view","judgment","observations"]}

def prepare(paths,prompt):
    infos=[];parts=[]
    for path,kind in paths:
        if not path.is_file() or path.suffix.lower() not in MIME or MIME[path.suffix.lower()][0]!=kind:
            raise ValueError(f"Invalid {kind} input: {path}")
        if path.stat().st_size==0: raise ValueError(f"Empty input: {path}")
        infos.append({"role":kind,"size":path.stat().st_size,"mime":MIME[path.suffix.lower()][1]})
    if sum(v["size"] for v in infos)>MAX_BYTES:
        raise ValueError("Inline request exceeds conservative local cap; prepare smaller authorized inputs")
    parts.append({"type":"text","text":prompt})
    for (path,_),info in zip(paths,infos):
        raw=path.read_bytes()
        info["sha256"]=hashlib.sha256(raw).hexdigest()
        parts.append({"type":info["role"],"mime_type":info["mime"],"data":base64.b64encode(raw).decode("ascii")})
    return infos,parts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("original","skeleton","contour","luminance","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model",required=True,help="Explicit approved Gemini model ID")
    p.add_argument("--send",action="store_true")
    p.add_argument("--confirm-free-and-rights",action="store_true",
                   help="Confirm free quota/project settings and right to send these inputs")
    a=p.parse_args()
    if a.send and not a.confirm_free_and_rights:
        p.error("Verify quota, billing and media upload rights first")
    if a.send and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        p.error("Configure API key in your local environment, never in GitHub")
    if a.out.exists(): p.error("Use a new output path; failed calls are not automatically retried")
    configs={"behavior":[(a.original,"video")],
        "appearance":[(a.skeleton,"video"),(a.contour,"image"),(a.luminance,"image")]}
    stages={}
    for view,paths in configs.items():
        prompt=(ROOT/"prompts"/f"{view}.txt").read_text(encoding="utf-8")
        info,parts=prepare(paths,prompt)
        stages[view]=(prompt,info,parts,make_schema(view))
    a.out.mkdir(parents=True,exist_ok=False)
    for view,(prompt,info,_,schema) in stages.items():
        (a.out/f"prompt_{view}.txt").write_text(prompt,encoding="utf-8")
        write_json(a.out/f"request_{view}.json",{"model":a.model,"input":info,"schema":schema,
                   "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest()})
    write_json(a.out/"run_status.json",{"state":"prepared","send":a.send,"method_calls":0})
    if not a.send:
        print("Dry run: two requests prepared, 0 API calls")
        return
    from google import genai
    client=genai.Client()
    outputs={};calls=0
    for view,(_,_,parts,schema) in stages.items():
        calls+=1
        write_json(a.out/"run_status.json",{"state":"request_in_progress","view":view,"method_calls":calls})
        start=time.monotonic()
        # Do not send prior interaction IDs or other observations.
        response=client.interactions.create(model=a.model,input=parts,
            response_format={"type":"text","mime_type":"application/json","schema":schema})
        elapsed=time.monotonic()-start
        raw=response.output_text
        if not isinstance(raw,str): raise RuntimeError("No output text; inspect status")
        (a.out/f"response_{view}.txt").write_text(raw,encoding="utf-8")
        usage=getattr(response,"usage",None)
        usage=usage.model_dump(mode="json") if hasattr(usage,"model_dump") else str(usage)
        write_json(a.out/f"usage_{view}.json",{"interaction_id":getattr(response,"id",None),"elapsed_sec":elapsed,"usage":usage})
        result=json.loads(raw);validate(result,view);outputs[view]=result
        write_json(a.out/f"{view}.json",result)
    write_json(a.out/"analysis.json",{**outputs,"sentence_ja":combine(outputs["behavior"],outputs["appearance"])})
    write_json(a.out/"run_status.json",{"state":"completed","method_calls":calls})
    print("Two validated VLM responses saved")
if __name__=="__main__": main()
