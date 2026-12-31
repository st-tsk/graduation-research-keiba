"""Resume the original GPU artifacts and run two independently prompted VLM calls.
No API call without explicit --send and rights confirmation. No automatic retry of
ambiguous API calls. Original MP4s are downloaded one at a time, hash-verified and removed.
"""
import argparse, hashlib, importlib.util, json, os, sys, tempfile, time
from pathlib import Path
import pandas as pd
from .core import ROOT, KEY, write_json
from .gemini import prepare, make_schema
from .vlm import validate, combine

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def save_view_response(raw,view,out):
    """Canonicalize only known view label aliases; retain the original API response."""
    x=json.loads(raw)
    original=x.get("view") if isinstance(x,dict) else None
    aliases={"behavior":"paddock_behavior","appearance":"paddock_appearance"}
    repaired=(view in aliases and original==aliases[view]) or (view=="behavior" and original=="歩行中")
    if repaired:
        x={**x,"view":view}
    validate(x,view)
    if repaired:
        write_json(out/f"format_repair_{view}.json",{"field":"view","original":original,"canonical":view})
    write_json(out/f"{view}.json",x)
    return x

def run_view(client,model,view,paths,out,ledger,max_calls,rpm,send,missing=()):
    prompt=(ROOT/"prompts"/f"{view}.txt").read_text(encoding="utf-8")
    if missing:
        prompt+="\n今回の観察上の制約: "+", ".join(missing)+"。厳密な通過イベントは確認不能として記録し、提供された資料のみで判断する。"
    info,parts=prepare(paths,prompt)
    req={"model":model,"input":info,"prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"missing":list(missing)}
    path=out/f"request_{view}.json";done=out/f"{view}.json";pending=out/f"reserved_{view}.json"
    if done.exists():
        if json.loads(path.read_text())!=req:raise ValueError("Cached response provenance mismatch")
        x=json.loads(done.read_text());validate(x,view);return x
    if path.exists() and json.loads(path.read_text())!=req:raise ValueError("Prepared request differs from existing request")
    write_json(path,req);(out/f"prompt_{view}.txt").write_text(prompt,encoding="utf-8")
    if not send:return None
    if pending.exists():
        saved=out/f"response_{view}.txt"
        record=json.loads(pending.read_text())
        if (not saved.is_file() or record not in ledger["attempts"]
                or record.get("key")!=out.parent.name+"/"+out.name or record.get("view")!=view):
            raise RuntimeError("Previous request reserved without recoverable response; inspect, do not retry automatically")
        return save_view_response(saved.read_text(encoding="utf-8"),view,out)
    if len(ledger["attempts"])>=max_calls:raise RuntimeError("Study API reservation cap reached")
    if ledger["attempts"]:
        wait=max(0,60/rpm-(time.time()-ledger["attempts"][-1]["epoch"]))
        time.sleep(wait)
    record={"key":out.parent.name+"/"+out.name,"view":view,"epoch":time.time()}
    ledger["attempts"].append(record);write_json(ledger["path"],{"attempts":ledger["attempts"]})
    write_json(pending,record)
    start=time.monotonic()
    response=client.interactions.create(model=model,input=parts,response_format={"type":"text","mime_type":"application/json","schema":make_schema(view)})
    raw=response.output_text
    if not isinstance(raw,str):raise RuntimeError("Missing response text")
    (out/f"response_{view}.txt").write_text(raw,encoding="utf-8")
    usage=getattr(response,"usage",None)
    write_json(out/f"usage_{view}.json",{"elapsed_sec":time.monotonic()-start,"interaction_id":getattr(response,"id",None),"usage":usage.model_dump(mode="json") if hasattr(usage,"model_dump") else str(usage)})
    return save_view_response(raw,view,out)

def module_at(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    sys.path.insert(0,str(path.parent));spec.loader.exec_module(mod);return mod

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","comments","legacy","old-results","fixed-results","study"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--token",type=Path);p.add_argument("--credentials",type=Path)
    p.add_argument("--prepared-vision",type=Path,help="Use separately prepared complete three-modality outputs")
    p.add_argument("--model",required=True);p.add_argument("--limit",type=int)
    p.add_argument("--rpm",type=int,default=5);p.add_argument("--max-calls",type=int,default=470)
    p.add_argument("--closest-pose-fallback",action="store_true",help="Use closest observed frame when common pose extraction failed")
    p.add_argument("--send",action="store_true");p.add_argument("--confirm-free-and-rights",action="store_true")
    p.add_argument("--inspect-only",action="store_true",help="Inspect existing data, no auth or downloads")
    a=p.parse_args()
    if a.rpm<1 or a.max_calls<1: p.error("positive API limits required")
    if a.send and (not a.confirm_free_and_rights or a.inspect_only):p.error("Confirm external-send rights and free quota before requesting")
    if a.send and not(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):p.error("Configure key locally, not in chat")
    m=pd.read_csv(a.manifest,dtype={k:str for k in KEY})
    c=pd.read_csv(a.comments,dtype={k:str for k in KEY})
    if "expert_comment" not in c:c["expert_comment"]=""
    d=m.merge(c[KEY+["expert_comment"]],on=KEY,how="left",validate="one_to_one")
    a.study.mkdir(parents=True,exist_ok=True)
    ledgerpath=a.study/"api_ledger.json"
    ledger={"path":ledgerpath,"attempts":json.loads(ledgerpath.read_text())["attempts"] if ledgerpath.exists() else []}
    inspection=[]
    for x in d.itertuples(index=False):
        old=a.old_results/x.race_id/x.horse_id
        fixed=(a.prepared_vision or a.fixed_results)/x.race_id/x.horse_id
        inspection.append({"race_id":x.race_id,"horse_id":x.horse_id,"Gplus":(old/"Gplus_coordinates.npz").is_file(),
            "fixed35":(fixed/"Fixed35_markers.mp4").is_file(),
            "contour":((fixed if a.prepared_vision else old)/"phase/selected/outline.png").is_file(),
            "luminance":((fixed if a.prepared_vision else old)/"luminance/local_relative_luminance.png").is_file()})
    audit=pd.DataFrame(inspection);audit.to_csv(a.study/"vision_audit.csv",index=False)
    print(audit[["Gplus","fixed35","contour","luminance"]].sum().to_dict(),flush=True)
    if a.inspect_only:return
    if not a.token or not a.token.is_file():p.error("Existing read-only Drive token required")
    drive=module_at("legacy_drive",a.legacy/"paddock_gpu_pipeline/batch_drive.py")
    marker=module_at("legacy_marker",a.legacy/"marker_v3_package/marker_v3.py")
    service=drive.authenticate(a.credentials or a.legacy/"credentials.json",a.token)
    # Recover the authorized folder ID from the original pipeline config.
    import re
    root_id=re.search(r"folders/([A-Za-z0-9_-]+)",drive.DEFAULT_URL).group(1)
    folders=drive.race_folders(service,root_id)
    client=None
    if a.send:
        from google import genai
        client=genai.Client()
    count=0
    for row in d.to_dict("records"):
        rid,hid=row["race_id"],row["horse_id"];old=a.old_results/rid/hid;fixed=(a.prepared_vision or a.fixed_results)/rid/hid;out=a.study/"vlm"/rid/hid
        if (out/"analysis.json").is_file():continue
        if a.limit is not None and count>=a.limit:break
        if not(old/"Gplus_coordinates.npz").is_file():raise FileNotFoundError(f"Missing original G+ output {rid}/{hid}: rerun existing extraction")
        # Original code preserves fixed count, observed/predicted masks and hash provenance.
        if a.prepared_vision:
            q=json.loads((fixed/"vision_status.json").read_text())
            if not q["complete"]:raise ValueError("Prepared visual data incomplete")
        elif not fixed.exists():marker.process(old,fixed)
        stat=json.loads((fixed/"status.json").read_text())
        meta=json.loads((old/"source.json").read_text())
        if stat["marker_count"]!=35 or stat["old_coordinates_sha256"]!=sha(old/"Gplus_coordinates.npz") or stat["source_sha256"]!=meta["sha256"]:
            raise ValueError("Fixed35 provenance mismatch")
        sk=fixed/"Fixed35_markers.mp4"
        out.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="paddock_source_") as tmp:
            source=Path(tmp)/"original.mp4"
            metadata=drive.metadata(service,row["drive_file_id"]);drive.check_video(row,metadata,folders)
            drive.download(service,row,metadata,source)
            if sha(source)!=meta["sha256"]:raise ValueError("Original video differs from previous tracking")
            visual=fixed if a.prepared_vision else old;fallback=bool(a.prepared_vision and q["selection"]!="common_pose_reused")
            if not all((visual/p).is_file() for p in ("phase/selected/outline.png","luminance/local_relative_luminance.png")):
                if a.prepared_vision or not a.closest_pose_fallback:raise RuntimeError(f"{rid}/{hid}: common pose missing; use approved closest-pose fallback")
                from .closest_phase import extract
                visual=a.study/"closest_pose"/rid/hid
                extract(a.legacy,source,old,visual)
                fallback=True
            paths=[(sk,"video"),(visual/"phase/selected/outline.png","image"),(visual/"luminance/local_relative_luminance.png","image")]
            b=run_view(client,a.model,"behavior",[(source,"video")],out,ledger,a.max_calls,a.rpm,a.send)
            v=run_view(client,a.model,"appearance",paths,out,ledger,a.max_calls,a.rpm,a.send,
                       ("共通姿勢の厳密な通過イベントは未確認（選択した実測フレームの輪郭・輝度を提供）",) if fallback else ())
            if b is not None and v is not None:
                write_json(out/"analysis.json",{"behavior":b,"appearance":v,"sentence_ja":combine(b,v),"closest_pose_fallback":fallback})
        count+=1;print(json.dumps({"key":rid+"/"+hid,"prepared_or_completed":count,"api_reserved":len(ledger["attempts"]),"send":a.send}),flush=True)
    results=[]
    for row in d.to_dict("records"):
        out=a.study/"vlm"/row["race_id"]/row["horse_id"]/"analysis.json"
        if out.is_file():
            x=json.loads(out.read_text());results.append({**{k:row[k] for k in KEY},"sentence_ja":x["sentence_ja"],"expert_comment":row["expert_comment"]})
    pd.DataFrame(results,columns=KEY+["sentence_ja","expert_comment"]).to_csv(a.study/"texts.csv",index=False)
    print(json.dumps({"completed":len(results),"expected":len(d),"reserved":len(ledger["attempts"])}),flush=True)
if __name__=="__main__":main()
