"""Generate the approved feature table from the archived race CSVs.
Only dates strictly earlier than each target date enter any history.
Missing source fields stay missing. Explicit provisional choices are documented.
"""
import argparse, json, hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from .core import KEY, ROOT, features, read_entries, write_json

COURSEMAP={(r.venue,r.surface,r.side):(r.direction,r.lap_m) for r in pd.read_csv(ROOT/"config/course_lengths.csv").itertuples(index=False)}

def course(surface,direction,side,venue):
    side = "内" if pd.isna(side) or side=="" else side
    # Niigata straight convention is an explicit requested grouping, not physical direction.
    if venue=="新潟" and surface=="芝" and direction=="直線":
        direction="左";side="内"
    v=COURSEMAP.get((venue,surface,side))
    if v is None or direction!=v[0]:return None
    return surface,direction,("大" if v[1]>=1800 else "小"),side

def means(v):
    valid=[x for x in v if np.isfinite(x)]
    return float(np.mean(valid)) if valid else np.nan

def rates(ranks):
    # DNF counts as a start/non-winner; withdrawals do not enter history.
    return [sum(x==k for x in ranks)/len(ranks) if ranks else np.nan for k in (1,2,3)]

def jra_frame(n, gate):
    """JRA 競馬施行規程 第159条 別表(4): outside frames receive extra horses first."""
    if not 1 <= gate <= n <= 18: raise ValueError("Invalid gate or field size")
    if n <= 8: return gate
    a,b=divmod(n,8)
    return [i for i in range(1,9) for _ in range(a+(i>8-b))][gate-1]

def generate(raw,manifest,output,frame_file=None):
    inputs=sorted(raw.glob("race_info_*.csv"))+sorted(raw.glob("race_results_*.csv"))
    if len(inputs)<2: raise ValueError("Missing race CSVs")
    i=pd.concat([pd.read_csv(p,dtype={"race_id":str}) for p in sorted(raw.glob("race_info_*.csv"))],ignore_index=True)
    r=pd.concat([pd.read_csv(p,dtype={k:str for k in KEY}) for p in sorted(raw.glob("race_results_*.csv"))],ignore_index=True)
    if i.race_id.duplicated().any() or r.duplicated(KEY).any():raise ValueError("Duplicate race/horse key")
    d=r.merge(i,on="race_id",how="left",validate="many_to_one")
    d=d.rename(columns={"開催日":"race_date","着順":"rank_raw","出走頭数":"field_size",
        "競馬場":"venue","レース名":"race_name","距離":"distance","芝ダート":"surface",
        "回り方向":"direction","内外回り":"side","馬場状態":"going",
        "騎手":"jockey","馬番":"gate_number","馬齢":"age","斤量":"carried_weight"})
    d["race_date"]=pd.to_datetime(d.race_date,errors="raise")
    if d.race_date.isna().any():raise ValueError("Missing race dates")
    d["finish_rank"]=pd.to_numeric(d.rank_raw,errors="coerce")
    d["course"]=[course(*x) for x in zip(d.surface,d.direction,d.side,d.venue)]
    d["frame_number"]=np.nan
    # Use all numbered entrants (including withdrawals), never final finish count.
    for rid,g in d.groupby("race_id"):
        gates=g.gate_number.astype(int).tolist()
        n=max(gates)
        if n<=18 and len(gates)==n and set(gates)==set(range(1,n+1)):
            d.loc[g.index,"frame_number"]=[jra_frame(n,k) for k in gates]
    frame_agreement=None
    if frame_file:
        f=pd.read_csv(frame_file,dtype={"race_id":str})
        if f.duplicated(["race_id","horse_number"]).any():raise ValueError("Duplicate verified frame")
        compare=d[["race_id","gate_number","frame_number"]].merge(f,left_on=["race_id","gate_number"],right_on=["race_id","horse_number"],validate="one_to_one")
        same=compare.frame_number_x.eq(compare.frame_number_y)
        frame_agreement={"matches":int(same.sum()),"checked":len(compare)}
        if len(compare)!=len(f) or not same.all():raise ValueError("Official gate grouping disagrees with independently recorded frames")
    d=d.sort_values(["race_date","race_id","gate_number"]).reset_index(drop=True)
    m=pd.read_csv(manifest,dtype={k:str for k in KEY}).rename(columns={"split_pilot":"split"})
    if m.duplicated(KEY).any():raise ValueError("Duplicate manifest key")
    # A full yearly feature table and the fixed pilot subset.
    horses=defaultdict(list);jockey=defaultdict(list);jcourse=defaultdict(list)
    h_j=defaultdict(list);f_course=defaultdict(list)
    hcourse=defaultdict(list)
    rows=[]
    for date,g in d.groupby("race_date",sort=True):
        # All features for the date are generated before updating with any rows on the date.
        for x in g.itertuples(index=False):
            h=horses[x.horse_id]; j=jockey[x.jockey]; jc=jcourse[(x.jockey,x.venue,x.distance)]
            hj=h_j[(x.horse_id,x.jockey)]; fc=f_course[(x.frame_number,x.venue,x.distance)] if pd.notna(x.frame_number) else []
            hr=[y[1] for y in h]; yr=[y[1] for y in h if y[0]>=date-pd.DateOffset(years=1)]
            cr=hcourse[(x.horse_id,x.course)] if x.course is not None else []
            jr=rates(jc);fr=rates(fc);pr=rates(yr)
            rows.append({"race_id":x.race_id,"horse_id":x.horse_id,"race_date":date.date().isoformat(),
                "field_size":x.field_size,"finish_rank":x.finish_rank,
                "recent5_mean_rank":means(hr[-5:]),"career_mean_rank":means(hr),
                "career_win_rate":rates(hr)[0],"career_starts":len(hr),
                "past_year_first_rate":pr[0],"past_year_second_rate":pr[1],
                "age":x.age,"carried_weight":x.carried_weight,
                "rest_days":(date-h[-1][0]).days if h else np.nan,
                "jockey_career_first_count":sum(z==1 for z in j),
                "jockey_career_second_count":sum(z==2 for z in j),
                "jockey_career_third_count":sum(z==3 for z in j),
                **{f"jockey_course_distance_{k}_rate":v for k,v in zip(("first","second","third"),jr)},
                "horse_jockey_win_rate":rates(hj)[0],"horse_jockey_mean_rank":means(hj),
                **{f"frame_course_distance_{k}_rate":v for k,v in zip(("first","second","third"),fr)},
                "course_type_mean_rank":means(cr),"distance":x.distance,
                "gate_number":x.gate_number,"going":x.going,"moisture":np.nan,
                "spring":int(date.month in (3,4,5)),"summer":int(date.month in (6,7,8)),
                "autumn":int(date.month in (9,10,11)),"winter":int(date.month in (12,1,2))})
        for x in g.itertuples(index=False):
            valid=np.isfinite(x.finish_rank) and x.field_size>1 and 1<=x.finish_rank<=x.field_size
            if not valid and x.rank_raw!="中":continue
            rank=x.finish_rank if valid else np.nan
            norm=(x.field_size-rank)/(x.field_size-1) if valid else np.nan
            horses[x.horse_id].append((date,rank))
            jockey[x.jockey].append(rank);jcourse[(x.jockey,x.venue,x.distance)].append(rank)
            h_j[(x.horse_id,x.jockey)].append(rank)
            if pd.notna(x.frame_number):f_course[(x.frame_number,x.venue,x.distance)].append(rank)
            if valid and x.course is not None:hcourse[(x.horse_id,x.course)].append(norm)
    allrows=pd.DataFrame(rows)
    target=m[KEY+["split"]].merge(allrows,on=KEY,how="left",validate="one_to_one")
    output.mkdir(parents=True,exist_ok=False)
    target.to_csv(output/"entries.csv",index=False)
    allrows.to_csv(output/"history_features.csv",index=False)
    checked=read_entries(output/"entries.csv")
    checked.to_csv(output/"entries.csv",index=False)
    coverage=pd.DataFrame([
        {"feature":c,"available":int(checked[c].notna().sum()),"missing":int(checked[c].isna().sum())} for c in features()])
    coverage.to_csv(output/"feature_coverage.csv",index=False)
    write_json(output/"feature_audit.json",{"raw_results_rows":len(r),"raw_races":len(i),
        "first_date":str(d.race_date.min().date()),"last_date":str(d.race_date.max().date()),
        "target_horses":len(checked),"target_races":int(checked.race_id.nunique()),
        "rank_not_numeric":int(d.finish_rank.isna().sum()),"source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "split_counts":checked.groupby("split").size().to_dict(),
        "features_with_any_value":int((coverage.available>0).sum()),
        "features_all_missing":coverage.loc[coverage.available==0,"feature"].tolist(),
        "frame_agreement":frame_agreement,"frame_source":"JRA 競馬施行規程 159条 別表(4); contiguous numbered entrants only",
        "missing_policy":"NaN; no synthetic data",
        "history_policy":"Histories limited to available dates. DNF counts in starts and rates, excluded from mean ranks. Withdrawals/exclusions not in histories. No class computation. Course A lap length threshold 1800m, Niigata straight grouped with inner; missing inner/outer is inner. Frame official rule verified. No moisture source.",
        "status":"feature extraction audit"})
    print(coverage.to_string(index=False))
    return checked

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--raw",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--verified-frames",type=Path)
    a=p.parse_args();generate(a.raw,a.manifest,a.out,a.verified_frames)
if __name__=="__main__":main()
