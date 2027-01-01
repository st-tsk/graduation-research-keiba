"""Use only prior dates; reproduce the denominator printed in Chung et al. (2024), p.245."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict

def prepare(raw):
    keys=['race_id','horse_id']
    r=pd.concat([pd.read_csv(p,dtype=dict.fromkeys(keys,str)) for p in sorted(raw.glob('race_results_*.csv'))],ignore_index=True)
    i=pd.concat([pd.read_csv(p,dtype={'race_id':str}) for p in sorted(raw.glob('race_info_*.csv'))],ignore_index=True)
    d=r.merge(i[['race_id','開催日','芝ダート','距離']],on='race_id',validate='many_to_one')
    d['date']=pd.to_datetime(d['開催日'])
    d['distance']=pd.to_numeric(d['距離'],errors='coerce')
    d=d[d['芝ダート'].isin(['芝','ダート'])].copy()
    d['rank']=pd.to_numeric(d['着順'],errors='coerce')
    t=d['タイム'].astype(str).str.extract(r'^(\d+):(\d+(?:\.\d+)?)$').astype(float)
    d['seconds']=60*t[0]+t[1]
    d.loc[~(d['rank'].notna() & d.seconds.gt(0) & t[1].lt(60)),'seconds']=np.nan
    last={}; stats=defaultdict(lambda:[0,0.,0.]); out=[]
    for date,g in d.sort_values('date').groupby('date',sort=True):
        for row in g[['race_id','horse_id','distance','seconds']].itertuples(index=False):
            prev=last.get(row.horse_id)
            reason=''; lag=np.nan; n=0; mu=np.nan; variance=np.nan; pdist=np.nan; sec=np.nan
            if prev is None: reason='no_prior_record_in_archive'
            else:
                pdist,sec=prev; n,total,sq=stats[pdist]
                if not np.isfinite(sec): reason='previous_start_time_missing'
                elif n<2: reason='distance_reference_insufficient'
                else:
                    mu=total/n; variance=(sq-total*total/n)/(n-1)
                    if variance<=0: reason='distance_reference_zero_variance'
                    else:lag=(sec-mu)/variance
            out.append([row.race_id,row.horse_id,lag,pdist,sec,n,mu,variance,reason])
        for hid,di,sec,rank,status in g[['horse_id','distance','seconds','rank','着順']].itertuples(index=False,name=None):
            # Non-starters do not replace prior starts. DNF does, with a missing time.
            if pd.notna(rank) or str(status)=='中':last[hid]=(di,sec)
            if np.isfinite(sec) and np.isfinite(di):
                s=stats[di];s[0]+=1;s[1]+=sec;s[2]+=sec*sec
    return pd.DataFrame(out,columns=keys+['previous_distance_standardized_time','previous_distance_m','previous_time_sec','distance_reference_n','distance_mean_sec','distance_sample_variance','exclusion_reason'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=prepare(a.raw);d.to_csv(a.out,index=False);print(d.exclusion_reason.value_counts().to_string())
