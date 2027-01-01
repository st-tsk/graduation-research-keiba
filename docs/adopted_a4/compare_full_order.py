"""Compare full-order and continuous-time weighted LambdaMART on the same 20 races."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax,expit
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr,kendalltau
from sklearn.model_selection import GroupShuffleSplit
import lightgbm as lgb
KEY=['race_id','horse_id']
def read(p):return pd.read_csv(p,dtype=dict.fromkeys(KEY,str))
def current_times(raw):
    rs=pd.concat([read(p) for p in sorted(raw.glob('race_results_*.csv'))],ignore_index=True)
    ri=pd.concat([read(p) for p in sorted(raw.glob('race_info_*.csv'))],ignore_index=True)
    d=rs.merge(ri[['race_id','開催日','距離','芝ダート']],on='race_id',validate='many_to_one')
    d=d[d['芝ダート'].isin(['芝','ダート'])].copy()
    d['date']=pd.to_datetime(d['開催日']);d['dist']=pd.to_numeric(d['距離'],errors='coerce')
    t=d['タイム'].astype(str).str.extract(r'^(\d+):(\d+(?:\.\d+)?)$').astype(float)
    d['time_sec']=60*t[0]+t[1]
    d.loc[~(pd.to_numeric(d['着順'],errors='coerce').notna() & d.time_sec.gt(0) & t[1].lt(60)),'time_sec']=np.nan
    v=d.loc[d.time_sec.notna()&d.dist.notna(),['date','dist','time_sec']].copy()
    v['sq']=v.time_sec**2
    agg=v.groupby(['dist','date']).agg(n=('time_sec','size'),s=('time_sec','sum'),ss=('sq','sum')).reset_index().sort_values(['dist','date'])
    for c in ['n','s','ss']:agg[c]=agg.groupby('dist')[c].cumsum()-agg[c]
    agg['mean']=agg.s/agg.n
    agg['var']=(agg.ss-agg.s**2/agg.n)/(agg.n-1)
    d=d.merge(agg[['dist','date','mean','var','n']],on=['dist','date'],how='left',validate='many_to_one')
    d['current_time_z']=(d.time_sec-d['mean'])/d['var']
    d.loc[~(d.n.ge(2)&d['var'].gt(0)),'current_time_z']=np.nan
    return d[KEY+['time_sec','current_time_z','mean','var','n']]
def complete(d):
    ids=[r for r,g in d.groupby('race_id') if len(g)>=3 and g.field_size.eq(len(g)).all() and set(g.finish_rank)==set(range(1,len(g)+1))]
    return d[d.race_id.isin(ids)].copy()
def regroup(d):
    d=d[d.eligible].copy()
    ids=[r for r,g in d.groupby('race_id') if len(g)>=2 and g.finish_rank.eq(1).sum()==1 and g.current_time_z.notna().all()]
    return d[d.race_id.isin(ids)].sort_values(KEY).reset_index(drop=True)
def timegain(z):
    # Monotonic shift of the paper's 2**(-z)-1, keeping gains nonnegative.
    # offset by the worst horse; stable computation, same within-race ratio of differences.
    z=np.asarray(z,float); a=np.exp2(-np.clip(z-z.min(),0,100));return a-a.min()
def rankgain(y):
    return np.max(y)-np.asarray(y,float)
def lambdas(df,gainkind):
    n=len(df); gid=np.empty(n,int); offsets=np.empty(n,int); gain=np.empty(n); left=[];right=[];scale=[]
    for j,ix in enumerate(df.groupby('race_id',sort=False).indices.values()):
        g=rankgain(df.finish_rank.to_numpy()[ix]) if gainkind=='rank' else timegain(df.current_time_z.to_numpy()[ix])
        gid[ix]=j;offsets[ix]=ix[0];gain[ix]=g
        disc=1/np.log2(np.arange(len(ix))+2)
        ideal=np.sort(g)[::-1]@disc
        if ideal<=1e-15:continue
        a,b=np.triu_indices(len(ix),1); ai,bi=ix[a],ix[b]
        delta=g[a]-g[b];keep=np.abs(delta)>1e-14
        ai,bi,delta=ai[keep],bi[keep],delta[keep]
        left.append(np.where(delta>0,ai,bi));right.append(np.where(delta>0,bi,ai));scale.append(np.abs(delta)/ideal)
    i=np.concatenate(left);j=np.concatenate(right); w=np.concatenate(scale)
    def objective(score,data):
        order=np.lexsort((np.arange(n),-score,gid)); pos=np.empty(n,int);pos[order]=np.arange(n)-offsets[order]
        discount=1/np.log2(pos+2)
        weight=w*np.abs(discount[i]-discount[j])
        p=expit(score[j]-score[i])
        v=weight*p; h=v*(1-p)
        grad=np.bincount(j,v,minlength=n)-np.bincount(i,v,minlength=n)
        hess=np.bincount(i,h,minlength=n)+np.bincount(j,h,minlength=n)
        return grad,np.maximum(hess,1e-12)
    return objective,len(i)
def group_soft(d,s,b):
    p=np.empty(len(d))
    for ix in d.groupby('race_id',sort=False).indices.values():p[ix]=softmax(b*s[ix])
    return p
def calibrate(model,ca,cols):
    s=model.predict(ca[cols]); y=ca.finish_rank.eq(1).to_numpy()
    def f(b):return -np.log(np.clip(group_soft(ca,s,b)[y],1e-15,1)).mean()
    opt=minimize_scalar(f,bounds=(0,20),method='bounded')
    return min([0.,20.,float(opt.x)],key=f)
def ndcg(g,order):
    disc=1/np.log2(np.arange(len(g))+2); ideal=np.sort(g)[::-1]@disc
    return float(g[order]@disc/ideal) if ideal>1e-15 else np.nan
def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--distance',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=read(a.project/'private_data/history_features.csv').merge(read(a.distance),on=KEY,how='left',validate='one_to_one').merge(current_times(a.raw),on=KEY,how='left',validate='one_to_one')
    cols=pd.read_csv(a.project/'config/features.csv').column.tolist()+['previous_distance_standardized_time']
    d['race_date']=pd.to_datetime(d.race_date);d['going']=pd.Categorical(d.going,categories=['良','稍重','重','不良'])
    for c in cols:
        if c!='going':d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    d['eligible']=d.previous_distance_standardized_time.notna()
    d=complete(d); old=read(a.previous); test=d[d.race_id.isin(old.race_id)].copy()
    assert len(test)==len(old) and len(set(test.race_id))==20
    cutoff=test.race_date.min(); hist=d[d.race_date<cutoff].copy()
    # Exactly the old split before adding current-time target availability filter.
    trix,caix=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(hist,groups=hist.race_id))
    tr=regroup(hist.iloc[trix]);ca=regroup(hist.iloc[caix])
    te=test[test.eligible].sort_values(KEY).reset_index(drop=True)
    assert len(te)==273 and te.current_time_z.notna().all()
    assert not set(tr.race_id)&set(te.race_id)
    assert not set(ca.race_id)&set(te.race_id)
    assert not set(tr.race_id)&set(ca.race_id)
    assert set(cols).isdisjoint({'finish_rank','current_time_z','time_sec','mean','var','n'})
    print('train',len(tr),tr.race_id.nunique(),'cal',len(ca),ca.race_id.nunique(),'test',len(te),flush=True)
    z=old.merge(te[KEY+['time_sec','current_time_z']],on=KEY,how='left',validate='one_to_one')
    assert z.loc[z.eligible,'current_time_z'].notna().all()
    conf=[]
    for name,kind in [('A3','rank'),('A4','time')]:
        obj,npairs=lambdas(tr,kind)
        # Custom LambdaMART for both so only the relevance/gain differs.
        ds=lgb.Dataset(tr[cols],label=np.zeros(len(tr)))
        model=lgb.train({'objective':obj,'metric':'None','verbosity':-1,'num_threads':4,'device_type':'cpu','seed':42,'learning_rate':.1},ds,num_boost_round=100)
        beta=calibrate(model,ca,cols)
        s=model.predict(te[cols]); assert np.isfinite(s).all()
        te[name+'_score']=s;te[name+'_prob']=group_soft(te,s,beta)
        assert np.allclose(te.groupby('race_id')[name+'_prob'].sum(),1)
        z=z.merge(te[KEY+[name+'_score',name+'_prob']],on=KEY,how='left',validate='one_to_one')
        model.save_model(str(a.out/(name+'.txt')))
        conf.append({'model':name,'num_train_pairs':npairs,'beta':beta,'trees':model.num_trees()})
        print(conf[-1],flush=True)
    models={'A1':'old_prob','A2':'new_prob','A3':'A3_prob','A4':'A4_prob'}
    metrics=[];rows=[];rankrows=[]
    for name,probcol in models.items():
        per=[]
        for rid,g in z[z.eligible].groupby('race_id'):
            g=g.reset_index(drop=True);p=g[probcol].to_numpy();y=g.finish_rank.to_numpy();t=g.current_time_z.to_numpy()
            # Evaluate actual ranking using score before probability conversion if available.
            sc=g[('new_score' if name=='A2' else name+'_score')].to_numpy() if name!='A1' else p
            order=np.argsort(-sc,kind='stable'); pr=np.empty(len(g),int);pr[order]=np.arange(1,len(g)+1)
            win=int(y[order[0]]==1);winner=np.flatnonzero(y==1)[0]
            real_order=np.argsort(y,kind='stable'); actual_top=set(real_order[:3]);pred_top=set(order[:3])
            r={'race_id':rid,'model':name,'hit':win,'winner':g.loc[winner,'馬名'],'pick':g.loc[order[0],'馬名'],'pick_prob':float(p[order[0]]),'pick_finish':int(y[order[0]]),'winner_prob':float(p[winner]),'spearman':float(spearmanr(sc,-y).statistic),'kendall':float(kendalltau(sc,-y).statistic),'rank_ndcg':ndcg(rankgain(y),order),'time_ndcg':ndcg(timegain(t),order),'top3_overlap':len(actual_top&pred_top),'top3_exact':int(actual_top==pred_top)}
            per.append(r);rows.append(r)
            for i,row in g.iterrows():rankrows.append({'race_id':rid,'horse_id':row.horse_id,'model':name,'predicted_rank':int(pr[i])})
        r=pd.DataFrame(per); v=z[z.eligible];p=v[probcol].to_numpy();y=v.finish_rank.eq(1).to_numpy(float)
        metrics.append({'model':name,'races':len(r),'hits':int(r.hit.sum()),'accuracy':float(r.hit.mean()),'brier':float(np.mean((p-y)**2)),'winner_logloss':float(-np.log(np.clip(r.winner_prob,1e-15,1)).mean()),**{c:float(r[c].mean()) for c in ['spearman','kendall','rank_ndcg','time_ndcg','top3_overlap','top3_exact']}})
    ranks=pd.DataFrame(rankrows).pivot(index=KEY,columns='model',values='predicted_rank').add_suffix('_rank').reset_index()
    z=z.merge(ranks,on=KEY,how='left',validate='one_to_one')
    z.to_csv(a.out/'horse_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(a.out/'race_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(metrics).to_csv(a.out/'metrics.csv',index=False,encoding='utf-8-sig')
    audit={'train_horses':len(tr),'train_races':tr.race_id.nunique(),'cal_horses':len(ca),'cal_races':ca.race_id.nunique(),'test_horses':len(te),'test_races':20,'date':str(cutoff.date()),'config':conf,'time_gain':'2**(-(z-z_min)) minus race minimum; nonnegative shifted version of paper gain','rank_gain':'max finishing rank - finishing rank','warning':'Custom continuous-gain LambdaMART variant, not exact original implementation. Same previously evaluated test set; no model selection based on this set for confirmatory claims.'}
    (a.out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    print(pd.DataFrame(metrics).to_string(index=False));print(json.dumps(audit,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
