import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr,kendalltau
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupShuffleSplit
import lightgbm as lgb
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'a34'))
from compare_full_order import read,current_times,complete,regroup,lambdas,group_soft,calibrate,ndcg,rankgain,timegain,KEY
OUT=ROOT/'a500/results';OUT.mkdir(exist_ok=True)
project=ROOT/'gpu_handoff';raw=ROOT/'research_repo/private_data/raw'
d=read(project/'private_data/history_features.csv').merge(read(ROOT/'ranker_cpu/distance_time.csv'),on=KEY,how='left',validate='one_to_one').merge(current_times(raw),on=KEY,how='left',validate='one_to_one')
cols=pd.read_csv(project/'config/features.csv').column.tolist();nc=cols+['previous_distance_standardized_time']
d['race_date']=pd.to_datetime(d.race_date);d['going']=pd.Categorical(d.going,categories=['良','稍重','重','不良'])
for c in nc:
 if c!='going':d[c]=pd.to_numeric(d[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
d['eligible']=d.previous_distance_standardized_time.notna();d=complete(d)
prior=read(ROOT/'a20/results/horse_probs_20.csv');last=pd.to_datetime(prior.race_date).min()
pool=d[d.race_date<last].groupby('race_id').agg(date=('race_date','first'),eligible=('eligible','sum')).reset_index()
pool=pool[pool.eligible>=2].sort_values(['date','race_id']);ids=pool.tail(500).race_id.tolist();assert len(ids)==500
test=d[d.race_id.isin(ids)].copy();cutoff=test.race_date.min();hist=d[d.race_date<cutoff].copy()
assert not set(prior.race_id)&set(test.race_id)
trix,caix=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(hist,groups=hist.race_id))
htr=hist.iloc[trix];hca=hist.iloc[caix];tr=regroup(htr);ca=regroup(hca);te=test[test.eligible].sort_values(KEY).reset_index(drop=True)
assert not set(htr.race_id)&set(test.race_id) and not set(hca.race_id)&set(test.race_id)
settings=dict(random_state=42,n_estimators=100,n_jobs=4,verbosity=-1,device_type='cpu')
print('training',len(htr),len(tr),'test',len(test),len(te),'races',test.race_id.nunique(),'period',cutoff,test.race_date.max(),flush=True)
models={};conf={}
old=lgb.LGBMClassifier(objective='binary',**settings).fit(htr[cols],htr.finish_rank.eq(1).astype(int));s=old.predict_proba(te[cols])[:,1]
te['A1_score']=s;te['A1_prob']=s/te.assign(s=s).groupby('race_id').s.transform('sum').to_numpy();old.booster_.save_model(str(OUT/'A1.txt'))
# A2 uses same eligible training group as A3/A4 (common cohort).
m=lgb.LGBMRanker(objective='lambdarank',metric='ndcg',label_gain=[0,1],lambdarank_truncation_level=30,**settings)
m.fit(tr[nc],tr.finish_rank.eq(1).astype(int),group=tr.groupby('race_id',sort=False).size().tolist());models['A2']=m
for name,kind in [('A3','rank'),('A4','time')]:
 obj,npairs=lambdas(tr,kind)
 ds=lgb.Dataset(tr[nc],label=np.zeros(len(tr)))
 m=lgb.train({'objective':obj,'metric':'None','verbosity':-1,'num_threads':4,'device_type':'cpu','seed':42,'learning_rate':.1},ds,num_boost_round=100)
 models[name]=m;conf[name]={'pairs':npairs}
 print('trained',name,flush=True)
for name,m in models.items():
 b=calibrate(m,ca,nc);s=m.predict(te[nc]);te[name+'_score']=s;te[name+'_prob']=group_soft(te,s,b)
 conf.setdefault(name,{})['beta']=b
 (m.booster_ if name=='A2' else m).save_model(str(OUT/(name+'.txt')))
 assert np.allclose(te.groupby('race_id')[name+'_prob'].sum(),1)
 assert b>0
names=read(raw/'race_results_2026.csv')[KEY+['馬番','馬名']];ri=pd.read_csv(raw/'race_info_2026.csv',dtype={'race_id':str})[['race_id','競馬場','レース名']]
z=test[KEY+['race_date','finish_rank','field_size','eligible','current_time_z','time_sec']].merge(te[KEY+[c for c in te if c.startswith(('A1_','A2_','A3_','A4_'))]],on=KEY,how='left',validate='one_to_one').merge(names,on=KEY,how='left',validate='one_to_one').merge(ri,on='race_id',how='left',validate='many_to_one')
metrics=[];rows=[]
for name in ['A1','A2','A3','A4']:
 for rid,allg in z.groupby('race_id'):
  g=allg[allg.eligible].copy().reset_index(drop=True);p=g[name+'_prob'].to_numpy();s=g[name+'_score'].to_numpy();y=g.finish_rank.to_numpy();t=g.current_time_z.to_numpy();order=np.argsort(-s,kind='stable')
  win=allg.loc[allg.finish_rank.eq(1)].iloc[0];winok=bool(win.eligible)
  pred=np.empty(len(g),int);pred[order]=np.arange(1,len(g)+1)
  z.loc[g.merge(z.reset_index()[KEY+['index']],on=KEY,validate='one_to_one')['index'],name+'_rank']=pred
  rows.append({'model':name,'race_id':rid,'race_date':str(allg.race_date.iloc[0].date()),'course':allg['競馬場'].iloc[0],'race_name':allg['レース名'].iloc[0],'field_size':len(allg),'eligible':len(g),'winner_eligible':winok,'winner':win['馬名'],'pick':g.loc[order[0],'馬名'],'pick_prob':float(p[order[0]]),'pick_finish':int(y[order[0]]),'hit':int(y[order[0]]==1),'winner_prob':float(win[name+'_prob']) if winok else np.nan,'spearman':float(spearmanr(s,-y).statistic),'kendall':float(kendalltau(s,-y).statistic),'rank_ndcg':ndcg(rankgain(y),order),'time_ndcg':ndcg(timegain(t),order) if np.isfinite(t).all() else np.nan,'top3_overlap':int((y[order[:3]]<=3).sum()),'top3_exact':int(len(g)>=3 and (y[order[:3]]<=3).all()),'random_hit':1/len(g) if winok else 0})
 r=pd.DataFrame([v for v in rows if v['model']==name]);v=z[z.eligible & z.race_id.isin(r.loc[r.winner_eligible,'race_id'])];p=v[name+'_prob'].to_numpy();y=v.finish_rank.eq(1).to_numpy(float)
 metrics.append({'model':name,'races':len(r),'hits':int(r.hit.sum()),'accuracy':float(r.hit.mean()),'brier':float(np.mean((p-y)**2)),'winner_logloss':float(-np.log(np.clip(r.winner_prob.dropna(),1e-15,1)).mean()),'winner_eligible_races':int(r.winner_eligible.sum()),'time_ndcg_races':int(r.time_ndcg.notna().sum()),**{c:float(r[c].mean()) for c in ['spearman','kendall','rank_ndcg','time_ndcg','top3_overlap','top3_exact','random_hit']}})
z.to_csv(OUT/'horse_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(rows).to_csv(OUT/'race_predictions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
audit={'period_start':str(cutoff.date()),'period_end':str(test.race_date.max().date()),'history_end':str(hist.race_date.max().date()),'races':500,'horses':len(test),'eligible_horses':len(te),'winner_excluded_races':int(pd.DataFrame(rows).query("model=='A1'").winner_eligible.eq(False).sum()),'old_train_horses':len(htr),'rank_train_horses':len(tr),'rank_train_races':tr.race_id.nunique(),'cal_horses':len(ca),'cal_races':ca.race_id.nunique(),'models':conf,'selection':'latest 500 complete races with >=2 measurable horses before previous test date; no winner eligibility filtering for evaluation','notes':'A3/A4 custom nonnegative NDCG gain, not exact original paper. Probability metrics conditional on winner eligible; hit rate all 500.'}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2));print(pd.DataFrame(metrics).to_string(index=False));print(json.dumps(audit,ensure_ascii=False),flush=True)
