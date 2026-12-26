"""Chronological public-headcount first-arrival deadline diagnostic, no controller edits.
Archive room-count action labels are evaluator only. Build forecast from previous
completed public raw-headcount days and public opening clock, not room truth.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from datetime import datetime
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def first(x,mask):
 j=np.flatnonzero(mask);return int(x[j[0]]) if len(j) else None
def records(index):
 out=[]
 for r in json.loads(index.read_text())['records']:
    m=r['scenario'];assert m['split']=='train'
    p=index.parent/r['relative_npz'];assert sha(p)==r['data_sha256']
    with np.load(p,allow_pickle=False) as x:
      t=x['decision_time'].astype('datetime64[m]');assert np.all(np.diff(t)==np.timedelta64(5,'m'))
      day=t.astype('datetime64[D]');slot=((t-day)/np.timedelta64(1,'m')).astype(int)
      g=x['global_X'];names=x['global_feature_names'].tolist();j=names.index('headcount_raw')
      valid=x['global_valid'][:,j];head=g[:,j].astype(float);assert np.isfinite(head[valid]).all()
      sn=x['raw_schedule_now'];action_actual=x['count_action'].sum(axis=1)
      # Score on decisions with any action-aligned true occupants. Public
      # reading is used only after its timestamp, not for current forecast.
      for d in np.unique(day):
        sel=day==d
        if not (sel.sum()==288 and np.all(valid[sel])):continue
        dstr=str(d);dow=datetime.fromisoformat(dstr).weekday()
        pop=sn[sel];public=first(slot[sel],pop)
        seen=first(slot[sel],head[sel]>0)
        truth=first(slot[sel],action_actual[sel]>0)
        if public is None:continue
        out.append(dict(case=m['id'],climate=m['climate_group'],day=dstr,weekday=dow<5,public=public,observed=seen,truth=truth))
 return out

def empirical(rows,window,q):
 # For observed reading of interval ending t, the action governing preceding
 # interval may have been issued ten minutes earlier. Choose that deadline
 # prospectively and conservatively, without fitting it to hidden labels.
 hist=[r['observed']-r['public']-10 for r in rows[-window:] if r['observed'] is not None]
 if not hist:return None
 return int(np.floor(np.quantile(hist,q)/5)*5)

def summary(rows):
 if not rows:return None
 err=np.array([r['prediction']-r['truth'] for r in rows],float)
 return dict(n=len(rows),late=int(np.sum(err>0)),late_rate=float(np.mean(err>0)),mae_min=float(np.mean(np.abs(err))),median_slack_min=float(np.median(-err)),
  worst_late_min=float(max(0.,err.max())),mean_early_slack_min=float(np.mean(np.maximum(-err,0.))),within_15min=int(np.sum(np.abs(err)<=15)),within_30min=int(np.sum(np.abs(err)<=30)))
def main(index,out):
 rr=records(index);days=[r for r in rr if r['truth'] is not None]
 align=[r['observed']-r['truth'] for r in days if r['observed'] is not None]
 # All chronologically complete local days, never same-day target data.
 arms={}
 for name,w,q in [('min5',5,0.),('q10_5',5,.1),('median5',5,.5),('min10',10,0.),('q10_10',10,.1)]:
    result=[]
    for r in days:
      hist=[x for x in rr if x['case']==r['case'] and x['weekday']==r['weekday'] and x['day']<r['day']]
      if len(hist)<2:continue
      off=empirical(hist,w,q)
      if off is None:continue
      result.append(dict(**r,prediction=r['public']+off,history_days=len(hist)))
    base=[dict(x,prediction=x['public']-5) for x in result]
    arms[name]=dict(candidate=summary(result),native_public_schedule_minus5=summary(base),climates={cl:summary([r for r in result if r['climate']==cl]) for cl in sorted(set(r['climate'] for r in result))})
 # Optimistic cold-start cross-climate prior: historical offsets from other
 # cases only, and source days strictly earlier than target where available.
 x=[]
 for r in days:
    prev=[t for t in rr if t['case']==r['case'] and t['weekday']==r['weekday'] and t['day']<r['day']]
    if len(prev)>=2:continue
    bank=[t for t in rr if t['climate']!=r['climate'] and t['weekday']==r['weekday'] and t['day']<r['day'] and t['observed'] is not None]
    if not bank:continue
    off=empirical(bank,len(bank),.1)
    x.append(dict(**r,prediction=r['public']+off))
 delta=np.array([r['truth']-r['public'] for r in days])
 res=dict(scope='Known-FIT generated trajectories. Public headcount deadline only; no deployable model or controller gain.',index_sha256=sha(index),complete_public_schedule_days=len(rr),actual_arrival_days=len(days),no_arrival_days=len(rr)-len(days),public_observation_minus_action_aligned_first_arrival_min_hist={str(i):align.count(i) for i in sorted(set(align))},
   actual_arrival_minus_public_opening_min_quantiles={str(q):float(np.quantile(delta,q)) for q in (0,.05,.1,.25,.5,.75,.9,.95,1)},
   arms=arms,cold_start_other_climates_earlier_dates=dict(candidate=summary(x),public_schedule_minus5=summary([dict(r,prediction=r['public']-5) for r in x])))
 out.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.index,a.out)
