"""Frozen CAL-only matched coverage and zero-net change diagnosis. No fitting."""
import argparse,json
from pathlib import Path
import numpy as np
import train_occupancy_v72 as T
import train_temporal_v72 as TT
import train_filter_v72 as TF
from occupancy_model_v72_filter import LearnedStateFilter,filter_predict
MODELS={'static':'d142f523a3d0d083a1399533acc426abb56fe670a12578318b43bebf993e76e9','temporal':'e1263bdb13b7d08d149bb30cc203d6da8fb70a8dd63e09bd93963c1c76531854','filter':'e377df4debf9ffdeea12afe04df774ec3b6faa27d9febbedcffda0e167621ef9'}

def rank(z,mask,k):
 c=np.zeros(mask.shape,bool);n=int(mask.sum());
 if not 0<k<=n:return c,False
 q=z[mask];ix=np.lexsort((np.random.default_rng(731221).random(n),-q));f=np.zeros(n,bool);f[ix[:k]]=True;c[mask]=f;return c,True

def run_filter(model,e,strength):
 b=LearnedStateFilter({**model,'likelihood_strength':strength});pn=[];pa=[];pj=[];mu=[];fu=[];ok=[];lag=[]
 for x,s,c,N,v in zip(e['events'],e['event_supported'],e['context'],e['total'],e['supported']):
  q=b.step_prepared(x,s,c,N,v);assert q is not None;pn.append(q['p0_raw']);pa.append(q['p_action_raw']);pj.append(q['p_joint_raw']);mu.append(q['count_now']);fu.append(q['count_action']);ok.append(q['conditioning_supported']);lag.append(b.p_lag@np.arange(b.p_lag.shape[1]))
 return dict(now=np.asarray(pn),action=np.asarray(pa),joint=np.asarray(pj),expected_now=np.asarray(mu),expected_action=np.asarray(fu),supported=np.asarray(ok),lag_estimate=np.asarray(lag),score=np.minimum(np.minimum(pn,pa),pj))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--static',type=Path,required=True);p.add_argument('--temporal',type=Path,required=True);p.add_argument('--filter',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists();M={k:T.read(getattr(a,k)) for k in MODELS};assert all(T.sha(getattr(a,k))==h for k,h in MODELS.items());_,plans=T.approved_plans(a.manifest);results=[]
 for plan in plans:
  e=TF.prep(a.data_root,plan);ec=T.load_cache(a.cache/plan['id']);assert ec['plan']==plan;z=e['now'];total=e['total'];future=e['action'];joint=np.where((z==0)&(future==0),0.,1.);delta=np.diff(z,axis=0);zerochange=np.zeros(len(z),bool);zerochange[1:]=(np.diff(total)==0)&np.any(delta!=0,axis=1);lag_event=np.r_[False,zerochange[:-1]];nonzero=(np.diff(total)!=0)&np.any(delta!=0,axis=1)
  scope=np.broadcast_to(e['service'][:,None],z.shape);nonempty=np.broadcast_to(total[:,None]>0,z.shape);scope_masks={'service':scope,'nonempty':nonempty,'zero_net_event_same_tick':np.broadcast_to(zerochange[:,None],z.shape),'zero_net_event_lagged_observed':np.broadcast_to(lag_event[:,None],z.shape)};q={'id':plan['id'],'zero_net_change_ticks':int(zerochange.sum()),'zero_net_changed_room_ticks':int(np.sum((delta!=0)&zerochange[1:,None])),'nonzero_aggregate_change_ticks':int(nonzero.sum()),'observed_lagged_change_ticks':int(lag_event.sum()),'models':{}}
  st=T.calibrated_predictions(M['static'],ec);tp={k:np.asarray(v,np.float32) for k,v in M['temporal']['params'].items()};r=TT.infer_raw(tp,ec,np.asarray(M['temporal']['mean'],np.float32),np.asarray(M['temporal']['std'],np.float32));tr=TT.predictions(M['temporal'],ec,r,M['temporal']['admission_score_mode'],M['temporal']['admission_threshold']);f0=run_filter(M['filter'],e,0.);f1=run_filter(M['filter'],e,M['filter']['likelihood_strength']);f1cal=TF.predictions(M['filter'],e,{'pn':f1['now'],'pa':f1['action'],'pj':f1['joint'],'mu':f1['expected_now'],'fu':f1['expected_action'],'supported':f1['supported']},M['filter']['admission_score_mode'],M['filter']['admission_threshold']);models={'static_calibrated':st,'temporal_calibrated':tr,'filter_strength0_raw':f0,'filter_strength1_raw':f1,'filter_strength1_calibrated':{**f1,**f1cal}}
  for name,x in models.items():
   entry={}
   for mn,mask in scope_masks.items():
    n=int(mask.sum());entry[mn]={'room_ticks':n,'now_MAE':float(np.abs(x['expected_now'][mask]-z[mask]).mean()) if n else None,'action_MAE':float(np.abs(x['expected_action'][mask]-future[mask]).mean()) if n else None,'joint_AP':T.probability_metrics(x['joint'],joint==0,mask)['AP'],'joint_Brier':T.probability_metrics(x['joint'],joint==0,mask)['brier'],'rank':{}}
    for key,budget in [('native',int((e['native']&mask).sum())),('5pct',int(n*.05)),('10pct',int(n*.10)),('25pct',int(n*.25))]:
     call,ok=rank(x['score'],mask,budget);entry[mn]['rank'][key]={'available':ok,'budget':budget,'joint':T.binary_metrics(call,joint,mask),'action':T.binary_metrics(call,future,mask)}
   if 'lag_estimate' in x:
    # Model revises count at t−1 using current observed evidence. Compare only
    # those lagged ticks after a true zero-net local transition; labels offline.
    lt=np.flatnonzero(lag_event);err=x['lag_estimate'][lt]-z[lt-1] if len(lt) else np.empty((0,z.shape[1]));entry['lagged_zero_net_revision']={'ticks':int(len(lt)),'roomticks':int(err.size),'MAE_prev_count':float(np.abs(err).mean()) if err.size else None}
   q['models'][name]=entry
  # Rare high-confidence false explanation, no case/room time labels exported.
  score=f1cal['score'];bad=scope&(joint>0);mx=float(score[bad].max()) if bad.any() else None;hi=bad&(score>=M['filter']['admission_threshold']-1e-12);q['near_frozen_threshold_false_diagnostic']={'max_false_score':mx,'count':int(hi.sum()),'already_occupied_now':int((hi&(z>0)).sum()),'new_action_arrival_now_empty':int((hi&(z==0)&(future>0)).sum())};results.append(q);print(plan['id'],'diagnostic complete',flush=True)
 T.write(a.out,{'scope':'Initial reference CAL only; strength0 transition persistence comparison, matched rank diagnostic, no refit/threshold edits or acceptance access','model_hashes':MODELS,'rows':results});print('diagnosis sha',T.sha(a.out))
if __name__=='__main__':main()
