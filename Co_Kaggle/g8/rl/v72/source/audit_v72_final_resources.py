"""Causal public-headcount-only computational envelope audit, no room labels/model fit.

Reads only pinned FIT/CAL NPZ public G, validity and raw schedule. This bounds
shape-based allocation/work support; actual conditioning may additionally fail,
and timing measured separately on synthetic profiles is not a thermal result.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import train_v72_final as D
from occupancy_model_v72_final import resource_envelope,FINAL_RESOURCE_LIMITS
from occupancy_model_v72 import v72_valid_total,v72_schedule_pair
from spec import GLOBAL_FEATURES

def quant(a):
 return {str(k):float(np.percentile(a,k)) for k in (0,25,50,75,90,95,99,100)} if a else {}

def episode(root,p,pin):
 d=Path(root)/'episodes'/p['id'];D.T.ensure(D.T.sha(d/'data.npz')==pin['data_sha256'] and D.T.sha(d/'receipt.json')==pin['receipt_sha256'],'audit data receipt mismatch')
 with np.load(d/'data.npz',allow_pickle=False) as z:
  # Only publicly observed fields and masks. No true occupancy labels,
  # room feature values, native vacancy, rewards, or storage diagnostics read.
  G=z['global_X'];V=z['global_valid'];S=z['raw_schedule'];names=tuple(z['global_feature_names'].tolist())
 D.T.ensure(names==tuple(GLOBAL_FEATURES) and G.shape==(p['steps'],18) and V.shape==G.shape and S.shape==(p['steps'],2),'wrong public metadata')
 i={k:GLOBAL_FEATURES.index(k) for k in ('headcount_gateway','clock_hour','weekday')};m=SimpleNamespace(prev_total=None,older_total=None);n_good=0;good_nonempty=0;total_nonempty=0;reasons={};bytes_=[];work=[];ns=[];good_bytes=[];good_work=[]
 for g,v,s in zip(G,V,S):
  N=float(g[i['headcount_gateway']]);ns.append(N);valid=v72_valid_total(N) and bool(v[i['headcount_gateway']]) and v72_schedule_pair(s) is not None and np.isfinite(g[i['clock_hour']]) and np.isfinite(g[i['weekday']]);total_nonempty+=int(valid and N>0)
  if valid:
   ok,res=resource_envelope(m,p['num_rooms'],N)
   if res['estimated_peak_working_bytes'] is not None:bytes_.append(res['estimated_peak_working_bytes']);work.append(res['estimated_signed_conditioning_work'])
  else:ok=False;res={'reason':'invalid_public_observation'}
  reasons[res['reason']]=reasons.get(res['reason'],0)+1
  if ok:
   n_good+=1;good_nonempty+=int(N>0);m.older_total=m.prev_total;m.prev_total=int(round(N));good_bytes.append(res['estimated_peak_working_bytes']);good_work.append(res['estimated_signed_conditioning_work'])
  else:m.prev_total=m.older_total=None
 return {'id':p['id'],'split':p['split'],'rooms':p['num_rooms'],'steps':p['steps'],'public_headcount':quant(ns),'projected_supported_ticks':n_good,'public_positive_headcount_ticks':total_nonempty,'projected_supported_positive_ticks':good_nonempty,'reasons':reasons,'estimated_working_bytes':quant(bytes_),'estimated_signed_conditioning_work':quant(work),'supported_estimated_bytes':quant(good_bytes),'supported_estimated_work':quant(good_work)}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--transfer-fit-view',type=Path,required=True);p.add_argument('--collector-lock',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--data-lock',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();D.verify_collector_lock(a.collector_lock);fp,cp=D.plans(a.manifest,a.transfer_fit_view);a.approved_data_lock_sha256=D.T.sha(a.data_lock);lock=D.read_data_lock(a,fp,cp);rows=[episode(a.data_root,q,lock['data_pins'][q['id']]) for q in fp+cp]
 out={'scope':'Static projected model computational support from public FIT/CAL features only; labels/model/acceptance unread. Exact runtime conditioning can further abstain. No model selection or training.','source_sha256':D.T.sha(Path(__file__)),'data_lock_sha256':D.T.sha(a.data_lock),'resource_limits':FINAL_RESOURCE_LIMITS,'rows':rows,'total_steps':sum(x['steps'] for x in rows),'supported':sum(x['projected_supported_ticks'] for x in rows),'positive_steps':sum(x['public_positive_headcount_ticks'] for x in rows),'positive_supported':sum(x['projected_supported_positive_ticks'] for x in rows),'max_estimated_peak_bytes':max(x['estimated_working_bytes']['100'] for x in rows),'max_estimated_work':max(x['estimated_signed_conditioning_work']['100'] for x in rows)};D.T.write(a.out,out);print('projected support',out['supported'],'/',out['total_steps'],'positive',out['positive_supported'],'/',out['positive_steps'],'max peak bytes',out['max_estimated_peak_bytes'],'max work',out['max_estimated_work'],flush=True)
if __name__=='__main__':main()
