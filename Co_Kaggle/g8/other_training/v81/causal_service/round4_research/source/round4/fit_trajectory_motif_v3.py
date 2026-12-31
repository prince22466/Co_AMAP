"""Offline feasibility/coverage experiment, not controller score. Split both
whole source families and day; no future observations in query features."""
from pathlib import Path
import json,csv,hashlib,time,sys
from collections import defaultdict
import numpy as np
from trajectory_motif import MotifGenerator,SharedAhuMotifs,encode_order,pack_edit,apply_edit
R=Path(__file__).parent.parent.resolve();root=R.parent.parent;tr=root/'trajectory_search';out=R/'round4';H=4;tail=24
A=np.load(tr/'all_trajectories.npz');ids=A['ids'];ref=A['reference_continuous_action'];rd=A['reference_discrete_action'];C=A['continuous_action'];D=A['discrete_action'];L=A['loss_components'][:,:,0];rL=np.array([json.loads(l)['total']for l in open(root/'delayed/results/baseline.jsonl')])[:864];m=json.load(open(root/'delayed/meta.json'));f=m['observation_field_names'];dam=np.array([m['zone_action_indices'][f'VAV_{i}']['supply_air_damper_percentage_command']for i in range(1,31)]);temp=np.array([f.index(f'VAV_{i}_zone_air_temperature_sensor')for i in range(1,31)]);outside=np.array([f.index(f'ahs_ahu_{j}_outside_air_temperature_sensor')for j in range(1,4)]);groups=[np.array([int(x[5:])-1 for x in m['ahu_zone_assignments'][f'ahu_{j}']])for j in range(1,4)];rows={r['id']:r for r in csv.DictReader(open(tr/'all_trajectories.csv'))};ix={str(i):k for k,i in enumerate(ids)}
# Choose diverse good, middle and bad full trajectories; family is only a split key.
by=defaultdict(list)
for r in rows.values():
 if r['path'] in ix and (tr/r['path']/'trace.jsonl').is_file():by[r['family']].append(r)
train=[];test=[]
for j,(family,rr) in enumerate(sorted(by.items())):
 rr.sort(key=lambda q:float(q['loss']));sel=[rr[k]for k in sorted(set(np.linspace(0,len(rr)-1,min(6,len(rr))).round().astype(int)))];(test if j%4==0 else train).extend(sel)
print('families',len(by),'train paths',len(train),'heldout paths',len(test),flush=True)
# Feature uses actual public starting observation from that trajectory and
# current incumbent command. The incumbent command archive is only training
# context, not a feature at future times; runtime generates from current plan.
def feature(ob,c,d,order,past):
 # Recover hour/day from public first harmonic, never a hidden future clock.
 h=np.arctan2(ob[f.index('hod_sin_000')],ob[f.index('hod_cos_000')])%(2*np.pi)*24/(2*np.pi)
 dow=int(round((np.arctan2(ob[f.index('dow_sin_000')],ob[f.index('dow_cos_000')])%(2*np.pi))*7/(2*np.pi)))%7
 relative_open=float(np.clip(h-m['morning_start_hour'],-8,12))/12
 relative_close=float(np.clip(m['evening_start_hour']-h,-8,12))/12
 trend15=float(ob[282]-past[0]);trend60=float(ob[282]-past[1]);
 X=[float(ob[282]),float(ob[280]),float(ob[281]),float(ob[f.index('hod_cos_000')]),float(ob[f.index('hod_sin_000')]),float(dow<5),relative_open,relative_close,trend15,trend60]
 # Give timing and headcount evolution meaningful weight relative to all the
 # shared-unit attributes. No room names, scenario ID, future headcount or absolute date.
 X+=X[3:10]*2
 for i,rr in order:
  z=ob[temp[rr]];dr=c[dam[rr]];X.extend([float(ob[outside[i]]),float(d[i]),*c[3*i:3*i+3].tolist(),float(z.mean()),float(z.max()),float(z.std()),float(dr.mean()),float(np.mean(dr<=-.79))])
 return np.array(X,np.float32)
def samples(rr,split):
 F=[];E=[];Y=[];tst=[]
 for row in rr:
  p=tr/row['path']/'trace.jsonl';q=[json.loads(l)for l in p.open()];ob=np.array([v['public_obs']for v in q],np.float32);idx=ix[row['path']];assert len(ob)>=864
  # Train first two days, test final day on entirely held-out families.
  for t in range(0 if split=='train'else 576,(576 if split=='train'else 864)-tail+1,4):
   if np.allclose(C[idx,t:t+H],ref[t:t+H],atol=1.e-6,rtol=0)and np.array_equal(D[idx,t:t+H],rd[t:t+H]):continue
   o=encode_order(ref[t],ob[t,temp],groups,dam);v=pack_edit(C[idx,t:t+H],D[idx,t:t+H],ref[t:t+H],rd[t:t+H],o,dam)
   delta=float(np.sum(L[idx,t:t+tail]-rL[t:t+tail]));F.append(feature(ob[t],ref[t],rd[t],o,(ob[max(0,t-3),282],ob[max(0,t-12),282])));E.append(v);Y.append(delta);tst.append((row['family'],t))
 return np.array(F,np.float32),np.array(E,np.float32),np.array(Y,np.float32),tst
F,E,Y,st=samples(train,'train');G,V,Z,tt=samples(test,'test');assert len(F)>50 and len(G)>10
scale=np.maximum(np.std(F,axis=0),.05);gen=SharedAhuMotifs(F,E,Y);k=8;err=[];quality=[];n_out=[]
# Test matching of observed successful held-out edits: predictive diversity,
# not proof of causal loss improvement. Negative windows can be influenced by
# different incoming thermal state; they are labels for research only.
for g,v,z in zip(G,V,Z):
 if z>=0:continue
 cand=gen.generate(g,k=k);err.append([float(np.mean(abs(v))),float(np.min(np.mean(abs(cand-v),axis=(1,2,3)))),float(np.min(np.mean(abs(np.repeat(cand[:,:1],H,axis=1)-v),axis=(1,2,3))))]);n_out.append(len(cand))
e=np.array(err);assert len(e)>0
# Exact same-mode known edit roundtrip + unseen room count translation smoke test.
order=encode_order(ref[300],np.zeros(30),groups,dam);v=pack_edit(C[0,300:304],D[0,300:304],ref[300:304],rd[300:304],order,dam);c,d=apply_edit(ref[300:304],rd[300:304],v,order,dam);assert np.allclose(c[:,dam],C[0,300:304][:,dam],atol=1e-6)and np.array_equal(d[:,:3],D[0,300:304,:3]);assert np.isfinite(c).all() and (abs(c)<=1).all()
receipt=dict(training_paths=len(train),heldout_paths=len(test),training_families=sorted(set(r['family']for r in train)),heldout_families=sorted(set(r['family']for r in test)),training_windows=len(F),heldout_windows=len(G),heldout_negative_windows=len(e),candidate_count_mean=float(np.mean(n_out)),mean_normalized_edit_mae=dict(zero_edit=float(e[:,0].mean()),trajectory_codebook=float(e[:,1].mean()),same_candidates_repeated_first_edit=float(e[:,2].mean())),better_than_zero=float(np.mean(e[:,1]<e[:,0])),better_than_repeated=float(np.mean(e[:,1]<e[:,2])),scope='retrospective association; train first 576; test final day and disjoint families; no actual closed-loop validation; timing/weekday/relative schedule and past headcount trend; shared AHU motifs assembled into whole-building candidates, native zero-edit included; no true occupancy or future reading used in query')
assert gen.generate(np.r_[G[0,:24],G[0,24:34]],k=8).shape[2]==1;assert gen.generate(np.r_[G[0,:24],G[0,24:34],G[0,34:44],G[0,44:54],G[0,24:34]],k=8).shape[2]==4
(out/'trajectory_motif_v3_receipt.json').write_text(json.dumps(receipt,indent=2));np.savez_compressed(out/'trajectory_motif_v3_model.npz',feature=F,edits=E,outcome=Y,scale=scale);print(json.dumps(receipt,indent=2),flush=True)
