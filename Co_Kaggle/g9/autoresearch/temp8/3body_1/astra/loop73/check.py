"""Replays frozen hard layouts, every finite clique cover, and optionally guarded continuous caps."""
import json,sys,numpy as np
from loop import configs,generate,margin,checks,L
from continuous import ring
for nm,cfg in configs.items():
 r=json.load(open(nm+'.json'));d=json.load(open('cont_'+nm+'.json'));p,lab,idx=generate(cfg);w=np.loadtxt(nm+'.csv',delimiter=',');ck=checks(w)
 if len(w)!=r['best'] or not all(v['reason']=='ok' and abs(float(v['side'])-float(r['v20'][k]['side']))<5e-12 for k,v in ck.items()):raise ValueError(nm)
 for j,groups in enumerate(r['cover_indices']):
  members=[x for c in groups for x in c]
  if sorted(members)!=list(np.flatnonzero(lab==j)):raise ValueError('incomplete finite cover')
  for group in groups:
   i,k=np.triu_indices(len(group),1)
   if len(i) and np.max(margin(p[np.array(group)[i]],p[np.array(group)[k]]))>=-1e-8:raise ValueError('unguarded finite clique')
 if 'continuous' in sys.argv:
  for c,stored in zip(cfg,d['curves']):
   x=ring(c,stored['total_bins'])
   if any(x[k]!=stored[k] for k in ['retained','bound','clique_bound','ordered_cyclic_bound','min_forbidden_cycle_excess_bins']):raise ValueError((nm,x,stored))
 print(nm,'finite independent shell cap',sum(map(len,r['cover_indices'])),'legal count',len(w),'continuous guarded shell cap',d['continuous_profile_cap'])
print('control sides:',checks(np.loadtxt('control.csv',delimiter=',')))
