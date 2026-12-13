"""Audit all hard poses and negative/positive controls without rerunning the optimization."""
import json,sys,numpy as np
from active import area_summary,report,checks
from chord_probe import chord_probe
r=json.load(open('receipt.json'))['frozen_arms']
for nm,z in sorted(r.items()):
 h=z['refits']['8.85000000'];p=np.loadtxt(nm+'_legal.csv',delimiter=',');ck=checks(p)
 if not all(t['reason']=='ok' and abs(float(t['side'])-float(h['v20'][k]['side']))<5e-12 for k,t in ck.items()):raise ValueError((nm,ck))
 q=np.loadtxt(nm+'_soft.csv',delimiter=',');ours=[s['load'] for s in report(q)];ext=[chord_probe(q,d)[0] for d in (0,1)]
 # Earlier conservative tooling adds a guard and omits one-sided event neighbors; it may under-sample very thin peaks.
 if any(large<small-1e-4 for large,small in zip(ours,ext)):raise ValueError((nm,ours,ext))
 for d,sa in enumerate(z['trace'][-1]['section_areas']):
  aa=area_summary(q,d,7.98)
  if any(abs(aa[k]-sa[k])>2e-6 for k in aa):raise ValueError((nm,aa,sa))
 print(nm,ck['decimal']['side'],'peak loads:',[round(v,5) for v in ours],'integrated-excess sum',round(sum(t['integrated_excess'] for t in z['trace'][-1]['section_areas']),5),'root probe',[round(v,5) for v in ext])
gate=json.load(open('gate.json'));z=gate['insufficient']
if not all(t['load']<z['box'] for t in z['diagnostic']) or any(t['reason']=='ok' for t in z['v20'].values()):raise ValueError(z)
for flag in ['False','True']:
 if any(x['reason']!='ok' or abs(float(x['side'])-2.000001)>1e-9 for x in gate[flag]['refits']['2.03500000']['v20'].values()):raise ValueError(flag)
print('Calibration passed on both arms; overlapping counterexample below slice threshold.')
