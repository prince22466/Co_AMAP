from pathlib import Path
import os
import numpy as np,json
D=Path(__file__).parent
P=Path(os.environ['RECOVERY_FIT_INDEX'])
days=[]
for rec in json.loads(P.read_text())['records']:
 f=np.load(P.parent/rec['relative_npz']);g=f['global_X'];clock=f['decision_time'].astype('datetime64[m]');dy=clock.astype('datetime64[D]');slot=((clock-dy).astype('timedelta64[m]').astype(float)/5).astype(int)
 for day in np.unique(dy):
  j=np.flatnonzero(dy==day)
  if len(j)!=288 or (g[j[0],5]>=5):continue
  start=j[g[j,2]>.5];people=j[g[j,17]>0]
  if len(start) and len(people):days.append((rec['scenario']['climate'],int(slot[people[0]]-slot[start[0]])))
(D/'interval').mkdir(exist_ok=True)
for climate in ['fairbanks','phoenix','singapore']:
 vals=[v for c,v in days if c!=climate]
 # generate 3 fixed population quantile pseudo-days; one real day has equal weight to one synthetic quantile
 prior=[round(float(v),3) for v in np.quantile(vals,[.15,.5,.85])]
 d=json.loads((D/'shift'/(climate+'.ipynb')).read_text());s=''.join(d['cells'][1]['source'])
 a="""if self._dayrx_length!=slot+1:return low,high
        ds=[v for d,v in self._dayrx_runs if (d<5)==(t//288<5)]
        if len(ds)<2 or any(x is None for x in ds[-5:]):return low,high
        # First positive public count arrives at the gateway late; reserve one observed 5-min sample.
        first=float(np.quantile(ds[-5:],.25))-2.
        h=int(np.ceil(first-slot))
        if not 1<=h<=12:return low,high"""
 new="""ds=[v for d,v in self._dayrx_runs if (d<5)==(t//288<5)][-5:]
        if any(x is None for x in ds) or t//288>=5:return low,high
        # Shared prior is learned on non-evaluation climate. Shrink toward recorded building first positive clocks.
        pop=np.asarray(DAYRX_PRIOR,dtype=float)+float(baseline.morning)*12.
        hist=np.asarray(ds,dtype=float)
        blend=np.concatenate((hist,pop if len(ds)<2 else np.quantile(pop,[.5])))
        early,late=np.quantile(blend,[.25,.75])
        spread=max(1.,late-early)
        if slot>late-2.+spread:return low,high
        h=max(1,int(np.ceil(early-2.-slot)))
        if h>12:return low,high"""
 assert s.count(a)==1;s=s.replace(a,new)+'\nDAYRX_PRIOR='+repr(prior)+'\n'
 d['cells'][1]['source']=s.splitlines(keepends=True);compile(s,'candidate','exec');(D/'interval'/(climate+'.ipynb')).write_text(json.dumps(d)+'\n')
 print(climate,prior)
