"""One fixed all-climate thermal/arrival model. Train on six known FIT buildings, calibrate on three distinct other FIT buildings. No runtime site lookup."""
from learn import *
def main():
 rows=mats();ck=dict(features=terms,models={})
 for h in range(2,14):
  tr=[r for r in rows if r[2]==h and int(r[0][-2:])%3!=0];ca=[r for r in rows if r[2]==h and int(r[0][-2:])%3==0];cat=lambda r,i:np.concatenate([a[i] for a in r])
  X=cat(tr,3).astype(float);y=cat(tr,4).astype(float);mu=X.mean(0);sd=np.maximum(X.std(0),1e-5);Xs=(X-mu)/sd
  w=np.linalg.solve(Xs.T@Xs/len(y)+.02*np.eye(len(mu)),Xs.T@(y-y.mean())/len(y))/sd;b=float(y.mean()-mu@w)
  res=cat(ca,4)-cat(ca,3)@w-b;pres=res[cat(ca,6)];qq=np.quantile(res,[.05,.95]);qc=np.quantile(pres,[.05,.95]) if len(pres)>=30 else qq
  ck['models'][str(h)]=dict(w=w.tolist(),bias=b,lo=float(min(qq[0],qc[0],0)),hi=float(max(qq[1],qc[1],0)))
 recs=json.loads(P.read_text())['records'];vals=[];groups={'train':[],'calibration':[]}
 for rec in recs:
  case=rec['scenario']['id'];key='calibration' if int(case[-2:])%3==0 else 'train';groups[key].append(case)
  if key!='train':continue
  f=np.load(P.parent/rec['relative_npz']);g=f['global_X'];clock=f['decision_time'].astype('datetime64[m]');dy=clock.astype('datetime64[D]');slot=((clock-dy).astype('timedelta64[m]').astype(float)/5).astype(int)
  for day in np.unique(dy):
   j=np.flatnonzero(dy==day)
   if len(j)!=288 or g[j[0],5]>=5:continue
   start=j[g[j,2]>.5];people=j[g[j,17]>0]
   if len(start) and len(people):vals.append(int(slot[people[0]]-slot[start[0]]))
 prior=[round(float(v),3) for v in np.quantile(vals,[.15,.5,.85])]
 # Get variant source from registered builder and replace exactly its single two embedded arrays.
 d=json.loads((D/'interval'/'phoenix.ipynb').read_text());s=''.join(d['cells'][1]['source']).splitlines(keepends=True)
 assert sum(t.startswith('DAYRX=') for t in s)==1 and sum(t.startswith('DAYRX_PRIOR=') for t in s)==1
 for i,t in enumerate(s):
  if t.startswith('DAYRX='):s[i]='DAYRX='+repr(ck)+'\n'
  if t.startswith('DAYRX_PRIOR='):s[i]='DAYRX_PRIOR='+repr(prior)+'\n'
 d['cells'][0]['source']=['# Experimental causal room recovery with a pooled building-opening prior\n','Single all-climate research checkpoint; not performance-qualified.\n'];d['cells'][1]['source']=s;compile(''.join(s),'pooled','exec')
 dd=D/'pooled';dd.mkdir(exist_ok=True);target=dd/'general.ipynb';target.write_text(json.dumps(d)+'\n')
 man=dict(groups=groups,prior_support_days=len(vals),clock_offset_prior_steps=prior,sha256=sha256(target.read_bytes()).hexdigest(),models=ck)
 (D/'pooled_model.json').write_text(json.dumps(man));print({k:v for k,v in man.items() if k!='models'})
if __name__=='__main__':main()
