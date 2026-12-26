from pathlib import Path
import os,sys
import argparse
p=argparse.ArgumentParser(description='Independently recompute the 12 frozen V74 pooled recovery models and arrival prior.')
p.add_argument('--recovery-source',required=True,type=Path)
p.add_argument('--index',required=True,type=Path)
p.add_argument('--notebook',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
a=p.parse_args()
os.environ['RECOVERY_FIT_INDEX']=str(a.index)
sys.path.insert(0,str(a.recovery_source.resolve()))
from learn import *
from hashlib import sha256
import ast
notebook=a.notebook
src=''.join(json.loads(notebook.read_text())['cells'][1]['source'])
tree=ast.parse(src)
values={}
for name in ('DAYRX','DAYRX_PRIOR'):
 matches=[i.value for i in tree.body if isinstance(i,ast.Assign) and len(i.targets)==1 and isinstance(i.targets[0],ast.Name) and i.targets[0].id==name]
 assert len(matches)==1
 values[name]=ast.literal_eval(matches[0])
frozen=values['DAYRX']
rows=mats()
out=dict(features=terms,models={})
groups={'train':[],'calibration':[]}
for h in range(2,14):
 tr=[r for r in rows if r[2]==h and int(r[0][-2:])%3!=0]
 ca=[r for r in rows if r[2]==h and int(r[0][-2:])%3==0]
 cat=lambda r,i:np.concatenate([a[i] for a in r])
 X=cat(tr,3).astype(float);y=cat(tr,4).astype(float)
 mu=X.mean(0);sd=np.maximum(X.std(0),1e-5);Xs=(X-mu)/sd
 w=np.linalg.solve(Xs.T@Xs/len(y)+.02*np.eye(len(mu)),Xs.T@(y-y.mean())/len(y))/sd
 b=float(y.mean()-mu@w)
 res=cat(ca,4)-cat(ca,3)@w-b;pres=res[cat(ca,6)]
 qq=np.quantile(res,[.05,.95]);qc=np.quantile(pres,[.05,.95]) if len(pres)>=30 else qq
 out['models'][str(h)]=dict(w=w.tolist(),bias=b,lo=float(min(qq[0],qc[0],0)),hi=float(max(qq[1],qc[1],0)))
 assert out['models'][str(h)]==frozen['models'][str(h)]
recs=json.loads(P.read_text())['records'];vals=[]
for rec in recs:
 case=rec['scenario']['id'];key='calibration' if int(case[-2:])%3==0 else 'train';groups[key].append(case)
 if key!='train':continue
 with np.load(P.parent/rec['relative_npz'],allow_pickle=False) as f:
  g=f['global_X'];clock=f['decision_time'].astype('datetime64[m]');dy=clock.astype('datetime64[D]');slot=((clock-dy).astype('timedelta64[m]').astype(float)/5).astype(int)
  for day in np.unique(dy):
   j=np.flatnonzero(dy==day)
   if len(j)!=288 or g[j[0],5]>=5:continue
   start=j[g[j,2]>.5];people=j[g[j,17]>0]
   if len(start) and len(people):vals.append(int(slot[people[0]]-slot[start[0]]))
prior=[round(float(v),3) for v in np.quantile(vals,[.15,.5,.85])]
assert prior==values['DAYRX_PRIOR'];assert len(vals)==84
report=dict(notebook_sha256=sha256(notebook.read_bytes()).hexdigest(),models_identical=out==frozen,prior_identical=True,prior_support_days=len(vals),clock_offset_prior_steps=prior,groups=groups)
print(json.dumps(report,indent=2))
a.out.write_text(json.dumps(report,indent=2)+'\n')
