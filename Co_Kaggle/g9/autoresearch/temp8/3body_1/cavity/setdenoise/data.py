"""Audit cardinality, exact/near symmetry duplicates and nested frames before any training."""
from pathlib import Path
import numpy as np,sys,json,hashlib,itertools,csv
from scipy.spatial import cKDTree
P=np.pi
def readgroups(src,lo,hi):
 f=src.open();out={}
 for n,g in itertools.groupby(csv.DictReader(f),key=lambda a:int(a['n'])):
  if n>hi:break
  q=list(g)
  if n>=lo and len(q)==n:out[n]=np.array([[float(r[k]) for k in ['x','y','angle']] for r in q])
 f.close();return out
def half(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))
def align(q):
 p=q.copy();h=half(q[:,2,None]);lo=(q[:,:2]-h).min(0);hi=(q[:,:2]+h).max(0);p[:,:2]-=(hi+lo)/2;return p,float(max(hi-lo))
def iso(q,k):
 r=q.copy()
 if k>=4:r[:,0]*=-1;r[:,2]=P-r[:,2]
 for z in range(k%4):r[:,:2]=r[:,[1,0]]*[-1,1]
 r[:,2]+=(k%4)*P/2;return r
def ad(t):return abs((t+P/4)%(P/2)-P/4)
def match(qa,qb):
 # A strong (proper subset allowed) orientation-labelled rigid frame match,
 # unlike recognizing a common square grid or reporting only side lengths.
 q,_=align(qa);p,_=align(qb);tree=cKDTree(p[:,:2]);ang=ad(q[:,2])>.033;A=ang.sum()
 if A==0:return False,[0,0]
 best=(0,0);bestf=-1
 for k in range(8):
  x=iso(q,k);ia,ib=np.where((ad(x[:,2,None]-p[:,2])<.022)&ang[:,None]);T=p[ib,:2]-x[ia,:2]
  if not len(T):continue
  # Each potential oblique anchor individually seeds a complete registration;
  # one refinement by median center displacement handles 0.045 numerical/input noise.
  for shift in np.unique(np.round(T,4),axis=0):
   S=x[:,:2]+shift;dist,idx=tree.query(S)
   mask=(dist<=.13)&(ad(x[:,2]-p[idx,2])<.032);nu=mask.sum()
   if nu<.45*len(q):continue
   S+=np.median((p[idx,:2]-S)[mask],axis=0);ds,idx=tree.query(S);hit=(ds<.065)&(ad(x[:,2]-p[idx,2])<.027)
   # unique nearest assignments; clean unit-square centers are at least 1 apart
   assert len(set(idx[hit]))==hit.sum()
   n=int(hit.sum());t=int((hit&ang).sum());frac=min(n/len(q),t/A)
   if frac>bestf:best=(n,t);bestf=frac
   if n>=.68*len(q) and t>=.60*A and t>=min(3,A):return True,[n,t]
 return False,list(best)
def main(base,o):
 srcs=['s2','s3','s4','s5','s6','t6','t7','s13'];raw=[];dedup=[];source_records={}
 for tag in srcs:
  for n,q in readgroups(base/(tag+'.csv'),5,47).items():
   x,L=align(q);ob=int((ad(x[:,2])>.033).sum());key=f'{tag}:{n}'
   if ob==0 or L>=np.ceil(np.sqrt(n))-1e-5:continue
   raw.append(key)
   # Same-cardinality near coincident layouts require 95% of centers and oblique roles,
   # and matching width: by no means enough for a new independent family.
   same=None
   for r in dedup:
    if n!=r[1] or abs(L-r[3])>.012:continue
    # full-width D4 comparison to avoid accepting a partial subset via match's early return
    yy=r[2];y,_=align(yy);tree=cKDTree(y[:,:2])
    for k in range(8):
     g=iso(x,k);d,j=tree.query(g[:,:2]);m=(d<.075)&(ad(g[:,2]-y[j,2])<.027)
     if m.sum()>=.95*n and (m&(ad(g[:,2])>.033)).sum()>=.92*ob:same=r[0];break
    if same:break
   if same:source_records.setdefault(same,[]).append(key)
   else:dedup.append((key,n,q,L,ob));source_records[key]=[key]
 holds=readgroups(base/'s13.csv',50,53);hold=[(n,holds[n]) for n in [50,53]]
 excluded={};allowed=[]
 for r in dedup:
  hits={}
  for n,h in hold:
   yes,counts=match(r[2],h)
   if yes:hits[str(n)]=counts
  if hits:excluded[r[0]]=hits
  else:allowed.append(r)
 # Connected components over remaining templates, including differently sized subframes.
 links=[];adj=[set() for r in allowed]
 for i in range(len(allowed)):
  for j in range(i):
   a,b=sorted([allowed[i],allowed[j]],key=lambda r:r[1]);yes,c=match(a[2],b[2])
   if yes:adj[i].add(j);adj[j].add(i);links.append([a[0],b[0],c])
 visited=set();families=[];reps=[]
 for i in range(len(adj)):
  if i in visited:continue
  s={i};f=set()
  while s:z=s.pop();f.add(z);s|=adj[z]-f
  visited|=f;els=[allowed[j] for j in sorted(f)];rep=min(els,key=lambda r:(-r[1],r[3],r[0]));reps.append(rep);families.append(dict(members=[a[0] for a in els],representative=rep[0]))
 R=dict(holdouts=[50,53],train_n_below=48,raw_count=len(raw),unique_count=len(dedup),allowed_templates=len(allowed),distinct_families=len(families),representative_count=len(reps),unique_source_groups=source_records,representative_details=[dict(key=r[0],n=r[1],side=r[3],oblique=r[4]) for r in reps],excluded_as_nested_in_target=excluded,train_nested_links=links,eligible=len(allowed)>=6 and len(families)>=4,families=families)
 np.savez(o/'training_only.npz',**{r[0].replace(':','_'):r[2] for r in reps});(o/'audit.json').write_text(json.dumps(R,indent=2));print({k:v for k,v in R.items() if k not in ['families','unique_source_groups','train_nested_links']})
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
