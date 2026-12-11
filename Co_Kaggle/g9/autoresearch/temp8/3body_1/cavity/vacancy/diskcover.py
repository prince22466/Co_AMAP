"""Finite realized endpoints only. No collision/optimization logic imported from the search."""
import json,gzip,sys,csv,hashlib,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from decimal import Decimal as DD,ROUND_CEILING
S=10**7
def readp(p):
 with open(p) as f:return np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(f)])
def centers(z):return np.array([[int(round(DD(format(x,'.16g'))*S)) for x in q[:2]] for q in z],dtype=np.int64)
def grid(L,cap,step,box=None):
 # Source decimal output poses are normalized independently of the placement box
 # by v20; this certificate concerns the actual fixed-width, fixed-location box in the test.
 assert (cap*S)%2==0;s=int(round(cap*S));left,right=(np.array([0,0]),np.array([L,L])) if box is None else box
 def edges(i):
  lo=int(left[i]+s//2);hi=int(right[i]-s//2);return np.linspace(lo,hi,int(np.ceil((hi-lo)/S/step))+1).astype(np.int64)
 e,f=edges(0),edges(1);x,y=np.meshgrid(e[:-1],f[:-1],indexing='ij');a,b=np.meshgrid(e[1:],f[1:],indexing='ij');l=np.c_[x.ravel(),y.ravel()];u=np.c_[a.ravel(),b.ravel()];return l,u,(l+u)/2,(S+s)//2-2
def cover(c,g):
 l,u,mid,r=g;tree=cKDTree(c);marg=float('inf')
 for dep in range(4):
  ids=tree.query(mid)[1];far=np.maximum(abs(l-c[ids]),abs(u-c[ids]));sq=np.sum(far*far,axis=1);ok=sq<r*r
  if np.any(ok):marg=min(marg,float(r-np.sqrt(sq[ok].max()))/S)
  if ok.all():return 0,marg
  l=l[~ok];u=u[~ok];m=(l+u)//2;ls=[];us=[]
  for i in [0,1]:
   for j in [0,1]:z=np.array([i,j],bool);ls.append(np.where(z,m,l));us.append(np.where(z,u,m))
  if dep<3:l,u=np.vstack(ls),np.vstack(us);mid=(l+u)/2
 return len(l),marg
def block_control():
 # All coordinates in decimal, fixed six plus either member of middle pair.
 A=np.array([[x,y] for x in (5200000,15600000,26000000) for y in (5020000,26180000)]+[[9270000,15600000],[21240000,15600000]],dtype=np.int64)
 g=grid(31200000,1.,.017);rr=[]
 for k in (6,7):
  c=np.delete(A,k,axis=0);l,u,m,r=g;labels=cKDTree(c).query(m)[1];far=np.maximum(abs(l-c[labels]),abs(u-c[labels]));sq=np.sum(far*far,axis=1);z=sq>=r*r
  extent=u[z].max(0)-l[z].min(0);assert extent@extent<S*S
  rr.append(dict(removed=k,unblocked_envelope_lo=(l[z].min(0)/S).tolist(),unblocked_envelope_hi=(u[z].max(0)/S).tolist(),diameter_squared_integer=int(extent@extent),unit_squared_integer=S*S,diameter_upper=float(np.linalg.norm(extent)/S)))
 return rr
def textposes(q):
 from io import StringIO
 st=StringIO();w=csv.writer(st,lineterminator='\n');n=len(q);w.writerow(['id','n','square_id','x','y','angle'])
 for i,row in enumerate(q):w.writerow([n*(n-1)//2+i,n,i,*[format(v,'.16g') for v in row]])
 return st.getvalue().encode()
def main(out):
 z=json.loads((out/'result.json').read_text());paths=json.loads(gzip.decompress((out/'finite_paths.json.gz').read_bytes()));L=int((DD(str(z['target']))*S).to_integral_value(rounding=ROUND_CEILING));src=readp(out/'placed146.csv');z0=centers(src)
 # Enclose the union of every possible axis-aligned L-box registration for every saved state.
 # For centers ci, any valid left wall u must satisfy max(ci)+.5-L <= u <= min(ci)-.5
 # from inscribed disks. These bounds need no trigonometry; inflate for coordinate rounding.
 cc=[z0];left=z0.max(0)+S//2-L-2;right=z0.min(0)-S//2+L+2
 for r in paths.values():
  c=z0.copy()
  for i,q in r['updates']:c[i]=centers(np.asarray([q]))[0]
  left=np.minimum(left,c.max(0)+S//2-L-2);right=np.maximum(right,c.min(0)-S//2+L+2)
 grids={s:grid(L,s,.07,(left,right)) for s in (.94,1.)}
 groups={s:{'strictly_excluded':0,'unresolved':0,'worst_guard':5e4,'min_uncovered':1e9,'max_uncovered':0} for s in grids};unique=set();g0={}
 for s,g in grids.items():g0[s]=cover(z0,g)
 for key,r in paths.items():
  p=src.copy()
  for i,q in r['updates']:p[i]=q
  # The source CSV was rounded once; unmodified geometry must use those same bytes.
  assert hashlib.sha256(textposes(p)).hexdigest()==key
  c=centers(p);k=c.tobytes()
  if k in unique:continue
  unique.add(k)
  for s,g in grids.items():
   count,guard=cover(c,g);v=groups[s];v['unresolved' if count else 'strictly_excluded']+=1;v['worst_guard']=min(v['worst_guard'],guard);v['min_uncovered']=min(v['min_uncovered'],count);v['max_uncovered']=max(v['max_uncovered'],count)
 for s,g in grids.items():groups[s]['cell_count_per_state']=len(g[0])
 res=dict(union_of_allowable_box_extent=[(left/S).tolist(),(right/S).tolist()],permits_any_global_translation=True,nominal_box=L/S,distinct_saved_pose_states=len(paths),distinct_center_tuples=len(unique),registered_host=g0,fixed_endpoint_bounds=groups,fixture_one_mover_upper=block_control(),method='Cover every possible entrant center at every axis-aligned L-box registration containing the retained disks by integer rectangles, using the global outward-rounded envelope. For each rectangle choose one disk of radius (s+1)/2 around a donor center; use greatest integer-squared corner distance. Round submitted center to nearest 1e-7 and reduce disk radius by 2e-7, which dominates rounding error. Hence contained cells cannot hold the center of an s-square of any bearing. No claim for intervening configurations, moving other squares or rotating the whole group.')
 (out/'disk.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
