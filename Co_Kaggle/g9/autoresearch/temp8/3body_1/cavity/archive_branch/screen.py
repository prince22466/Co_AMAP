from archmodel import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from decimal import Decimal as DD
from transfer_patch import serialize,verify
import csv,gzip
N=[155,199,264,266,271,272]
FILES=['s1','s2','s3','s4','s5','s6','t6'];H=Path(__file__).parent
def conn(p):
 i,j=cKDTree(p[:,:2]).query_pairs(1.48,output_type='ndarray').T;u,h=separating_axes(p,i,j);g=(u*(p[i,:2]-p[j,:2])).sum(1)-h
 return set(zip(map(int,i[g<.012]),map(int,j[g<.012])))
def lin(p,q):
 # D4-Hungarian match in a bounding-box-centered frame. No external geometries.
 x=align(p);x[:,:2]-=length(p)/2;y=align(q);y[:,:2]-=length(q)/2;best=None
 for f in [1,-1]:
  for t in range(4):
   z=y.copy();z[:,0]*=f;z[:,2]=np.arctan2(np.sin(z[:,2]),f*np.cos(z[:,2]))
   for _ in range(t):z[:,:2]=z[:,[1,0]]*[-1,1];z[:,2]+=np.pi/2
   dd=cdist(x[:,:2],z[:,:2]);i,j=linear_sum_assignment(dd);dist=dd[i,j];rms=float((dist**2).mean()**.5)
   if best is None or rms<best[0]:best=rms,z[j]
 rms,z=best;a,b=conn(x),conn(z)
 return rms,len(a^b)
def sample_groups(src,ns):
 # Only store chosen counts. Direct bytes preserve source lineage.
 d={};q={}
 with src.open('rb') as f:
  h=f.readline()
  for l in f:
   n=int(l.split(b',',2)[1])
   if n in ns:d.setdefault(n,[h]).append(l)
 for n,r in d.items():
  b=b''.join(r);rp=np.array([[float(a[k]) for k in ('x','y','angle')] for a in csv.DictReader(b.decode().splitlines())]);q[n]=(b,rp)
 return q
def screen(root,out):
 out.mkdir(parents=True,exist_ok=True);ref=sample_groups(root/'s13.csv',N);incs={n:DD(verify(b,n)['decimal']['side']) for n,(b,p) in ref.items()};rows=[];checked={};strong=[];records=[]
 for file in FILES:
  archive=sample_groups(root/(file+'.csv'),N)
  for n,(bb,p) in archive.items():
   inc=float(incs[n]);old=length(p);rr=dict(n=n,file=file,original_sha=hashlib.sha256(bb).hexdigest(),archive_side_float=old,inc=inc);rows.append(rr)
   if old>inc+.12:rr['skip']='more than .12 above S13';continue
   rms,edges=lin(ref[n][1],p);rr.update(rms=rms,contact_symdiff=edges)
   if rms<.025 or edges<4:rr['skip']='not sufficiently different from current S13';continue
   dup=None
   for other,source in checked.get(n,[]):
    rm,de=lin(other,p)
    if rm<.002 and de<=3:dup=source;break
   if dup:rr['skip']='duplicate branch of '+dup;continue
   preserve=verify(bb,n)
   if not all(t['reason']=='ok' for t in preserve.values()):
    pp=p.copy();pp[:,:2]*=1+3e-8;bb=serialize(pp);preserve=verify(bb,n);rr['guard']='radial 3e-8, no other repair'
    if not all(t['reason']=='ok' for t in preserve.values()):rr['skip']='unverified';continue
    p=pp
   rr['seed_exact']=max(str(t['side']) for t in preserve.values());rr['guarded_sha']=hashlib.sha256(bb).hexdigest();checked.setdefault(n,[]).append((p.copy(),file));(out/f'seed_{n}_{file}.csv').write_bytes(bb)
   model=build(p,.35);rc,lp,LI,offset,knots,mu=optimize(model,get_primal=True);rr.update(all_bearing_exact_floor=rc['exact_lower'],lp_side=rc['float_relax_L'],practical_headroom=inc-rc['exact_lower'],min_margin_for_progress=.0001)
   rec=dict(n=n,file=file,rc=rc);records.append(rec)
   if rc['exact_lower']>inc-.0001:rr['skip']='certified no .0001 improvement under archive separations';continue
   # Compare an actual common, bounded true-square center reconstruction to S13.
   md=Model(p,.35);fixed=md.lp(np.zeros((n,2)),'fixed');assert fixed[1] is not None
   fixedb=validated(fixed[1]);rr['exact_fixed_feasible']=None if fixedb[0] is None else str(fixedb[0])
   pure=np.array([max(lp[LI+1+offset[i]:LI+1+offset[i+1]]) for i in range(n)]);rr['purity_fraction_ge_0p98']=float(np.mean(pure>=.98))
   if fixedb[0] is not None and float(fixedb[0])<inc+.08:
    strong.append((float(fixedb[0])-inc,-rr['purity_fraction_ge_0p98'],-rr['practical_headroom'],n,file));rr['qualified']=True
   else:rr['skip']='exact warm-start gap >=.08'
 (out/'bounds.json.gz').write_bytes(gzip.compress(json.dumps(records).encode(),mtime=0));pick=sorted(strong)[0][3:] if strong else None
 result=dict(sample=N,files=FILES,rows=rows,chosen=pick,qualified=len(strong),criteria='Only three-parser-legal seeds within +0.12 side; D4-matched RMS >=0.025 and physical edge symmetric difference >=4 near .012; deduplicate same basins, require shared all-bearing support floor below S13-.0001, and actual fixed-bearing refit within +.08. Select smallest exact warm-start deficit, next orientation purity, then optimistic headroom.')
 (out/'screen.json').write_text(json.dumps(result,indent=2));print('true archive branches',[(r['n'],r['file'],r.get('practical_headroom'),r.get('qualified')) for r in rows if 'all_bearing_exact_floor' in r], 'chosen',pick,flush=True)
if __name__=='__main__':screen(*map(Path,sys.argv[1:3]))
