"""n=51: pay for a triangular central cut, then re-row all available diamonds."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=7.685355937288498
L=7.690355937288498
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k if Path(k).is_file() else Path('submissions')/k)==v for k,v in pins.items())

r=np.sqrt(2);M=np.array([[1,1],[1,-1]])/r

from ..astra63_cap51 import capacity as old
oldrows,oldmap=old.baseline()
changes={28:(0,0,1,1),35:(0,0,0,2),27:(1,1,2,0)}
def seats(w,recut=True):
 rows=[]
 for k,z in oldmap['exact_uprights']:
    if recut:z=changes.get(k,z)
    a,b,i,j=z
    x=.5000002+1.00000015*i;y=.5000002+1.00000015*j
    rows.append([w-x if a else x,w-y if b else y,0.])
 return np.asarray(rows)
def patched(w):
 S=[(x+i*1.0003,m)for n,x,m in [(5,3.41,-1.365),(5,3.34,-.34),(6,3.16,.68)] for i in range(n)]
 return np.vstack([seats(w),np.c_[np.array(S)@M,np.full(16,np.pi/4)]])
from fractions import Fraction as F
PATTERNS={(0,0):(2,2,1),(1,1):(3,1),(0,1):(4,3,2,1),(1,0):(5,4,3,2,1)}
CELLS=[(a,b,i,j) for (a,b),rows in PATTERNS.items()for j,w in enumerate(rows)for i in range(w)]
def zone(w='7.70',R='.08'):
 assert len(CELLS)==34
 prior=old.W,old.HI,old.R,old.OB
 old.W=old.HI=F(w);old.R=F(R)
 old.OB=[old.block(*q)for q in CELLS]
 boxes=[(0,3.10,-6,6),(8.48,11,-6,6),(0,11,-6,-1.62),(0,11,.93,6),
 (7.9,11,-1.62,-.62),(0,3.205,-.62,.38),(8.205,11,-.62,-.28),(8.10,11,.71,.93)]

 try:
    for a,b,i,j in CELLS:
        assert i==0 or (a,b,i-1,j)in CELLS
        assert j==0 or (a,b,i,j-1)in CELLS
    forbidden=[old.forbid(box)for box in boxes]
    assert 8.48-3.10<6 and 7.90-3.10<5
    assert 8205-3205==8100-3100==5000
    assert 710+280<1000 and 8480-8205<1000 and 8480-8100<1000
    assert 1620-620==620+380==1000 and 930-380<1000
    assert F(w)*F(old.B+1,old.S)<11
    needed={}
    for l,i in [(35,4),(28,5),(27,6)]:
        old.OB=[old.block(*dict(oldmap['exact_uprights'])[l])]
        z=old.forbid([i+.10,i+.48,.38,.93])
        assert z['support']=={'0':1}
        needed[l]=z
    scale=F('1.0012')
    assert scale*old.L<F(w)
    assert (scale-1)*180>F('.068')*F(355,113)
    assert F('.06')*scale+(scale-1)*F('4.5')+F(w)-scale*old.TARGET<F(R)
    return dict(padded=w,inset=R,nominal_deviation=.06,angular_degrees=.068,excluded=forbidden,
        leaves=sum(z['leaves']for z in forbidden),mandatory_for_six_C=needed,count=16)
 finally:
    old.W,old.HI,old.R,old.OB=prior

from ..astra63_cycle41 import entry
def sweep50(b,side=950000000):
    s=entry.S;f=entry.F;T=[]
    for X,Y,t in b:
        x=round(f(str(X))*s);y=round(f(str(Y))*s)
        c,d=entry.unitangle(f(str(t)))
        T.append((x,y,c,d,side//2,side//2))
    assert len(T)==50
    lo=s//2;hi=7191000000
    return entry.sweep((lo,hi,lo,hi),T)

def faces(host,e,side):
 u=np.column_stack([np.cos(host[:,2]),np.sin(host[:,2])])
 h=np.stack([u,u[:,::-1]*[-1,1]],axis=1)
 U=np.broadcast_to(M,(len(host),2,2))
 # M = two diamond axes, sign immaterial.
 v=np.concatenate([h,U],axis=1)
 c=abs(np.einsum('ijk,ik->ij',v,e[:2]-host[:,:2]))
 c-=.5*abs(np.einsum('ijk,ilk->ijl',v,h)).sum(2)
 c-=.5*side*abs(v@M.T).sum(2)
 gaps=c.max(1)
 wall=min(e[:2].min(),W-e[:2].max())-side/r
 return dict(pairs=len(gaps),minimum=gaps.min(),wall=wall,side=side,xy=e[:2].tolist(),
             hits=[[int(i),gaps[i]] for i in np.flatnonzero(gaps<0)])
def audit(path,p):
 i,j=np.triu_indices(len(p),1)
 g=sat_pairs(p,p,i,j)
 v=verts(p);wall=min(v.min(),W-v.max())
 assert min(g.min(),wall)>1.4e-7
 z=audit_control(path,p,W)
 assert len(z['routes'])==4 and z['n']==len(p) and z['side']<=W
 z['sha256']=sha(path/z['file'])
 return dict(v20=z,minimum_gap=g.min(),minimum_diamond_gap=g[j>=34].min(),wall=wall,pairs=len(g))
def main():
 d=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
 assert set(changes.get(l,z)for l,z in oldmap['exact_uprights'])==set(CELLS)
 assert oldmap['sha']==pins['submission_13.csv']
 control,_=old.build()
 control[:34]=seats(W,False)
 q=patched(W)
 assert len(q)==50
 control_result=audit(d/'unchanged',control)
 treatment=audit(d/'changed',q)
 unchanged=q.copy();unchanged[:34]=seats(W,False)
 i,j=np.triu_indices(len(q),1);gap=sat_pairs(unchanged,unchanged,i,j)
 clashes=[[oldmap['exact_uprights'][x][0],int(y),z]for x,y,z in zip(i,j,gap)if z<0]
 assert {k for k,y,z in clashes}==set(changes)
 gauge=.896
 e=np.r_[[7.8414+.5*gauge,.1798-.5*gauge]@M,np.pi/4]
 test=faces(q,e,gauge);failed=faces(q,e,1.)
 assert test['minimum']>1.8e-4 and test['wall']>1e-4 and len(failed['hits'])>=3
 bound=zone(); free=sweep50(q)
 assert free['arcs']>0
 data=dict(board='15424b3',pins=pins,source=L,W=W,score_offer=False,
       old_indices=[k for k,z in oldmap['exact_uprights']],exchange=changes,unpaid_clashes=clashes,
       unchanged=control_result,paid=treatment,probe=test,unit=failed,capacity=bound,entry=free)
 (d/'receipt.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
 print('unchanged',control_result['v20']['side'],'paid',treatment['v20']['side'],treatment['minimum_diamond_gap'])
 print('clashes',clashes,'gauge',test,'unit',failed)
 print('leaves',bound['leaves'],free['total_leaves'],'cpu',process_time()-tick)
 assert process_time()-tick<100
if __name__=='__main__':main()

