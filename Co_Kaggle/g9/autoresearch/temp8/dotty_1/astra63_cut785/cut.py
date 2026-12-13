"""n785 anchored simultaneous x/y cut, distinct-label MIS and literal witnesses."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib,itertools
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,intra,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=27.5091626
L=27.5118391340573894
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
src=[r for r in csv.DictReader(baseline.open()) if r['n']=='785']
assert [int(r['square_id'])for r in src]==list(range(785))
A=np.array([[float(r[k])for k in ('x','y','angle')]for r in src])
origin=verts(A).min((0,1))
D=verts(A).max((0,1))-origin
A[:,:2]-=verts(A).min((0,1))
np.set_printoptions(precision=7,suppress=True,linewidth=150)
N=len(A)
off=np.array([[0,0],[-1,0],[0,-1],[-1,-1]])
def graph(min_gap=2.e-14,eps=1.e-10):
    Q=np.repeat(A,4,0)
    Q[:,:2]+=np.tile(off,(N,1))
    v=verts(Q);wall=np.minimum(v.min((1,2)),W-v.max((1,2)))
    keep=np.flatnonzero(wall>=-eps)
    P=Q[keep]
    i,j=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray').T
    gap=sat_pairs(P,P,i,j)
    bad=(gap < min_gap)|(keep[i]//4==keep[j]//4)
    E=np.column_stack([i[bad],j[bad]])
    return P,keep,E,Q,wall,gap
P,keep,E,Q,wall,gap=graph()

from scipy.sparse import coo_array,csr_matrix
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
def cliques(E):
    n=len(P)
    ne=[0]*n
    for i,j in E.tolist():ne[i]|=1<<j;ne[j]|=1<<i
    def bits(p):
        while p:
            b=p&-p;p^=b
            yield b.bit_length()-1
    def bk(head,p,x):
        if not (p|x):yield list(bits(head));return
        k=max(bits(p|x),key=lambda j:(ne[j]&p).bit_count())
        q=p&~ne[k]
        while q:
            b=q&-q;q^=b
            r=ne[b.bit_length()-1]
            yield from bk(head|b,p&r,x&r)
            p^=b;x|=b
    for j in range(n):
        yield from bk(1<<j,ne[j]&~((2<<j)-1),ne[j]&((1<<j)-1))
def rows(E):
    C=list(cliques(E))
    ii=np.repeat(np.arange(len(C)),list(map(len,C)));jj=np.concatenate(C)
    return csr_matrix((np.ones(len(jj)),(ii,jj)),shape=(len(C),len(P))),C
M,C=rows(E)

def straight(P):
    h=hv(P)[:,None]
    lo=P[:,:2]-h;hi=P[:,:2]+h
    def phase(b):
        cuts=np.unique(np.clip(np.r_[0.,W,hi[:,b],lo[:,b]-1.],0,W))
        fits=((lo[:,b,None]>=cuts+1-1e-10)|(hi[:,b,None]<=cuts+1e-10))
        return cuts,fits
    x,a=phase(0);y,b=phase(1)
    z=a.T.astype(float)@b.astype(float)
    i,j=np.unravel_index(np.argmax(z),z.shape)
    s=np.flatnonzero(a[:,i]&b[:,j])
    return s*4+(lo[s,0]>=x[i]+1-1e-10)+2*(lo[s,1]>=y[j]+1-1e-10),[x[i],y[j]],z.shape


def solve():
    # Disable presolve; correctness of the lower witness depends only on
    # directly checked geometry and of upper bound on the separate clique audit.
    res=milp(-np.ones(len(P)),integrality=np.ones(len(P)),bounds=Bounds(0,1),constraints=LinearConstraint(M,-np.inf,1.),options=dict(threads=1,time_limit=30,mip_rel_gap=0,presolve=False))
    assert res.x is not None
    h=keep[res.x>.5]
    assert len(h)==729 and (M@(res.x>.5)).max()==1
    return h

from decimal import Decimal as Dec,getcontext
from autoresearch.common.geometry import save_candidates,groups
from autoresearch.common.score_official import verify
import io,pandas as pd
def raw(d,h):
    getcontext().prec=60
    # Exact original input texts plus integer anchor, translated together
    # by -origin + 0.00000045. No dilation, bearing or unit size edits.
    shift=[Dec('0.00000045')-Dec(repr(float(t)))for t in origin]
    z=[]
    for q in h:
        a=src[q//4]
        z.append([str(Dec(a[k])+shift[i]+int(off[q%4,i]))for i,k in enumerate(('x','y'))]+[a['angle']])
    path=d/'literal.csv'
    save_candidates(path,{len(h):z})
    [(n,direct)]=list(groups(path));assert n==729
    B={'decimal':direct,'python':[[repr(float(x))for x in r]for r in direct]}
    for label,mode in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        v=pd.read_csv(path,float_precision=mode).to_csv(index=False)
        B[label]=list(map(tuple,pd.read_csv(io.StringIO(v),dtype=str)[['x','y','angle']].to_numpy()))
    receipts={}
    for k,b in B.items():
        p=np.array(b,float);v=verts(p)
        gap=intra(p);r=verify((n,b))
        assert gap>1e-14 and r[2] is not None and float(r[2])<W and v.min()>0 and v.max()<W
        receipts[k]=dict(v20=r,sat=gap,wall=min(v.min(),W-v.max()))
    return dict(file=path.name,sha256=sha(path),n=n,side=max(float(r['v20'][2])for r in receipts.values()),routes=receipts)

def arm(d,h):
    d.mkdir(parents=True,exist_ok=True)
    mask=np.isin(keep,h)
    assert len(h)==len(set(h//4))==mask.sum()==729
    assert (M@mask).max()==1 and not mask[E].all(1).any()
    assert wall[h].min()>=0 and np.array_equal(A[h//4,2],Q[h,2])
    q=Q[h];i,j=np.triu_indices(len(h),1)
    g=sat_pairs(q,q,i,j)
    assert g.min()>2e-14
    w=raw(d,h)
    # Optional guard after the discrete choice; witnesses above are already valid.
    t=q.copy();t[:,:2]=(t[:,:2]-(D-1)*.5)*(1.+3e-8)+W*.5
    v=verts(t);guardgap=sat_pairs(t,t,i,j)
    assert min(v.min(),W-v.max())>9e-8 and guardgap.min()>2.9e-8
    rr=audit_control(d,t,W)
    assert rr['n']==729 and len(rr['routes'])==4 and rr['side']<W
    rr['sha256']=sha(d/rr['file'])
    inversions=[]
    for k in range(2):
        a=h[(h>>k)%2==1];b=h[(h>>k)%2==0]
        if len(a)and len(b):
            u=a[np.argmin(A[a//4,k])];z=b[np.argmax(A[b//4,k])]
            if A[u//4,k]<A[z//4,k]:
                inversions.append(dict(axis=k,shifted=int(u//4),left_unshifted=int(z//4),
                                       backwards_distance=A[z//4,k]-A[u//4,k]))
    return dict(n=len(h),pairs=len(g),raw_numpy_gap=g.min(),guarded_numpy_gap=guardgap.min(),
        choices=np.bincount(h%4,minlength=4).tolist(),anchor_ids=h.tolist(),
        omitted=sorted(set(range(785))-set(map(int,h//4))),inversions=inversions,
        tilted_above_1e_7=int(np.sum(abs(q[:,2])>1e-7)),literal=w,guarded=rr)
def graph_info(E,cut):
    u,v=keep[E.T];gr=sat_pairs(Q,Q,u,v)
    dup=u//4==v//4;below=gr<cut
    assert np.all(dup|below)
    return dict(edges=len(u),duplicate=int(sum(dup)),below_gap=int(sum(below)),
        both=int(sum(dup&below)),threshold=cut,edge_hash=hashlib.sha256(
          np.array(sorted(zip(np.minimum(u,v),np.maximum(u,v))),dtype='<i4').tobytes()).hexdigest())

def main():
    pkg=Path(__file__).parent
    target=Path(sys.argv[1])if len(sys.argv)>1 else pkg
    strict=np.array(json.loads((pkg/'selected.json').read_text()))
    h=solve() if '--solve'in sys.argv else strict
    if '--solve'in sys.argv:print('Identical solver support:',np.array_equal(strict,h))
    s,f,m=straight(A)
    assert len(s)==729
    p2,k2,e2,_,_,_=graph(-1.e-10)
    assert np.array_equal(k2,keep)
    data=dict(board='4cf3b97',pins=pins,source_width=max(D),origin=origin.tolist(),
        gate=W,incumbent=L,offsets=off.tolist(),candidates=len(Q),wall_valid=len(keep),
        nearest_wall_rejection=max(wall[wall<-1e-10]),
        optimistic=graph_info(e2,-1e-10),strict=graph_info(E,2e-14),
        maximal_cliques=len(C),clique_histogram=np.bincount(list(map(len,C))).tolist(),
        simultaneous_cuts=f,simultaneous_shape=m,straight=arm(target/'straight',s),
        free=arm(target/'free',h),same_labels=len(set(h//4)&set(s//4)),
        same_anchors=len(set(h)&set(s)),
        coincident_poses_1e_8=int(sum(cKDTree(Q[s]).query(Q[h])[0]<1e-8)),
        score_offer=False)
    assert len(data['free']['inversions'])==2
    (target/'receipt.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print({k:data[k]for k in ('strict','optimistic','same_labels','same_anchors','coincident_poses_1e_8')})
    for k in ('straight','free'):
        a=data[k]
        print(k,a['n'],a['literal']['side'],a['guarded']['side'],a['choices'],a['inversions'])
    print('cpu',process_time()-tick)
    assert process_time()-tick<60
if __name__=='__main__':main()

