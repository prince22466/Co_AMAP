"""n233: physical center-opening test with eight phase masks and half-turn folding."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=15.7731745930520376
L=15.7781745930520376
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else k)==v for k,v in pins.items())

# All poses use local frame U=(x+y-C)/sqrt2, V=(x-y)/sqrt2.
C=15.773168; D=np.sqrt(.5)
R=D*np.array([[1.,1.],[1.,-1.]])
def world(P):
    return np.c_[P[:,:2]@R+C/2,((np.pi/2-P[:,2])%(np.pi/2))-np.pi/4]
def flip(P):return P*np.array([-1.,-1.,1.])
def host():
    grain=np.array([[i,j,0.]for i in range(-3,4)for j in range(-3,4)])
    posts=np.array([[z*(C-n)*D,t,np.pi/4]for n in range(1,8)
          for t in (np.arange(n)*2+1-n)*D for z in (-1,1)])
    return np.r_[grain,posts,posts[:,[1,0,2]]]
H=host()
assert len(H)==161
T=(C-7)*D
TOOTH=np.arange(-3,4)*2*D
def support(t,a):
    # Last radial contact before each of seven outer teeth, and the wall.
    c,s=np.cos(a),np.sin(a)
    out=C*D-abs(t)-c
    z=.5+D*c
    d=t-TOOTH
    low=-np.inf*np.ones_like(d);high=-low
    for x,y in [(c,s),(-s,c),(D,D),(D,-D)]:
        if abs(x)<1.e-12:
            low[abs(y*d)>z-1.e-11]=np.inf
            continue
        p=(-z-y*d)/x;q=(z-y*d)/x
        low=np.maximum(low,np.minimum(p,q))
        high=np.minimum(high,np.maximum(p,q))
    return min(out,min(T+low[low<high-1.e-11],default=out))
def menu():
    # Identical local full-size rail menu before either register control.
    ts=sorted(set([i/4 for i in range(-20,21)]+[j*D for j in range(-7,8)]
                +[t+x for t in TOOTH for x in (-.51,.51)]))
    rows={}
    for t in ts:
        for slope in (0.,.125,-.125,1/3,-1/3,.75,-.75,1.):
            a=np.arctan(slope)
            rlo=3.5+.5*(np.cos(a)+abs(np.sin(a)))
            rhi=support(t,a)
            for tag,r in [('floor',rlo),('tooth',rhi),('low',4.),('high',5.),('end',abs(t))]:
                # A center falls in one of 2 sectors modulo a half turn.
                if r<3.99 or r>5.4 or r<abs(t)-1e-10:continue
                for x,y in [(r,t),(-t,r)]:
                    if x< -1e-10:x,y=-x,-y
                    if abs(x)<1e-10 and y<0:y=-y
                    rows.setdefault((round(x,10),round(y,10),slope),(x,y,a))
    return np.asarray(list(rows.values()))
def grids():
    p=(np.mgrid[-7:8,-7:8].reshape(2,-1).T)@R
    return np.array([p+[D*a*i,D*b*j]for a,b in [(.225,0),(.125,.055)]
                     for i in (-1,1)for j in(-1,1)])
GRID=grids()
def mask(P):
    # Strict interior, tie points conservatively unused. One 1,800-bit word/pose.
    result=[];tie=0
    for x,y,a in P:
        d=GRID-[x,y]; c,s=np.cos(a),np.sin(a)
        r=np.maximum(abs(c*d[:,:,0]+s*d[:,:,1]),abs(-s*d[:,:,0]+c*d[:,:,1]))
        inside=(r<.5-1e-5)
        tie+=int(np.sum(abs(r-.5)<=1e-5))
        result.append(int.from_bytes(np.packbits(inside.ravel(),bitorder='little'),'little'))
    return result,tie
def vec(h):return np.array([((h>>(225*i))&((1<<225)-1)).bit_count()for i in range(8)])
def merged(m):
    z=0
    for h in m:
        assert not z&h
        z|=h
    return z
def prepare(P):
    h,tie=mask(H);fixed=merged(h)
    assert not tie
    assert (vec(fixed)==[157]*4+[162]*4).all()
    # Full regular register diagnostic, not used as a seed.
    g,_=mask(np.array([[i,j,0.]for i in range(-5,6)for j in range(-5,6)]))
    assert (121-vec(merged(g))==[1]*4+[8]*4).all()
    m1,t1=mask(P);m2,t2=mask(flip(P))
    masks=[a|b for a,b in zip(m1,m2)]
    early=np.array([not bool((a|b)&fixed or a&b) for a,b in zip(m1,m2)])
    # Full-square wall and host test only after the vector screen.
    ids=np.flatnonzero(early)
    Q=P[ids]
    V=verts(world(Q))
    valid=(np.minimum(V,C-V).min((1,2))>=-1e-10)
    i,j=np.where(np.sum((Q[:,None,:2]-H[None,:,:2])**2,axis=2)<2.00001)
    valid[i[sat_pairs(Q,H,i,j)<-1e-5]]=False
    ok=np.zeros(len(P),bool);ok[ids[valid]]=True
    return masks,early,ok,fixed,(t1+t2)
def pairs(P,masks):
    # Candidate-pair masks tested before SAT; noninteracting far pairs need no test.
    n=len(P)
    neg=flip(P)
    G=[(1<<n)-1-(1<<i)for i in range(n)]
    nrej=nsat=nconf=0
    for Q in (P,neg):
        L=cKDTree(P[:,:2]).sparse_distance_matrix(cKDTree(Q[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
        i,j=L.row,L.col
        p=i<j;i=i[p];j=j[p]
        close=np.array([bool(masks[u]&masks[v])for u,v in zip(i,j)],bool)
        nrej+=int(close.sum());nsat+=int((~close).sum())
        close[~close]=sat_pairs(P,Q,i[~close],j[~close])< -1e-10
        nconf+=int(close.sum())
        for u,v in zip(i[close].tolist(),j[close].tolist()):
            G[u]&=~(1<<v)
            G[v]&=~(1<<u)
    return G,dict(mask_rejects=nrej,sat_checks=nsat,incompatibilities=nconf)
def bits(v):
    while v:
        z=v&-v
        yield z.bit_length()-1
        v-=z
def reduce_graph(G,P):
    # iterated open-neighborhood homomorphism
    piv=list(range(len(G)))
    trace=[len(piv)]
    while True:
        keep=[]
        for i in sorted(range(len(G)),key=lambda i:(-G[i].bit_count(),-abs(P[piv[i],2]),piv[i])):
            if not any((G[i]|G[j])==G[j] for j in keep):
                keep.append(i)
        if len(keep)==len(G):break
        piv=[piv[i]for i in keep];trace.append(len(keep))
        G=[sum(1<<j for j,k in enumerate(keep)if (G[i]>>k)&1)for i in keep]
    return np.asarray(piv),G,trace
def ranks(G,order):
 group=[]
 for i in order.tolist():
    for k,W in enumerate(group):
        if not (G[i]&W):group[k]|=1<<i;break
    else:group.append(1<<i)
 return group
def az(H):return np.arctan2(H[:,1],H[:,0])
def bins(G,Q):
    # deterministic azimuth rank cover, preserving geometry of this aperture
    p=az(Q)
    seq=(ranks(G,np.argsort((sign*p+q)%np.pi,kind='stable'))for sign in [1,-1] for q in np.arange(0,np.pi/2,.055))
    return min(seq,key=len)
def arc(G,V):
    changed=True
    while changed:
        changed=False
        for i,col in enumerate(V):
            left=col
            for v in bits(col):
                if not all(j==i or (G[v]&w)for j,w in enumerate(V)):left^=1<<v
            if left==0:return False
            if left!=col: V[i]=left;changed=True
    return True
def blocks(G,C):
 out=[]
 start=0
 for end in range(1,len(C)+1):
   if not arc(G,C[start:end]):
      out.append((start,end));start=end
 return out
def choose(G,M):
    # Greedy compatibility degree, marker credit as tie-breaker, then index.
    avail=(1<<len(G))-1
    seq=[]
    while avail:
        i=max(bits(avail),key=lambda j:((G[j]&avail).bit_count(),-M[j].bit_count(),-j))
        seq.append(i);avail&=G[i]
    # At most one explicit whole-pair to two-whole-pair augmentation.
    for old in seq:
        rest=[z for z in seq if z!=old]
        Q=(1<<len(G))-1
        for z in rest:Q&=G[z]
        for a in bits(Q):
            if Q&G[a]:return rest+[a,next(bits(Q&G[a]))]
    return seq

def witness(out,Y):
    # Keep unit sides. Only centers move by less than 10^-5.
    X=world(Y)
    Z=np.c_[X[:,:2]*(1+2.5e-7)+1.e-6,X[:,2]]
    assert np.max(np.linalg.norm(Z[:,:2]-X[:,:2]-(W-C)*.5,axis=1))<5e-6
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert p.min()>2e-7 and wall>2e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Y) and len(rec['routes'])==4 and rec['side']<W
    hit,ties=mask(np.c_[(Z[:,:2]-W/2)@R,Y[:,2]])
    credit=len(Y)-vec(merged(hit))
    return dict(n=len(Z),pairs=len(i),min_raw=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']),guarded_credits=credit.tolist(),marker_ties=ties,
        upright=int((abs(Z[:,2])<1e-8).sum()),diagonal=int((abs(abs(Z[:,2])-np.pi/4)<1e-8).sum()))
def main(out):
    P=menu()
    M,a,b,f,ties=prepare(P)
    report=dict(pins=pins,reference=L,material=W,nominal=C,target=233,
                center=49,axial=112,entering_pairs_needed=36,
                host_credits=(161-vec(f)).tolist(),remaining_grid_hits=(225-vec(f)).tolist(),
                all_marker_ties=ties)
    for name,arm in [('single',abs(P[:,0]-np.rint(P[:,0]))<1e-8),('both',np.ones(len(P),bool))]:
        ids=np.flatnonzero(arm&b);Q=P[ids]
        masks=[M[i]for i in ids]
        G,why=pairs(Q,masks)
        cover=bins(G,Q)
        assert sum(cover)==(1<<len(G))-1 and sum(k.bit_count()for k in cover)==len(G)
        for group in cover:assert all(not (G[i]&group)for i in bits(group))
        dead=blocks(G,cover)
        cap=len(cover)-len(dead)
        assert cap<36
        piv,E,trace=reduce_graph(G,Q)
        basic=choose(G,masks)
        small=piv[choose(E,[masks[i] for i in piv])].tolist()
        selected=max((basic,small),key=lambda z:(len(z),-sum(masks[i].bit_count()for i in z)))
        assert len(selected)<=cap
        assert all((G[i]>>j)&1 for i in selected for j in selected if i!=j)
        sel=ids[selected];T=P[sel]
        Y=np.r_[H,T,flip(T)]
        keep=witness(out/name,Y)
        delta=abs(T[:,:2]-np.rint(T[:,:2]))>1e-7
        old=np.logical_and(~delta.any(1),abs(T[:,2])<1e-8)
        prior=int(np.sum(old&(np.max(abs(T[:,:2]),axis=1)<4.5)))
        score=len(Y)-vec(merged([M[k]for k in sel])|f)
        assert score.tolist()==keep['guarded_credits']
        report[name]=dict(menu=int(arm.sum()),after_marker=int((arm&a).sum()),legal_options=len(ids),
            candidate_pairs=why,cover_sizes=[k.bit_count()for k in cover],empty_blocks=dead,
            finite_pair_bound=cap,finite_count_bound=161+2*cap,domination_trace=trace,
            greedy_counts=[len(basic),len(small)],occupied_ids=sel.tolist(),paid_pairs=T.tolist(),
            retained_inner_ring=2*prior,fractional_axes=(2*delta.sum(0)).tolist(),
            fractional_both=int(2*delta.all(1).sum()),result=keep)
        print(name,len(Y),score,len(cover),dead,cap,keep['v20']['side'],keep['min_sat'],keep['min_wall'],
            report[name]['fractional_axes'],report[name]['fractional_both'],keep['upright'],keep['diagonal'],2*prior)
    path=out/'receipt.json'
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

