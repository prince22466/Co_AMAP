"""Two grain fronts physically rooted at one new common key; no fitter."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=9.8338152699482707
LREF=9.8388152699482707
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (86,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(86)
L0=9.8205354074967484
C=9.833809; d=C-L0
top=[*range(28,62),73,75,77,79,81]
up=[62,63,64,65,66,68,69]
right=[67,83,85,84]
Q=q.copy()
Q[top,:2]+=d
Q[up,1]+=d
Q[right,0]+=d
RLS=[17,70,71,72,73,74,75,21,24,76,78,79,77]
K=np.array([[3.5,3.5,0.]])

A=np.delete(Q,RLS,0)
H=np.r_[A,K]
def menu():
    # Fixed geometric fringing: every local coordinate inherits a donor
    # center phase, or an exact axial support phase, or one pitch along either.
    pool=[]
    for a in [0.,q[5,2],q[21,2],-q[5,2],-q[21,2],np.pi/4]:
        c,s=np.cos(a),np.sin(a)
        R=np.array([[c,-s],[s,c]])
        I=np.r_[Q[RLS], K]
        F=I[:,:2]@R
        T=.5*(1+abs(np.sin(I[:,2]-a))+abs(np.cos(I[:,2]-a)))
        y=np.concatenate([F,F+T[:,None],F-T[:,None],F+1,F-1,F[-1:]+T[-1]+1,F[-1:]-T[-1]-1])
        sides=[np.unique(np.round(x,9),return_index=True)[1]for x in y.T]
        u,v=np.meshgrid(y[sides[0],0],y[sides[1],1])
        P=np.c_[u.ravel(),v.ravel()]@R.T
        P=P[((P>=2.)&(P<=6.8)).all(1)]
        Z=np.c_[P,np.full(len(P),a)]
        I=cKDTree(Z[:,:2]).sparse_distance_matrix(cKDTree(H[:,:2]),np.sqrt(2)+1e-8,output_type='coo_matrix')
        keep=np.ones(len(Z),bool)
        keep[I.row[sat_pairs(Z,H,I.row,I.col)<-1e-10]]=False
        pool.append(Z[keep])
    P=np.vstack(pool)
    return P[np.sort(np.unique(np.round(P,9),axis=0,return_index=True)[1])]
def sparse(P):
    C=np.ones((len(P),len(P)),bool)
    np.fill_diagonal(C,False)
    E=np.zeros_like(C)
    T=cKDTree(P[:,:2])
    for start in range(0,len(P),128):
        Y=P[start:start+128,:2]
        U=cKDTree(Y).sparse_distance_matrix(T,np.sqrt(2)+1e-8,output_type='coo_matrix')
        i,j=U.row+start,U.col
        keep=i<j;i=i[keep];j=j[keep]
        g=sat_pairs(P,P,i,j)
        reject=g< -1e-10
        a,b=i[reject],j[reject]
        C[a,b]=C[b,a]=False
        hit=abs(g)<1e-9
        a,b=i[hit],j[hit]
        E[a,b]=E[b,a]=True
    gap=sat_pairs(P,K,np.arange(len(P)),np.zeros(len(P),int))
    root=(abs(gap)<1.e-9)
    return C,E,root

def bits(v):
    while v:
        z=v&-v
        yield z.bit_length()-1
        v-=z
def bitvec(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def bank(mask,G,E,R):
    frontier={0:(R&mask,mask)}
    for size in range(1,10):
        F={}
        for w,(N,T)in frontier.items():
            for i in bits(N&T):
                v=w|(1<<i)
                if v not in F:F[v]=(N|E[i],T&G[i])
        yield F
        if not F:return
        frontier=F
def start(P):
    c,e,r=sparse(P)
    G=list(map(bitvec,c));E=list(map(bitvec,e));R=bitvec(r)
    A0=P[:,0]<P[:,1]
    L,RB=[list(bank(bitvec(arm),G,E,R))for arm in (A0,~A0)]
    return c,e,r,G,E,R,A0,L,RB
def merit(P,e,r):
    n=np.min(abs(P[:,:2]-3.5),1)
    # count noncorner interface contacts, distinct oblique seats, contacts.
    faces=(r & (n<.9))
    def score(w):
        ids=list(bits(w))
        return (int(faces[ids].sum()),int((abs(P[ids,2])>.01).sum()),
            int(e[np.ix_(ids,ids)].sum()),-w)
    return score
def matched(P,e,G,E,R,L,RB,score):
    # For each left registration, require compatibility at every single
    # right growth step. Cache by boundary exposure mask; the right growth
    # inside that mask can only lose candidates, never gain one.
    right=bitvec(P[:,0]>=P[:,1])
    counts={}
    def allowed(w):
        V=right
        for i in bits(w): V&=G[i]
        return V
    best=-1; chosen=None;score0=None
    for m in range(len(L)-1,0,-1):
        if m+len(RB)-1<best:break
        row={}
        for w in L[m-1]:
            V=allowed(w)
            row.setdefault(V,[]).append(w)
        # Distinct available sets are the boundary interfaces.
        for V,wing in row.items():
            need=max(1,best-m)
            z=0;ys=[]
            for n in range(len(RB)-1,need-1,-1):
                ys=[q for q in RB[n-1]if (q&V)==q]
                if not ys:continue
                z=n;break
            if not z:continue
            counts[m,z]=counts.get((m,z),0)+len(wing)*len(ys)
            if m+z<best:continue
            x=max(wing,key=score);y=max(ys,key=score)
            norm=(m+z,min(m,z),score(x)[0]+score(y)[0],score(x)[1]+score(y)[1],score(x)[2]+score(y)[2],-x,-y)
            if score0 is None or norm>score0:
                best=m+z;chosen=x,y;score0=norm
    return chosen,counts
def salvage(x,y,G,L,RB):
    # Return two outcomes: highest physically compatible count even if
    # connectivity is lost, and highest retaining both rooted growth chains.
    def sub(v):
        b=v
        while b:
            yield b;b=(b-1)&v
    best=(-1,0,0);link=(-1,0,0)
    for x1 in sub(x):
        M=y
        for i in bits(x1):M&=G[i]
        for y1 in sub(M):
            a=x1.bit_count();b=y1.bit_count()
            rank=(a+b,x1,y1)
            best=max(best,rank)
            if x1 in L[a-1] and y1 in RB[b-1]:link=max(link,rank)
    return best,link

def audit(out,X):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+3.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert raw.min()>-1e-10 and p.min()>2.e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))

def growth(P,E,R,w):
    used=0;order=[]
    while w:
        options=[]
        for i in bits(w):
            if (R>>i)&1:options.append((-1,i))
            elif E[i]&used:options.append((next(bits(E[i]&used)),i))
        if not options:break
        parent,i=min(options)
        hit=(K[0] if parent<0 else P[parent])
        g=sat_pairs(P,np.array([hit]),np.array([i]),np.array([0]))[0]
        assert abs(g)<1e-9
        order.append((i,parent,float(g)))
        used|=1<<i
        w^=1<<i
    return order
def main(out):
    assert len(q)==86 and abs(verts(q).max()-L0)<1e-10
    assert len(H)==74
    assert list(np.flatnonzero(sat_pairs(K,Q,np.zeros(86,int),np.arange(86))<-1e-10))==[21,74]
    P=menu()
    c,e,r,G,E,R,A0,L,RB=start(P)
    assert len(L[-1])==len(RB[-1])==0
    score=merit(P,e,r)
    x,y=[max(f,key=score)for f in [L[-2],RB[-2]]]
    best,linked=salvage(x,y,G,L,RB)
    chosen,counts=matched(P,e,G,E,R,L,RB,score)
    nonempty={str(i)+'+'+str(j):v for (i,j),v in counts.items() if i+j==sum(w.bit_count()for w in chosen)}
    conflict=[]
    for i in bits(x):
        for j in bits(y):
            if not c[i,j]:
                gap=sat_pairs(P,P,np.array([i]),np.array([j]))[0]
                conflict.append([i,j,gap])
    data=dict(input_pins=pins,reference=LREF,material=W,nominal=C,source_width=L0,
        released=RLS,nominal_key=K[0].tolist(),hits=[21,74],shift=d,
        held=74,owed=13,catalog=len(P),bearings=np.unique(P[:,2]).tolist(),
        left_catalog=int(A0.sum()),right_catalog=int((~A0).sum()),
        touch_edges=int(e.sum()//2),key_contacts=int(r.sum()),
        left_states_by_count=list(map(len,L)),right_states_by_count=list(map(len,RB)),
        conflicts=conflict,top_combinations=nonempty,
        raw_independent_demand=len(H)+x.bit_count()+y.bit_count(),
        controls={name:audit(out/name,V) for name,V in [('source',q),('registered',Q),('key',H)]},
        generated={})
    for name,lw,rw in [('left_only',x,0),('right_only',0,y),('late',best[1],best[2]),
                       ('late_linked',linked[1],linked[2]),('joint',*chosen)]:
        assert not lw&rw
        lo=growth(P,E,R,lw);ro=growth(P,E,R,rw)
        ids=list(bits(lw))+list(bits(rw))
        X=np.r_[H,P[ids]]
        if name!='late':assert len(lo)+len(ro)==len(ids)
        if name=='joint':
            # Witness both roots before growing the next layer on either side.
            T=H.copy()
            for k in range(max(len(lo),len(ro))):
                for steps in (lo,ro):
                    if k>=len(steps):continue
                    i=steps[k][0]
                    g=sat_pairs(P,T,np.full(len(T),i),np.arange(len(T)))
                    assert g.min()>-1e-10
                    T=np.vstack([T,P[i]])
        physical=audit(out/name,X)
        data['generated'][name]=dict(left_ids=list(bits(lw)),right_ids=list(bits(rw)),
            nominal_seats=P[ids].tolist(),left_order=lo,right_order=ro,
            unrooted=len(ids)-len(lo)-len(ro),debt=87-len(X),physical=physical)
        print(name,len(X),len(lo),len(ro),physical['v20']['side'],physical['min_sat'])
    path=out/'receipt.json'
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    print(nonempty,sha(path),'CPU',process_time()-tick)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

