"""190: compensated cardinal contacts. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
import math
def locate(p):return Path(__file__).resolve().parent.parent/str(p).removeprefix("dotty_1/") if str(p).startswith("dotty_1/") else Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={
'dotty_1/ultra_58_phasehub/core.py':'ac7fe77343f83d416f039217b9d6f405d9f80779deca3cbbbaa02bd111a5a410',
'dotty_1/ultra_318/strike.py':'ceb3186e5c26cc69174885103dd1a576eba2900e6eb0de64d2560a6ae14e6eeb',
'autoresearch/common/official_v20.ipynb':V20,
'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093'
}
assert all(sha(k) in (v,"378e4e130a7b6c2d61bfb53fa43696328418ec82562cc411bc44b1e1b9e11df9" if k=="dotty_1/ultra_58_phasehub/core.py" else v) for k,v in pins.items())
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))

from itertools import product
from math import atan,pi
from functools import lru_cache
import resource
r=7/math.sqrt(2)
# D = distance down from top wall, A folded role bearing in (x,D).
def h(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))
@lru_cache(maxsize=256)
def normals(a,b,j):
    t=np.array([a,a+pi/2,b,b+pi/2])
    u,v=np.cos(t),np.sin(t)
    if j:u,v=v,u
    keep=np.abs(u)>1.e-10
    return (.5+h(a-b))/np.abs(u[keep]),v[keep]/u[keep]
def along(a,b,perp,j=0):
    # For a relative displacement (d,t), projections on each axis must
    # all lie strictly between support limits for there to be collision.
    A,B=normals(a,b,j)
    p=-perp[...,None]*B
    l,u=np.max(p-A,axis=-1),np.min(p+A,axis=-1)
    if a==0. or b==0.:
        skip=abs(perp)>=.5+h(a-b)-1e-10
        l=np.where(skip,10.,l);u=np.where(skip,-10.,u)
    return l,u
def push(X,Y,T,b,t,j):
    z=[along(a,b,t-(x if j else y),j)for x,y,a in zip(X,Y,T)]
    lo,hi=np.array(z).transpose(1,0,2)
    return ((X if not j else Y)+np.where(hi>lo+1e-10,hi,-1e9)).max(axis=0)
def seq():
    # 16 angle seeds; no donor or target poses
    for theta,beta,s in product([atan(1/16),atan(1/9),atan(1/5),atan(3/8)],
                                [atan(2/9),atan(4/9)],[-1,1]):
        yield theta,s*beta
def options(a,b):
    # Unequal two-wall clamps. C,D contact the exposed lower envelope
    # at selected x, then the wings E,F contact the exposed lateral
    # envelope at selected depth. Includes explicit upright ablation.
    dx=along(a,b,np.asarray(h(b)-h(a)))[1]
    u,v=np.indices((7,7)).reshape(2,-1)
    za,zb=h(a),h(b)
    K=u*0.+1
    xx=np.array([-dx*K/2,dx*K/2])
    yy=np.array([K*za,K*zb])
    for c,d in [(a,b),(-b,-a),(-a,-b),(b,a)]:
        xc=xx[0]+(u-3)/8;xd=xx[1]+(v-3)/8
        yc=push(xx,yy,(a,b),c,xc,1);yd=push(xx,yy,(a,b),d,xd,1)
        lo,hi=along(c,d,yd-yc)
        sel=(xd-xc>=hi-1e-9)&(yc>h(c))&(yd>h(d))
        X0=np.array([*xx,xc,xd])[:,sel];Y0=np.array([*yy,yc,yd])[:,sel]
        if not X0.size:continue
        for e,f in [(-a,-b),(b,a),(0.,0.)]:
            T=(a,b,c,d,e,f)
            X=np.repeat(X0,25,axis=1);Y=np.repeat(Y0,25,axis=1)
            p,q=np.indices((5,5)).reshape(2,-1)
            ze=np.tile(np.array([h(e),.93,1.56,2.13,2.42])[p],X0.shape[1])
            zf=np.tile(np.array([h(f),.93,1.56,2.13,2.42])[q],X0.shape[1])
            xe=-push(-X,-Y,T[:4],e,-ze,0)
            xf=push(X,Y,T[:4],f,zf,0)
            X=np.array([*X,xe,xf]);Y=np.array([*Y,ze,zf])
            live=(xe<-0.75)&(xf>.75)
            # At least one real contact for each outside support.
            if live.any():yield T,X[:,live],Y[:,live]
def freepose(T,X,Z,b):
    # Full wall-and-core compatibility intervals for each rigid handoff.
    # clip by central diamond obstacle radius r using x+y extrema near tip.
    H=h(np.array(T))[:,None]
    reach=b-4-H
    lo=(-reach-X).max(0);hi=(reach-X).min(0)
    # relative x clearances at world y=b-z. Expanded convex diamond.
    # Separating axes: two diamond axes, two square axes.
    L=[];R=[]
    for a,x,z in zip(T,X,Z):
        # local (x,z) core center (0,b), rotated square side 7.
        normals=np.array([a,a+pi/2,pi/4,-pi/4])
        support=h(a-normals)+7*h(pi/4-normals)
        uy=np.sin(normals);ux=np.cos(normals)
        fc=(z-b)[:,None]*uy
        ok=np.abs(ux)>1e-10
        io=(abs(fc[:,~ok])<support[~ok]-1e-10).all(1)
        D=-fc[:,ok]/ux[ok]
        l=np.max(D-support[ok]/abs(ux[ok]),axis=1)
        g=np.min(D+support[ok]/abs(ux[ok]),axis=1)
        L.append(np.where(io,l-x,10));R.append(np.where(io,g-x,-10))
    return lo,hi,np.array(L),np.array(R)
def candidates(T,X,Z,b):
    lo,hi,L,R=freepose(T,X,Z,b)
    # each interval endpoint is a true obstacle support; also sample
    # two-sided near central and few equal-node proposals.
    mids=np.linspace(0,1,7)
    U=np.concatenate([L,R,lo+(hi-lo)*mids[:,None]],axis=0)
    ok=(U>=lo-1e-9)&(U<=hi+1e-9)
    for l,r0 in zip(L,R):
        ok&=~((U>l+1e-9)&(U<r0-1e-9))
    U=np.where(ok,U,10);U.sort(axis=0)
    mask=(U<9)&(np.diff(U,axis=0,prepend=-10)>1e-8)
    p,q=np.where(mask)
    return X[:,q]+U[p,q],Z[:,q]

def check(T,X,Z,b):
    # All pairs and posed walls, all solid core axes.
    tol=1e-8
    for i,j in zip(*np.triu_indices(6,1)):
        lo,hi=along(T[i],T[j],Z[j]-Z[i])
        dx=X[j]-X[i]
        assert ((dx<=lo+tol)|(dx>=hi-tol)).all()
    lo,hi,L,R=freepose(T,X,Z,b)
    assert (lo<=tol).all() and (hi>=-tol).all()
    assert ((L>=-tol)|(R<=tol)).all()
    assert (Z>=h(np.array(T))[:,None]-tol).all()
    assert (Z<=4-h(np.array(T))[:,None]+tol).all()
def pay(T,X,Z,b,return_rows=False):
    """Pay actuator debt using exact fixed-depth axial ranks, all four.
    A strictly interior x lies inside the Minkowski obstruction interval.
    Translate the next unit to coordinate just after each skipped interval.
    """
    cap=int((2*(b-4))//1)
    J=Z.shape[1]
    result=np.zeros((4,J),int);allrows=[]
    for i in range(4):
        z=i+.5
        cuts=np.array([along(angle,0.,z-Z[k])for k,angle in enumerate(T)])
        L,R=cuts.transpose(1,0,2)+X
        d=r-b+z+1
        L=np.r_[L,np.full((1,J),-d)]
        R=np.r_[R,np.full((1,J),d)]
        ids=L.argsort(axis=0)
        U=np.take_along_axis(L,ids,axis=0)
        V=np.take_along_axis(R,ids,axis=0)
        bound=b-4.5
        p=np.full(J,-bound)
        cols=[]
        # For each obstacle, take as many seats as possible before it.
        for u,v in zip(U,V):
            ub=np.minimum(u,bound)
            n=np.floor(ub-p+1.+1.e-9).astype(int).clip(0,cap)
            result[i]+=n
            if return_rows:
                assert J==1
                cols.extend([float(p[0])+k for k in range(n[0])])
            p=p+n
            p=np.where((v>u+1e-9)&(p>u+1e-9),np.maximum(p,v),p)
        n=np.floor(bound-p+1+1e-9).astype(int).clip(0,cap)
        result[i]+=n
        if return_rows:
            cols.extend([float(p[0])+k for k in range(n[0])])
            allrows.extend([[x,z,0.]for x in cols])
    return np.array(allrows) if return_rows else result

def calibration(b):
    xb=b-4.5
    return np.array([[s*(xb-i),j+.5,0.]for j in range(4)for s in (-1,1)
          for i in range(3-(s>0))if i+j<=3])
def loss(Q,T,X,Z):
    out=[]
    for y in range(4):
        z=y+.5
        a=np.array([along(c,0.,z-Z[k])for k,c in enumerate(T)])
        L,U=a.transpose(1,0,2)+X
        for x in Q[Q[:,1]==z,0]:
            out.append(((x>L+1e-9)&(x<U-1e-9)).any(0))
    return np.array(out).sum(0)
def contacts(Q):
    n=len(Q);i,j=np.triu_indices(n,1)
    g=sat_pairs(Q,Q,i,j)
    assert np.min(g)>-1e-8
    C=np.where(g<1e-8)[0]
    arcs=np.c_[i[C],j[C]].tolist()
    assert [0,1] in arcs
    for v in range(2,6):assert any(l==v and k<(2 if v<4 else 4)for k,l in arcs)
    return arcs
def local(T,x,z):
    return np.column_stack((x,z,T))
def select(a,b,L):
    b0=L/2
    host=calibration(b0)
    assert len(host)==16
    saved={}; bins=np.zeros((2,17),dtype=int);nbatch=0
    for layer,(T,X,Y) in enumerate(options(a,b)):
        x,z=candidates(T,X,Y,b0)
        if not x.size:continue
        check(T,x,z,b0)
        length=len(x[0]); n_req=4 if T[-1]==0. else 6
        nbatch+=length
        AB=loss(host,T[:2],x[:2],z[:2]);ABCD=loss(host,T[:4],x[:4],z[:4])
        charge=loss(host,T,x,z)
        rows=pay(T,x,z,b0)
        n=6+rows.sum(0)
        assert np.min(n+charge)>=22
        bins[int(n_req==6)]+=np.bincount(n,minlength=17)
        spans=h(np.array(T))[:,None]
        area=(x+spans).max(0)-(x-spans).min(0)
        area*=np.max(z+spans,axis=0)
        compact=np.rint(area*1e8).astype(int)
        # Both policies score identical trial sets in one pass. Neither
        # can transfer a role or CPU budget from another start.
        for mode,score in [('sequential',(-AB,-ABCD,-charge,-compact)),
                           ('oldset',(-charge,-compact)),
                           ('joint',(n,-charge,-compact))]:
            idx=np.arange(length)
            for s in score:
                v=s[idx]
                idx=idx[v==v.max()]
            j=int(idx[0])
            key=tuple(int(s[j])for s in score)+(-layer,-j)
            role=(n_req,mode)
            if role in saved and saved[role][0]>=key:continue
            R=local(T,x[:,j],z[:,j])
            saved[role]=(key,R,dict(layer=layer,index=j,cost=int(charge[j]),
                                       n=int(n[j]),debt=[int(AB[j]),int(ABCD[j]),int(charge[j])],fills=rows[:,j].tolist()))
    answers={}
    for (number,mode),(key,R,info) in saved.items():
        X=R[:,0:1];Z=R[:,1:2]
        free=pay(tuple(R[:,2]),X,Z,b0,True)
        actual=np.r_[R,free]
        assert len(actual)==info['n']
        clashes=(sat(host,R)<-1e-9).any(1)
        assert int(clashes.sum())==info['cost']
        old=host[~clashes]
        match=(abs(old[:,None,:]-free[None,:,:]).max(2)<1e-9).any(1)
        info.update(knot=R.tolist(),contacts=contacts(R),rebuilds=free.tolist(),
                    dropped=np.flatnonzero(clashes).tolist(),survivors=len(old),
                    reshuffled=int((~match).sum()),billed_additions=len(free)-len(old))
        assert not (sat(free,R)<-1e-8).any()
        answers[str(number)+'_'+mode]=(actual,info)
    return answers,bins

def gate():
    """Exact rational bounds for inequalities in README (no geometry masks)."""
    from fractions import Fraction as F
    rho=F(14142135,10**7)
    chi=F(14142136,10**7)
    assert rho*rho<2<chi*chi
    # Certify a 3.4915 half-width solid exclusion in local coordinates.
    assert (F('.496')+F('.002')*chi)*(1+F('.002'))<F('.5')
    assert F('.006')>F('.004')*chi
    assert F('.012')*chi/2<F('.0085')
    table={}
    for mode,h0,g in [('exact',F('3.5'),F(0)),
                     ('translated',F('3.5'),F('.024')),
                     ('independent',F('3.4915'),F('.014'))]:
        rmin=h0*rho;rmax=h0*chi
        assert rmin-2*g>4
        assert rmax+2*g<5
        a=6*(7-rmin+g)+9+g*g
        assert a<22
        slack=5*(5-rmin)+6*g
        assert slack<1
        cost=3-2*rho
        assert 21*cost+slack<4
        cap=[int(cost*k+slack) for k in range(22)]
        assert all(w<=3 for w in cap)
        table[mode]=dict(area_upper=str(a),central_slack_upper=str(slack),
                         gain_argument_21=str(slack+21*cost),per_side_gain_0_21=cap,
                         cap4=177+4*cap[4],cap6=177+4*cap[6],
                         any_population=177+4*max(cap))
    assert table['exact']['cap4']==177
    assert table['independent']['cap6']==181
    # Stretch with independent near-uprights. Shrink inscribed squares
    # and dilate all centers; allow padded ideal calibration center at D=4.25.
    scale=F('.9996')
    assert scale*F('1.0004')<1 and F('13.992')/scale<14
    assert (F('4.25')*F('.0004')+F('.0002'))/scale<F('.002')
    assert F('2.998')/scale<3
    return table
def audit(out,X,W,C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent

import tempfile,gzip
def assemble(p,b):
    # Square rotations through pi/2 need no angle update modulo pi/2.
    core=[((i+j)/math.sqrt(2),(i-j)/math.sqrt(2),pi/4)
          for i,j in product(range(-3,4),repeat=2)]
    corners=[(s*(b-.5-i),t*(b-.5-j),0.)for i,j in product(range(4),repeat=2)
             for s,t in product([-1,1],repeat=2)]
    block=np.c_[p[:,0],b-p[:,1],-p[:,2]]
    pieces=[core,corners]
    for _ in range(4):
        pieces.append(block)
        block=np.c_[-block[:,1],block[:,0],block[:,2]]
    return np.vstack(pieces)+[b,b,0.]
def batch(name,C,W):
    b=C/2
    zero=audit(root/name/'planted',assemble(calibration(b),b),W,C)
    assert zero['n']==177
    cases=[];sums=np.zeros((2,17),dtype=np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        for i,(a,beta) in enumerate(seq()):
            selected,bins=select(a,beta,C)
            sums+=bins
            results={}
            for role,(p,info) in selected.items():
                Q=assemble(p,b)
                out=Path(tmp)/role
                chk=audit(out,Q,W,C)
                assert chk['n']==113+4*info['n']
                assert chk['n']-chk['upright']==49+4*int(role.split('_')[0])
                results[role]=dict(**info,audit=chk)
            cases.append(dict(seed=i,a=a,b=beta,bins=bins.tolist(),roles=results))
    path=root/name/'all.json.gz'
    path.write_bytes(gzip.compress(json.dumps(cases,sort_keys=True,allow_nan=False).encode(),mtime=0))
    summary={}
    for n in [4,6]:
        by_role={k:[u['roles'][str(n)+'_'+k]['audit']['n']for u in cases]
                 for k in ['joint','oldset','sequential']}
        for variant in ['oldset','sequential']:
            assert np.all(np.array(by_role['joint'])>=np.array(by_role[variant]))
        j=np.array(by_role['joint']);s=np.array(by_role['sequential'])
        pick=int(np.argmax(j))
        def save(seed,mode,folder):
            info=cases[seed]['roles'][str(n)+'_'+mode]
            p=np.vstack([info['knot'],info['rebuilds']])
            q=assemble(p,b)
            check=audit(root/name/folder/qname(n,mode),q,W,C)
            assert check==info['audit']
            return info
        head={mode:save(pick,mode,'best') for mode in ('joint','sequential')}
        count_line=dict(by_role=by_role,attempts=int(sums[int(n==6)].sum()),
                        paired_wins=int((j>s).sum()),joint_median=float(np.median(j)),
                        sequential_median=float(np.median(s)),best_seed=pick,
                        best=head)
        if np.max(j-s)>0:
            focus=int(np.argmax(j-s))
            count_line['gap_seed']=focus
            count_line['gap']={mode:save(focus,mode,'gap')for mode in ('joint','sequential')}
        summary[str(n)]=count_line
        print(name,n,by_role,int((j>s).sum()),int(sums[int(n==6)].sum()))
    return dict(nominal=C,box=W,zero=zero,info=summary,histograms=sums.tolist(),
                endpoints_sha=sha(path))
def qname(n,mode):return str(n)+'_'+mode
def run():
    assert __debug__
    receipt=dict(pins=pins,gate=gate(),strict=batch('strict',13.999994,14.),
                 stretch=batch('stretch',13.991994,13.992))
    f=root/'receipt.json'
    f.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print(sha(f),'cpu_s',process_time()-tick,'peak_RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':run()

