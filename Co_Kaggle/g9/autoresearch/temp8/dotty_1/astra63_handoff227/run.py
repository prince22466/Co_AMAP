"""227: rattler handoff. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=15.558625652325179
L=15.563625652325179
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n==227
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(227)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))



from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import warnings,resource
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
def lp(*a,**kw):
    return linprog(*a,**kw,method='highs-ds',options={'threads':1,'random_seed':0,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
N=len(q);I=np.arange(N)
def normals(p=q):
    i,j=np.where(np.triu(np.linalg.norm(p[:,None,:2]-p[None,:,:2],axis=2)<2.6,1))
    u=p[i,2];v=p[j,2]
    a=np.stack([u,u+np.pi/2,v,v+np.pi/2],axis=1)
    n=np.stack([np.cos(a),np.sin(a)],axis=2)
    d=np.einsum('ijk,ik->ij',n,p[j,:2]-p[i,:2])
    n*=np.sign(d)[:,:,None]
    g=.5*(1+np.abs(np.cos(u-v))+np.abs(np.sin(u-v)))
    gap=abs(d)-g[:,None]
    gap[np.abs(u-v)<1e-9,2:]=-1e8
    return i,j,n,gap
i,j,n,g=normals()
t=g.argmax(1);m=np.arange(len(t));a=n[m,t];b=g[m,t]
p=verts(q);w=np.c_[p.min(1), L-p.max(1)]
def graph(roles=(),ignore=(),u0=t,hh=g,n=n,w=w,brace=()):
    # displacements about centered chart; width change
    rows=[];rhs=[];keys=[]
    def add(vals,c,k):
      h=len(rhs)
      rows.extend((h,j,v)for j,v in vals if v!=0)
      keys.append(k);rhs.append(c)
    for k in m:
      if i[k]in roles or j[k]in roles or (i[k],j[k])in ignore:continue
      z=n[k,u0[k]]
      add([(2*i[k]+f,z[f])for f in range(2)]+[(2*j[k]+f,-z[f])for f in range(2)],hh[k,u0[k]],(i[k],j[k]))
    for z in I:
      if z in roles:continue
      for k in range(4):
        add([(2*z+k%2,1 if k>=2 else -1),(2*N,-.5)],w[z,k],(z,-k-1))
    for key,v in brace:rhs[keys.index(key)]-=v
    R,D,X=zip(*rows)
    return coo_matrix((X,(R,D)),shape=(len(rhs),2*N+1)).tocsr(),np.array(rhs),keys
o=np.r_[np.zeros(2*N),1]


def motion(k):
    # At contact, translating one center requires one of the tied support
    # normals to have nonpositive dot product with its velocity.
    G=[]
    for h in m[(b<1e-8)&((i==k)|(j==k))]:
        G.append((1 if i[h]==k else -1)*n[h,g[h]>-1e-8])
    G.extend([np.r_[-np.eye(2),np.eye(2)][[h]] for h in np.flatnonzero(w[k]<1e-8)])
    A=np.vstack(G); cuts=np.arctan2(A[:,1],A[:,0])
    cuts=np.unique(np.round(np.r_[cuts+np.pi/2,cuts-np.pi/2]%(np.pi*2),12))
    left=np.r_[cuts,cuts[0]+2*np.pi]
    outer=(left[1:]+left[:-1])/2
    def rays(v):
        V=np.c_[np.cos(v),np.sin(v)]
        return V[np.array([(V@c.T).min(1)for c in G]).max(0)<1.e-9]
    openr=rays(outer[np.diff(left)>2.e-8]);edge=rays(cuts)
    return 2 if len(openr) else int(len(edge)>0),openr,edge


def req(pair):
    return int(np.flatnonzero((i==pair[0])&(j==pair[1]))[0])
def relay(angle,angle57,brace=(((72,78),.005),((64,72),.005)),locks=(),controls=(),rad=.35):
    p=q.copy();p[57,2]=np.deg2rad(angle57);p[71,2]=np.deg2rad(angle)
    ii,jj,nn,gg=normals(p)
    assert np.array_equal(ii,i) and np.array_equal(jj,j)
    p0=verts(p);ww=np.c_[p0.min(1), L-p0.max(1)]
    ut=gg.argmax(1)
    for k in m:
      if 71 not in (i[k],j[k]) and 57 not in (i[k],j[k]):ut[k]=t[k]
    ut[req((71,72))]=2 if abs(p[71,2]-p[72,2])>1e-8 else 0
    ut[req((64,71))]=1
    if angle57:ut[req((56,57))]=0;ut[req((57,64))]=2
    for pair,z in controls:ut[req(pair)]=z
    M,r,k=graph(u0=ut,hh=gg,n=nn,w=ww,brace=brace)
    ids=[k.index(x)for x in locks]
    z=lp(o,M,r,A_eq=M[ids],b_eq=r[ids],bounds=[(-rad,rad)]*(2*N)+[(-2,1)])
    return z,M,r,k,p,ut


def centers(z,p):
    U=p.copy();U[:,:2]+=z.x[:-1].reshape(-1,2)+z.fun/2
    return U,L+z.fun


import itertools
def unit(t):return np.array([np.cos(t),-np.sin(t)])
def top(t):return np.array([np.sin(t),np.cos(t)])
def pay(d):return .5*(1+abs(np.sin(d))+abs(np.cos(d)))
def rules(P):
 a,d,e,j,r=(-P[k,2] for k in (71,65,66,30,57))
 Z=[(58,65,[ -unit(d)]),(65,72,[-unit(d)]),
 (71,72,[unit(d),unit(a)]),(71,78,[top(a),top(e)]),
 (57,65,[top(d),unit(r)]),(65,66,[top(d),top(e)]),
 (66,67,[unit(e)]),(73,66,[unit(e)]),(78,73,[unit(e)]),
 (30,29,[unit(j)]),(29,35,[unit(j)]),
 (31,37,[unit(e)]),(37,36,[unit(e)]),(36,42,[unit(e)])]
 for upper,path in [(30,[78,79,84,187,188,189,200,191,192,193,204,195,196,45,38,37]),(35,[66,74,81,167,168,169,180,171,172,173,184,175,176,48,43,42])]:
   Z.extend((i,jj,[top(e)])for i,jj in zip(path,path[1:]))
   Z.append((path[-1],upper,[top(j),top(e)]))
 return Z
def edge_rows(P,Z,spin):
    a,d,e,psi,r=(-P[k,2]for k in(71,65,66,30,57))
    rr=sorted({h for i,j,z in Z for h in (i,j)})
    rows=[]; rhs=[]; keys=[]
    def add(d,b,k):
       row=np.zeros(2*len(rr)+1)
       for i,x in d:
          if i==-1:row[-1]+=x
          else:
              p=2*rr.index(i)
              row[p:p+2]+=x
       rows.append(row);rhs.append(b);keys.append(k)
    x=np.array([1.,0.]);y=np.array([0.,1.])
    for h in rr:
       b=pay(P[h,2])-.5-.5*spin
       for t in (x,y):
         add([(h,-t)],-b,(h,'min',int(t[1])))
         add([(h,t),(-1,-1)],-b,(h,'max',int(t[1])))
    add([(58,x),(-1,-1)],-12.5,(58,'x'))
    add([(67,x),(-1,-1)],-11.5,(67,'x'))
    add([(67,-y)],-1.5,(67,'y'))
    add([(31,-x)],-11.5,(31,'x'))
    add([(57,-x)],-1.0-pay(r)+.5+.5*spin,(57,'x'))
    for i,j,z in Z:
       add([(i,z),(j,-z)],-pay(P[i,2]-P[j,2])+(.0012 if spin else 0),(i,j))
    M=np.array(rows); b=np.array(rhs)
    return M,b,rr,keys


# Minimize objective on [0,16]^n subject to Mx<=b.
# Independent integer lower bounds, with outward coefficient rounding.
B=10**9
def price(M,b,o):
    z=lp(o,M,b,bounds=(0,16))
    assert z.success
    lam=np.maximum(-z.ineqlin.marginals,0)
    J=[(int(j),int(round(lam[j]*B)))for j in np.flatnonzero(lam>0)]
    R=[int(v)*B*B for v in o]
    bound=0
    for j,k in J:
        assert k>=0
        bound-=k*(int(np.ceil(b[j]*B))+1)
        for u in np.flatnonzero(M[j]):
            R[u]+=k*(int(np.floor(M[j,u]*B))-1)
    bound+=16*sum(min(0,r)for r in R)
    assert bound<=B*B*(z.fun+1e-8)
    return dict(bound=bound,prices=J)

def cert(P,S=15.563626):
    Z=rules(P)
    tags=[(i,j)for i,j,z in Z if len(z)>1]
    assert len(tags)==6
    D={}
    for choices in itertools.product(*[range(len(s)) for _,_,s in Z]):
       C=[(i,j,z[d])for (i,j,z),d in zip(Z,choices)]
       M,b,rr,keys=edge_rows(P,C,.0005)
       cut=''.join(str(d)for d,(_,_,v)in zip(choices,Z)if len(v)>1)
       assert len(Z)==46 and len(rr)==44
       o=np.zeros(M.shape[1]);o[-1]=1.
       wmin=price(M,b,o)
       row={'width':wmin}
       D[cut]=row
       if wmin['bound']>15563626*10**12:continue
       M=np.vstack([M,o]);b=np.r_[b,S]
       for key,x,d,thousandths in [('minus_x72',0,-1,-1325),('minus_y72',1,-1,-1855),('y72',1,1,1105)]:
         o*=0;o[2*rr.index(72)+x]=d
         row[key]=price(M,b,o)
         assert row[key]['bound']>thousandths*10**15
    A=[v['width']['bound']for v in D.values() if len(v)==1]
    assert len(A)==32
    # h_72 > .700 and #64 arbitrary bearing, x>=.5 by the wall.
    assert pay(P[72,2])-.5-.00025>.700
    assert 825**2+545**2<1000**2
    stats={'direct_exclusions':len(A),'direct_min':min(A)/B**2,
           'survivors':len(D)-len(A),'x72_max':-min(v['minus_x72']['bound']for v in D.values()if len(v)>1)/B**2,
           'y72_max':-min(v['minus_y72']['bound']for v in D.values()if len(v)>1)/B**2,
           'y72_min':min(v['y72']['bound']for v in D.values()if len(v)>1)/B**2}
    return dict(roles=rr,selectors=tags,caps=stats,branches=D)

def audit(out,X,W=W,C=C):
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


from scipy.optimize import brentq
old=((64,72),(72,78))
support=((56,57),(57,-2),(57,65),(65,66),(58,65),(65,72),(71,-1),(71,72),(71,78),(73,78),(78,79))+old
def angles():
    c,s=np.cos(q[65,2]),-np.sin(q[65,2])
    a57=np.rad2deg(np.arctan(c/(s+c)))
    def diff(t):
        a=np.deg2rad(t)
        h=pay(a)-.5
        return float(sat(np.array([[h,h+2,a]]),q[[78]])[0,0])
    a71=brentq(diff,-55.,-45.)
    return a71,a57

def check_chain(U,S):
    Z=rules(U)
    C=[(i,j,max(axes,key=lambda u:u@(U[j,:2]-U[i,:2])))for i,j,axes in Z]
    M,b,rr,keys=edge_rows(U,C,0.)
    assert np.max(M@np.r_[U[rr,:2].ravel(),S]-b)<1e-9
    for line in [[58,59,60,61,62,63,6,5,4,3,2,1,0],[67,68,69,70,127,128,12,11,10,9,8,7],[91,92,93,94,95,96,97,98,34,33,32,31]]:
        assert min(np.diff(U[line,0]))>=1.-1e-10
    assert U[67,1]-U[59,1]>=1.-1e-10 and U[57,0]-U[56,0]>=pay(U[57,2])-1e-10
    return max(float(np.linalg.norm(U[j,:2]-U[i,:2]))for i,j,z in Z)

def main():
    report=dict(pins=pins,reference=L,target=W,seed=0)
    cones=[motion(k)for k in I]
    full=[h for h,z in enumerate(cones)if z[0]==2]
    rails=[h for h,z in enumerate(cones)if z[0]==1]
    assert full==[57,71] and len(rails)==7
    report.update(full_mobiles=full,line_only=rails)
    V=q.copy()
    for h in full:V[h,:2]+=.02*cones[h][1][0]
    for key,X in [('source',q),('free',V)]:
        report[key]=audit(root/key,X,L+1e-5,L)
    a71,a57=angles()
    report.update(rotations_deg={'57':a57,'71':a71})
    for key,t71,t57 in [('fixed',np.rad2deg(q[71,2]),0.),('only57',np.rad2deg(q[71,2]),a57),('only71',a71,0.),('both',a71,a57)]:
        z,M,r,k,p,ut=relay(t71,t57)
        natural=relay(t71,t57,brace=())[0]
        assert z.success and natural.success
        U,S=centers(z,p)
        chart=check_chain(U,S)
        dual=-z.ineqlin.marginals
        # The old clearance requirements have no pressure in the treatment.
        if key=='both':
            assert all(dual[k.index(v)]>.10 for v in [(57,65),(65,66),(71,72),(71,78)])
            assert all(abs(dual[k.index(v)])<1.e-9 for v in old)
            assert abs(z.fun-natural.fun)<1.e-9
            proof=cert(p)
            print('fork',proof['caps'])
            report['proof']=proof
        K=sat(U,U)
        gaps={'%d,%d'%v:float(K[v])for v in old}
        assert min(gaps.values())>.005-1e-10
        forces={'%d,%d'%v:float(dual[k.index(v)])for v in support}
        part=dict(nominal_width=S,without_brace_bill=L+natural.fun,brace_gaps=gaps,
                  max_link_length=chart,loads=forces,nominal_motion=(U[[57,65,66,71,72,78]]-q[[57,65,66,71,72,78]]).tolist(),
                  hard=audit(root/key,U,S+1.e-5,S))
        print(key,S,part['hard']['v20']['side'])
        report[key]=part
    outfile=root/'receipt.json'
    outfile.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(outfile),'process_seconds',process_time()-tick,'peak_RSS_KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

