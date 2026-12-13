"""212: coupled return checks; no crop or external placements. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control

W=14.999

def locate(path):
    name=str(path)
    return Path('submissions')/name if name=='submission_13.csv' else (Path(__file__).resolve().parent.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(path))
def sha(path):return hashlib.sha256(locate(path).read_bytes()).hexdigest()
pins={'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
      'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
      'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
      'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n==211
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(locate('submission_13.csv').open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(211)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))



# Chord's exact reference [0,15]^2 with bbox centered
Q=q.copy()
Q[:,:2]+=7.5-.5*(verts(q).reshape(-1,2).max(0)+verts(q).reshape(-1,2).min(0))
A=.010


labels=[120,121,122,127,128,129]
ids=np.setdiff1d(np.arange(len(Q)),labels)
e=np.array([np.cos(Q[124,2]),np.sin(Q[124,2]),0.])
def profile(left,right,planted=True):
 R=Q[labels].copy()
 R[:3]+=left*e;R[3:]+=right*e
 if planted:R=np.vstack((R,Q[117]+left*e))
 return R


from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
def motion(H,R,square):
 P=np.vstack((H,R))
 m=len(H)
 i,j=np.triu_indices(len(P),1)
 sep=P[i,:2]-P[j,:2]
 l=np.linalg.norm(sep,axis=1)
 mask=(l<1.447)&(i<m)
 i,j,sep,l=i[mask],j[mask],sep[mask],l[mask]
 if square:
    a=P[i,2];b=P[j,2]
    c=np.cos(a);s=np.sin(a);u=np.cos(b);v=np.sin(b)
    axes=np.stack([np.c_[c,s],np.c_[-s,c],np.c_[u,v],np.c_[-v,u]],axis=1)
    dp=(axes*sep[:,None,:]).sum(2)
    pick=np.abs(dp).argmax(1)
    e=axes[np.arange(len(i)),pick]
    e*=np.where((sep*e).sum(1)<0,-1.,1.)[:,None]
    g=.5*(1+np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
 else:
    e=sep/np.maximum(l[:,None],1.e-12);g=1
 z=2*m
 ci=[];ri=[];val=[];rhs=[]
 def put(row,b):
   for j,v in row:
      ci.append(j);ri.append(len(rhs));val.append(v)
   rhs.append(b)
 gap=(sep*e).sum(1)-g
 for a,b,n,b0 in zip(i,j,e,gap):
   row=[(2*a,-n[0]),(2*a+1,-n[1])]
   if b<m:row+=[(2*b,n[0]),(2*b+1,n[1])]
   put(row,float(b0))
 r=(.5*(np.abs(np.cos(H[:,2]))+np.abs(np.sin(H[:,2])))) if square else np.full(m,.5)
 for j in range(z):
   put([(j,1),(z+j,-1)],0.);put([(j,-1),(z+j,-1)],0.)
 bs=[(max(-A+1e-5,r[i]-H[i,d]),min(A-1e-5,C-H[i,d]-r[i])) for i in range(m)for d in range(2)]
 bs.extend([(0,A-1e-5)]*z)
 B=coo_matrix((val,(ri,ci)),shape=(len(rhs),2*z)).tocsr()
 res=linprog(np.r_[np.zeros(z),np.ones(z)],A_ub=B,b_ub=rhs,bounds=bs,method='highs-ds',
    options=dict(threads=1,maxiter=2400,primal_feasibility_tolerance=1.e-10,dual_feasibility_tolerance=1.e-10))
 rec=dict(status=int(res.status),pivots=int(res.nit),constraints=len(rhs),input_overlaps=int((gap< -1e-7).sum()))
 if res.status:return rec,None
 P[:m,:2]+=res.x[:z].reshape(m,2)
 pi,pj=np.triu_indices(len(P),1)
 v=verts(P)
 rec.update(linf=float(np.abs(P[:m,:2]-H[:,:2]).max()),moved=int((np.abs(P[:m,:2]-H[:,:2]).max(1)>1.e-7).sum()),
            pair_sat=float(sat_pairs(P,P,pi,pj).min()),disk=float(pdist(P[:,:2]).min()-1),wall=float(np.minimum(v,C-v).min()))
 rec['hard']=min(rec['wall'],rec['pair_sat'])>=-1.e-10
 assert rec['disk']>-1.e-9 and np.minimum(P[:,:2],C-P[:,:2]).min()>.5-1.e-10
 return rec,P


from ..astra63_recoverbound298.verifier import K, I, cs, pt, rat, F, pi2
import functools
fram=functools.lru_cache(maxsize=16384)(lambda l,h:cs(I(l,h)))
def box(X,d):
    return [rat(F(str(float(v))))+I(-d,d) for v in X]
def contacts(p,q):
    x,y,a=p;u,v,b=q
    c,s=fram(a.l,a.h);e,f=fram(b.l,b.h)
    dx=x-u;dy=y-v
    g=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    P=[abs(dx*c+dy*s),abs(dx*s-dy*c),abs(dx*e+dy*f),abs(dx*f-dy*e)]
    return max(v.h for v in P)-g.l
def exclude(host,rr,budget=4095):
    # One held body, ONE pose to clear all the returns simultaneously.
    stack=[(host,0)]
    depth=0;worst=-K
    for used in range(1,budget+1):
       z,t=stack.pop()
       depth=max(depth,t)
       gap=min(contacts(z,r) for r in rr)
       if gap<0:
          worst=max(worst,gap)
          if not stack:return dict(dead=True,nodes=used,depth=depth,maxgap=worst)
          continue
       if t>=30:break
       j=t%3
       v=z[j];m=(v.l+v.h)//2
       for part in [I(v.l,m),I(m,v.h)]:
          zz=z.copy();zz[j]=part;stack.append((zz,t+1))
    return dict(dead=False,nodes=used,depth=depth)
def proof(IH,rr,cap=4095,focus=None):
    order=list(IH) if focus is None else list(focus)+sorted(set(IH)-set(focus))
    tested=0; calls=0
    for i in order:
       z=box(Q[i],K//100+K//10**10)
       relevant=[j for j,r in enumerate(rr) if max(abs(x-y).l for x,y in zip(z[:2],r[:2]))<2*K]
       if not relevant:continue
       if cap<=0:break
       tested+=1
       r=exclude(z,[rr[j] for j in relevant],cap)
       cap-=r['nodes'];calls+=r['nodes']
       if r['dead']:
          return dict(held=int(i),neighbors=relevant,visited=tested,total_nodes=calls,**r)
    return dict(dead=False,visited=tested,total_nodes=calls)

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


def exact(path,check_n=False):
    from ..astra63_recoverbound298.verifier import H as half
    rows=[tuple(rat(r[key]) for key in ('x','y','angle')) for r in csv.DictReader(locate(path).open()) if not check_n or r['n']=='211']
    assert all(abs(t[2]).h<pt('.8').h for t in rows)
    if check_n:
       # up to serialization and floating-point normalization, this is the private chart.
       def mid(k):
           return (I(min((q[k]-half(q[2])).l for q in rows))+I(max((q[k]+half(q[2])).h for q in rows)))/2
       cx=mid(0);cy=mid(1)
       err=max(abs(y-rat(str(float(v)))).h for (x0,y0,a),p in zip(rows,Q)
             for y,v in zip((x0-cx+pt('7.5'),y0-cy+pt('7.5'),a),p))
       assert len(rows)==len(Q)==211 and err<K//10**10
       return err
    wall=min((pt(str(W))/2-half(a)-abs(t-pt(str(W))/2)).l for x,y,a in rows for t in [x,y])
    gap=K; pairs=0; far=0
    for i,(x,y,a) in enumerate(rows):
        c,s=fram(a.l,a.h)
        for u,v,b in rows[:i]:
           pairs+=1
           dx=x-u;dy=y-v
           # max center-coordinate gap > 1.5 implies strict separation on a wall normal.
           if max(abs(dx).l,abs(dy).l)>3*K//2:
              gap=min(gap,8*K//100);far+=1;continue
           e,f=fram(b.l,b.h)
           g=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
           P=[abs(dx*c+dy*s),abs(dx*s-dy*c),abs(dx*e+dy*f),abs(dx*f-dy*e)]
           gap=min(gap,max(v.l for v in P)-g.h)
    assert min(gap,wall)>0 and pairs==len(rows)*(len(rows)-1)//2
    return dict(pairs=pairs,far=far,gap=gap,wall=wall,scale=K)
def admit(IH,R,tag,focus=None):
    # 205 held on real six-out/seven-in. The planted tests have one fewer held.
    assert len(set(IH))==len(IH) and len(R) in (6,7)
    rv=verts(R)
    selfgap=float(np.min(sat(R,R)+np.eye(len(R))*10))
    rec=dict(count=len(IH)+len(R),return_sat=selfgap,return_wall=float(np.minimum(rv,C-rv).min()),R=R.tolist())
    if min(rec['return_wall'],selfgap)<-1.e-10:
       rec['status']='fixed_returns_fail'
       return rec,None
    for key,square in [('disk',False),('sat',True)]:
       sol,pose=motion(Q[IH],R,square)
       rec[key]=sol
    if pose is not None and sol['hard']:
       out=root/tag
       rec['audit']=audit(out,pose)
       f=out/rec['audit']['v20']['file']
       rec['exact']=exact(f)
       rec['status']='paid'
       rec['export_drift']=float(np.max(abs(pose[:len(IH),:2]*(1+2.e-7)+1.e-6-Q[IH,:2])))
       assert rec['export_drift']<A-1.e-8
       return rec,pose
    rec['cut']=proof(IH,[box(x,K//2000)for x in R],focus=focus)
    rec['status']='blocked_by_shared_neighbor' if rec['cut']['dead'] else 'unresolved'
    return rec,None


def run():
    import resource
    assert len(ids)==205
    h=np.setdiff1d(ids,[117]);assert len(h)==204
    d=dict(pins=pins,actual_offers=[],departures=labels,workbox=C,gate=W,
           reference_error=exact('submission_13.csv',True),planted_vacancy=117,
           seed=0,returns=labels+[117],profiles={})
    shared={}
    for tag,live,dl,dr,use7,focus in [
                ('restore6',ids,0.,0.,False,None),
                ('translated_plus',h,.002,.002,True,None),
                ('translated_minus',h,-.002,-.002,True,None),
                ('two_sided',h,.002,-.002,True,[124]),
                ('withheld_stranded',ids,.002,.002,True,[117])]:
        R=profile(dl,dr,use7)
        rec,pose=admit(live,R,tag,focus)
        if pose is not None:shared[tag]=pose
        print(tag,rec['count'],rec['status'],rec['disk'],rec['sat'])
        d['profiles'][tag]=rec
    assert set(shared)=={'restore6','translated_plus','translated_minus'}
    for t in ('translated_plus','translated_minus'):
        r=d['profiles'][t]
        assert not r['disk']['hard'] and r['sat']['hard']
    a=d['profiles']['two_sided']
    assert a['status']=='blocked_by_shared_neighbor' and a['cut']['held']==124 and a['disk']['status']==0
    assert d['profiles']['withheld_stranded']['status']=='blocked_by_shared_neighbor'
    R=profile(.002,-.002)
    # A full legal extension exists for each wing individually, but they are incompatible.
    assert np.array_equal(shared['translated_plus'][-7:][[0,1,2,6]],R[[0,1,2,6]])
    assert np.array_equal(shared['translated_minus'][-7:][[3,4,5]],R[[3,4,5]])
    z=exclude(box(Q[124],K//100+K//10**10),[box(R[i],K//2000) for i in [0,3]])
    assert z['dead']
    d['two_role_cut']=dict(returns=[120,127],host=124,uncertainty='.0005',scale=K,**z)
    print(d['two_role_cut'])
    p=root/'receipt.json'
    p.write_text(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(p),'CPU',process_time()-tick,'peak RSS KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':run()

