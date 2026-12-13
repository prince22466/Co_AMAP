"""131 to 132: opposite-grain junction, reciprocal five-cycle. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=11.97104838
L=11.949659588035882
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (131,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(131)
C=11.971042
# anchor outer banks to push the two jaws apart
D=C-L
Z=q.copy()
Z[:,0]+=D*(q[:,0]>7.01)
Z[:,1]+=D*(q[:,1]>4.99)
release=[112,113,114,57,130,33,36,107,98]
ax=np.abs(Z[:,2])<.0001
ii=np.arange(len(q))
def clash(A,B,eps=1.e-6):
  i,j=np.where(np.sum((A[:,None,:2]-B[None,:,:2])**2,-1)<(1.415+eps)**2)
  v=sat_pairs(A,B,i,j)
  return np.c_[i[v<eps],j[v<eps],v[v<eps]]
def conflicts(A,eps=-1.e-8):
 T=clash(A,A,eps)
 return T[T[:,0]<T[:,1]]
def contacts(P=q,reach=1.415):
    pairs=cKDTree(P[:,:2]).query_pairs(reach,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);axes=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',axes,vec)
    axes*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    return i,j,axes,pr-H[:,None],M,np.rad2deg(abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4))
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.optimize import OptimizeWarning
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
from itertools import combinations

opts=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9)
def custom(Y):
 u,v,nm,pr,m,d=contacts(Y,3.8)
 bit=np.isin(ii,release)
 w=np.flatnonzero(bit[u]|bit[v])
 w=w[np.lexsort((v[w],u[w]))]
 ia,ib=u[w],v[w]
 h=nm[w,m[w]]
 n=len(release)*2
 p=np.full((131,2),n,int)
 p[release]=np.arange(n).reshape(-1,2)
 col=np.c_[p[ia],p[ib]].ravel()
 B=coo_matrix((np.c_[h,-h].ravel(),(np.arange(len(w)).repeat(4),col)),shape=(len(w),n+1)).toarray()[:,:n]
 c=pr[w,m[w]]
 edges=np.c_[ia,ib]
 return Y,B,c,edges

# A five-link cycle. The old 36 face is explicitly lost at 33.
ring=[114,57,33,36,107]
pairs=list(zip(ring,ring[1:]+ring[:1]))
arms=[release[:5],release[5:]]
dr=.30
V=Z.copy()
V[[57,33,36],2]=np.deg2rad([28.5,-30.,-19.])
def chart(joint=True,close=True):
 Y,B,c,edges=custom(V)
 n=B.shape[1];m=len(c)
 def role(i,axisk):
  t=Y[i,2]+axisk*np.pi/2
  return np.array([np.cos(t),np.sin(t)])
 def support(i,j,axis):
  h=.5*(1+abs(np.sin(Y[i,2]-Y[j,2]))+abs(np.cos(Y[i,2]-Y[j,2])))
  v=Y[j,:2]-Y[i,:2]
  N=role(i,axis)
  N*=np.sign(N@v)
  r=np.zeros(n)
  for a,s in ((i,1),(j,-1)):
   if a in release:
    k=release.index(a)*2;r[k:k+2]=s*N
  return r,N@v-h
 cross=np.isin(edges,arms[0]).any(1)&np.isin(edges,arms[1]).any(1)
 mask=np.ones(m,bool) if joint else ~cross
 take=lambda i,j:np.flatnonzero((edges==np.sort([i,j])).all(1))[0]
 # The 33-36 support transfers to the u-normal of 33.
 k=take(33,36)
 B[k],c[k]=support(33,36,0)
 row,rhs=support(36,33,0)
 add=[take(i,j) for i,j in pairs if mask[take(i,j)]] if close else []
 return np.vstack([B[mask],-B[add],-row]),np.r_[c[mask],-c[add],-rhs-.002]
def place(z):
 Y=V.copy()
 Y[release,:2]+=z.x[:18].reshape(-1,2)
 return Y
def junction(xy,P):
 a,b,c=P[xy,:2]
 R=np.array([b-a,c-a]);return a+np.linalg.solve(R,(R*R).sum(1)/2)
wedges=[[114,57,107],[107,57,36],[36,57,33]]
centers=np.array([junction(t,Z)for t in wedges])
bearings=np.r_[0.,V[[112,114,57,33,36],2],np.pi/4]
def frame(P,center,angle):
 a=P[:,2]
 U=np.c_[a,a+np.pi/2,np.full(len(P),angle),np.full(len(P),angle+np.pi/2)]
 N=np.stack([np.cos(U),np.sin(U)],-1)
 r=np.einsum('iab,ib->ia',N,center-P[:,:2])
 N=np.where((r<0)[:,:,None],-N,N)
 f=abs(np.cos(a-angle))+abs(np.sin(a-angle))
 H=np.ones_like(U)*.5
 h=H.copy();H[:,2:]*=f[:,None];h[:,:2]*=f[:,None]
 return N,abs(r)-H,h
def trial(joint,center,angle):
 A,b=chart(joint)
 K=1 if joint else 2
 M=18+3*K
 T=[np.pad(A,((0,0),(0,3*K)))]
 B=[b]
 N,g,h=frame(V,center,angle)
 # Use the most accommodating support face at the unmodified pocket center.
 O=(g/h).argmax(1)
 for arm in range(K):
    active=np.ones(len(ii),bool)if joint else ~np.isin(ii,arms[1-arm])
    J=ii[active];H=O[J]
    U=np.zeros((len(J),M))
    U[:,18+arm*3:20+arm*3]=-N[J,H]
    U[:,20+arm*3]=h[J,H]
    for j in np.flatnonzero(np.isin(J,release)):
      k=release.index(J[j])*2
      U[j,k:k+2]=N[J[j],H[j]]
    T.append(U);B.append(g[J,H])
 obj=np.zeros(M);obj[20::3]=-1.
 z=linprog(obj,A_ub=np.vstack(T),b_ub=np.concatenate(B),bounds=[(-dr,dr)]*18+[(-.35,.35),(-.35,.35),(0,1)]*K,method='highs',options=opts)
 if not z.success:return None
 Y=place(z)
 probes=np.array([np.r_[center+d[:2],angle,d[2]]for d in z.x[18:].reshape(K,3)])
 return Y,probes
def mvtest(Y,xy,t):
 N,g,h=frame(Y,xy,t)
 return float((g/h).max(1).min())
def audit(out,X,W=W):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))

root=Path(__file__).parent
def salvage(Y):
 # No refit. Exact smallest blocker deletion among conflicting labels.
 bad=conflicts(Y)
 links=bad[:,:2].astype(int).tolist()
 vertices=sorted({i for g in links for i in g})
 for m in range(1+len(vertices)):
  for rem in combinations(vertices,m):
   if all(i in rem or j in rem for i,j in links):
    return bad,list(rem),np.delete(Y,rem,axis=0)
 raise RuntimeError()
def signed(Y):
 i,j=33,36
 a=Y[[i,j],2];h=.5*(1+abs(np.sin(a[0]-a[1]))+abs(np.cos(a[0]-a[1])))
 return (np.abs(np.c_[np.cos(a),np.sin(a)]@(Y[i,:2]-Y[j,:2]))-h).tolist()
def ringgaps(Y):
 return sat_pairs(Y,Y,np.array(ring),np.roll(np.array(ring),-1))
def bench():
 assert len(q)==131 and abs(L-verts(q).max())<1.e-10
 result=dict(pins=pins,source=L,W=W,C=C,arms=arms,cycle=ring,source_face=signed(Z),
      initial_ring_gaps=ringgaps(Z).tolist(),circumcenters=centers.tolist(),
      angles=bearings.tolist(),live_angles=V[release,2].tolist(),count_held=131-len(release))
 result['source_padded']=audit(root/'source',q)
 result['registered_padded']=audit(root/'opened',Z)
 candidates=[];allfree=[];rows=[]
 for i,center in enumerate(centers):
  for j,t in enumerate(bearings):
   Y,p=trial(True,center,t)
   assert not len(conflicts(Y))
   assert np.max(abs(ringgaps(Y)))<1.e-8 and signed(Y)[1]<=-.002+1.e-8
   assert abs(mvtest(Y,p[0,:2],t)-p[0,3])<1.e-8
   candidates.append((p[0,3],i,j,Y,p[0]))
   R,g=trial(False,center,t)
   # Check both physical partials separately including every nominal unit claim.
   for k in range(2):
      S=np.delete(R,arms[1-k],0)
      assert not len(conflicts(S))
      assert mvtest(S,g[k,:2],t)>=g[k,3]-1.e-8
   full=np.flatnonzero(g[:,3]>.999999999)
   assert len(full)<=1
   T=np.vstack([R,g[full,:3]])
   bad,rem,ok=salvage(T)
   if len(full):
      assert full.tolist()==[0] and not len(conflicts(np.delete(T,arms[1],0)))
      assert all(any(set((int(r),int(s)))=={v,131} for r,s in bad[:,:2]) for v in [36,98])
   allfree.append((len(ok),i,j,T,g,bad,rem,ok))
   rows.append([i,j,float(p[0,3]),*g[:,3].tolist(),len(bad),len(ok)])
 result['table_fields']=['pocket','angle_index','joint_probe','first_alone','second_alone','union_collisions','true_join']
 result['trials']=rows
 best=max(candidates,key=lambda u:(round(float(u[0]),9),-u[1],-u[2]))
 val,i,j,Y,p=best
 saved=audit(root/'loop',Y)
 P=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open(root/'loop'/saved['v20']['file']))])
 gauge=mvtest(P,p[:2]*(1+2.e-7)+1.e-6,p[2])
 assert 1.>gauge>val
 result['joint']=dict(physical=saved,pocket=i,bearing_index=j,
    probe_xy_angle_side=p.tolist(),probe_capacity_at_padded_pose=gauge,junction=Y[release].tolist(),
    final_face=signed(Y),ring_gaps=ringgaps(Y).tolist())
 best_dec=max(allfree,key=lambda u:(u[0],-u[1],-u[2]))
 n,i,j,T,g,bad,rem,ok=best_dec
 result['independent']=dict(physical=audit(root/'independent',ok),pocket=i,bearing_index=j,
                       collisions=bad.tolist(),deleted=rem)
 fullcases=[x for x in allfree if len(x[3])==132]
 n,i,j,T,g,bad,rem,ok=fullcases[0]
 result['apparent']=dict(full_cases=len(fullcases),pocket=i,bearing_index=j,
    first_arm_with_real_unit=audit(root/'one_arm',np.delete(T,arms[1],0)),
    collision_list=bad.tolist(),proposals=g.tolist(),join_deletions=rem,paid_join=audit(root/'paid_join',ok))
 print('joint',len(Y),saved['v20']['side'],'probe',val,'independent',best_dec[0],
       'single-lane apparent unit claims',len(fullcases))
 return result
def enclosure(weights=None):
 # No exact contacts required. Even drop the demand that #36's old axis is lost.
 A,b=chart(True,False);A=A[:-1];b=b[:-1]
 S=10**9
 M=np.rint(A*S).astype(np.int64)
 B=np.rint(b*S).astype(np.int64)+20
 lo=V[:,:2].copy()
 hi=lo.copy()
 cert=[]
 for k in range(18):
  for sign in (-1,1):
   obj=np.zeros(18);obj[k]=sign
   if weights is None:
    z=linprog(-obj,A_ub=A,b_ub=b,bounds=(-dr,dr),method='highs',options=opts)
    assert z.success
    y=np.maximum(np.rint(-z.ineqlin.marginals*S),0).astype(np.int64)
   else:
    y=np.zeros(len(b),np.int64)
    for t,value in weights[len(cert)]:
     assert type(value)==int and value>0
     y[t]=value
   y=y.astype(object)
   delta=-y@M.astype(object)
   delta[k]+=sign*S*S
   # add a guard for residual coefficients over |x| <= 3/10
   num=10*(y@B.astype(object))+3*sum(map(abs,delta))
   assert type(num)==int
   bound=num/(10*S*S)+1.e-10
   if weights is None:assert bound>=-z.fun-1.e-8
   i=release[k//2];j=k%2
   if sign>0:hi[i,j]+=bound
   else:lo[i,j]-=bound
   cert.append([(int(t),int(y[t]))for t in np.flatnonzero(y)])
 return lo,hi,cert
def gridguard(lo,hi):
 # Cover [.5, W-.5]^2 with width .05 cells
 # and a 3e-7 outward rounding of all receiver center bounds.
 S=10**7
 l=np.floor(lo*S).astype(np.int64)-3
 h=np.ceil(hi*S).astype(np.int64)+3
 t=np.arange(21,460,2,dtype=np.int64)*(S//40)
 # A cell's half-step is 1/40. t=[.525,.575,...,11.475].
 cells=np.array(np.meshgrid(t,t)).reshape(2,-1).T
 nearest=cKDTree(.5*(l+h)).query(cells)[1]
 d=np.maximum(abs(cells-l[nearest]),abs(cells-h[nearest]))+S//40
 u=(d*d).sum(1)
 assert int(u.max())*10000<91**2*S*S and W<12
 return dict(cells=len(t)**2,scale=S,max_squared=int(u.max()),max_distance=np.sqrt(float(u.max()))/S,
       max_span=(hi-lo).max(),max_span_label=int(np.unravel_index((hi-lo).argmax(),(131,2))[0]))

def save(path,data):
 path.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
def main():
 import sys
 f=root/'dual.json';p=root/'receipt.json'
 if '--verify' not in sys.argv:
  result=bench()
  _,_,weights=enclosure()
  f.write_text(json.dumps(weights,separators=(',',':'))+'\n')
 out=gridguard(*enclosure(json.loads(f.read_text()))[:2])
 print('guard',out)
 if '--verify' in sys.argv:
  result=json.loads(p.read_text())
  assert result['mobile_bound']==out and result['dual_sha256']==sha(f)
 else:
  result.update(mobile_bound=out,dual_sha256=sha(f))
  save(p,result)
 print(sha(p),'CPU',process_time()-tick)
if __name__=='__main__':main()

