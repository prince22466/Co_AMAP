from pathlib import Path
import numpy as np,ctypes as C,sys,json,hashlib,time,statistics
from decimal import Decimal as DD
from scipy.optimize import linprog
from transfer_patch import serialize,verify
A=C.c_void_p;I=C.c_int;U=C.c_uint64;P=np.pi
def get(o):
 l=C.CDLL(str((o/'order.so').resolve()));l.decoded.argtypes=[A,I,A,I,I,A];l.decoded.restype=None;l.run.argtypes=[A,I,I,I,U,A,A];l.run.restype=None;return l
def sw(l,q,o,k,box=0):
 q=np.ascontiguousarray(q,dtype=float);o=np.ascontiguousarray(o,dtype=np.int32);w=np.empty_like(q);l.decoded(q.ctypes.data,len(q),o.ctypes.data,k,box,w.ctypes.data);return w
def widths(q):
 h=.5*(abs(np.cos(q[:,2:]))+abs(np.sin(q[:,2:])));return (q[:,:2]+h).max(0)-(q[:,:2]-h).min(0)
def proof(o):
 from scipy.spatial import ConvexHull
 l=get(o);p=np.c_[np.zeros(3),[0,.4,.8],np.full(3,P/4)];log=[]
 for nm,order,box in [('registered order',[0,1,2],0),('exchanged order',[0,2,1],0),('bounding-box relaxed decoder',[0,2,1],1)]:
  w=sw(l,p,order,0,box);bs=serialize(w);ck=verify(bs,3);assert all(t['reason']=='ok' for t in ck.values());log.append(dict(arm=nm,width=widths(w).tolist(),v20=ck));(o/('control_'+str(len(log))+'.csv')).write_bytes(bs)
 assert abs(log[0]['width'][0]-log[1]['width'][0]-.4)<1e-10 and log[2]['width'][0]>log[0]['width'][0]+.7
 # Independent cross-section via convex hull of all 16 vertex differences; no SAT-threshold code.
 r=np.random.default_rng(3492);report=[];worst=0;largest=0
 for h in range(72):
  n=5+h%7;q=np.c_[r.uniform(-2.2,2.2,(n,2)),r.uniform(-1.5,1.5,n)];ord=r.permutation(n);k=h%2;w=sw(l,q,ord,k);chk=verify(serialize(w),n);assert all(t['reason']=='ok' for t in chk.values());z=np.zeros(n);edges=0
  vv=[];box=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
  for ang in q[:,2]:
   c,s=np.cos(ang),np.sin(ang);vv.append(box@np.array([[c,s],[-s,c]]))
  for j,i in enumerate(ord):
   z[i]=vv[i][:,k].max()
   for b in ord[:j]:
    sides=(vv[b][:,None,:]-vv[i][None,:,:]).reshape(16,2);v=sides[ConvexHull(sides).vertices];d=q[i,1-k]-q[b,1-k]
    if not min(v[:,1-k])<d<max(v[:,1-k]):continue
    he=[]
    for a,c in zip(v,np.roll(v,-1,axis=0)):
     if min(a[1-k],c[1-k])<=d<=max(a[1-k],c[1-k]):
      t=(d-a[1-k])/(c[1-k]-a[1-k]);he.append(a[k]+(c[k]-a[k])*t)
    z[i]=max(z[i],z[b]+max(he));edges+=1
  err=np.max(abs(w[:,k]-z));worst=max(worst,err);largest=max(largest,edges);assert err<7e-5,(h,err);report.append([h,n,edges,err])
 res=dict(planted=log,number_independent_random_all_pair_hull_controls=len(report),worst_center_vs_unpadded_independent_hull=worst,max_precedence_edges=largest,controls=report);(o/'proof.json').write_text(json.dumps(res,indent=2));print({k:v for k,v in res.items() if k not in ['planted','controls']})
def start(n,k):
 r=np.random.default_rng(399906+n*100+k);m=int(np.ceil(np.sqrt(n)));x,y=np.meshgrid(np.arange(m),np.arange(m));x=np.c_[x.ravel(),y.ravel()];i=r.permutation(len(x))[:n]
 if k%2==0:pos=x[i]+r.normal(0,.17,(n,2))
 else:pos=r.uniform(0,m,(n,2))
 ang=r.choice([-.44,0.,0.,.44,P/4,-P/4],n)+r.normal(0,.035,n)
 return np.c_[pos,ang]
def main(o,m):
 l=get(o);records=[];steps=3072
 for n,H in [(11,3.92),(18,4.90)]:
  rows=[];best=None
  for k in range(32):
   p=np.ascontiguousarray(start(n,k));w=np.empty_like(p);st=np.zeros(7);t=time.monotonic();l.run(p.ctypes.data,n,m,steps,128555+k*811+n,w.ctypes.data,st.ctypes.data);bs=serialize(w);ck=verify(bs,n);assert all(t['reason']=='ok' for t in ck.values());side=max(DD(t['side']) for t in ck.values());assert abs(float(side)-st[0])<2e-8
   row=dict(k=k,input=hashlib.sha256(serialize(p)).hexdigest(),side=str(side),gate=side<=DD(str(H)),different_orders_accepted=st[1],accepted=st[2],mutation_proposals=st[3],full_sweeps=st[4],runtime=time.monotonic()-t)
   if best is None or side<best[0]:best=side,k;(o/f'best_{m}_{n}.csv').write_bytes(bs);row['newbest']={'sha256':hashlib.sha256(bs).hexdigest(),'v20':ck}
   rows.append(row);z=dict(n=n,H=H,count=len(rows),records=rows,best=[str(best[0]),best[1]],success=sum(r['gate'] for r in rows),median=str(statistics.median(DD(r['side']) for r in rows)));(o/f'arm_{m}.json').write_text(json.dumps(records+[z],indent=2))
   if k%8==7:print(m,n,k,z['success'],z['best'],flush=True)
  records.append(z)
if __name__=='__main__':(proof(Path(sys.argv[1])) if len(sys.argv)==2 else main(Path(sys.argv[1]),int(sys.argv[2])))
