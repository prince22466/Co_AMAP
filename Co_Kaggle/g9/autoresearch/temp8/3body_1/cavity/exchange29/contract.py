"""One bounded two-endpoint contraction: identical schedules, no reference graph or poses here."""
from fit import *
def fold(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def solve(z,hold,mode):
 z=np.ascontiguousarray(z.copy());z[:,2]=fold(z[:,2]);z[abs(z[:,2])<.003,2]=0
 L=length(z);gap0,_=sap(z,L,ALL);ij=np.ascontiguousarray(ALL[gap0<1.6]);x=np.r_[z.ravel(),L+.01];f=np.zeros_like(x);f[-1]=1;last=[None,None]
 def cb(z,part):
  if last[0] is None or not np.array_equal(last[0],z):last[:]=[z.copy(),sap(z[:-1],z[-1],ij)]
  return last[1][part]
 bounds=[(v-.48,v+.48) if j%3!=2 else (v-.30,v+.30) for j,v in enumerate(x[:-1])]+[(5.90,6.65)]
 for i in range(29):
  a=z[i,2]
  if a==0:bounds[3*i+2]=(0.,0.)
  if mode and i in hold:bounds[3*i+2]=tuple(sorted((.65*a,1.35*a)))
 r=minimize(lambda x:(x[-1],f),x,jac=True,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=lambda x:cb(x,0)-5e-10,jac=lambda x:cb(x,1))],options=dict(maxiter=70 if mode else 100,ftol=1e-12))
 return r.x[:-1].reshape(n,3)
def run(out,m):
 bb0=(out/f'best_{m}.csv').read_bytes();q0=center(read(out/f'best_{m}.csv',[29])[29]);q0[:,2]=fold(q0[:,2]);tiles=list(np.where(abs(q0[:,2])>.08)[0]);assert len(tiles)==15
 # Every possible tile to turn positive; independently move a tilted square to the axis family. Nearest=local exchange, farthest candidate set spans the whole 15-tile cluster via 4 graph-distance quantiles.
 jobs=[(-1,-1)];d=cdist(q0[:,:2],q0[:,:2])
 for a in tiles:
  near=sorted(set(tiles)-{a},key=lambda b:d[a,b])
  for b in [-1,near[0],near[2],near[5],near[9],near[-1]]:jobs.append((a,b))
 rows=[];best=(max(DD(z['side']) for z in verify(bb0,n).values()),bb0,-1);t0=time.monotonic();pool=[]
 for it,(a,b) in enumerate(jobs):
  q=q0.copy()
  if a>=0:q[a,2]*=-1
  if b>=0:q[b,2]=0
  z=solve(q,[a],1);p=align(z);p[:,:2]+=1e-5;lp=refit(p,6.8,.34,clearance=1.5e-8)
  rec=dict(i=it,a=int(a),b=int(b),side=None,polished=False)
  if lp:
   v,p=lp;rec['side']=v;pool.append((v,it,z.copy()));bb=serialize(p)
   if v<float(best[0])+4e-7:
    ck=verify(bb,29)
    if all(t['reason']=='ok' for t in ck.values()):
     side=max(DD(t['side']) for t in ck.values());rec['verified']=str(side)
     if side<best[0]:best=(side,bb,it)
  rows.append(rec)
  if it%18==0:print(m,it,best[0],round(time.monotonic()-t0,1),flush=True)
 # identical, preregistered 8 landscapes per arm. Numerical ties count once.
 selected=[]
 for vi,it,zi in sorted(pool,key=lambda e:e[0]):
  if len(selected)==8:break
  if any(np.linalg.norm(zi[:,:2]-p[:,:2],axis=1).max()<.01 for _,p in selected):continue
  selected.append((it,zi))
 for it,zi in selected:
  z=solve(zi,[],0);p=align(z);p[:,:2]+=1e-6;lp=refit(p,6.8,.34,clearance=8e-10)
  if not lp:continue
  bb=serialize(lp[1]);ck=verify(bb,29)
  if not all(t['reason']=='ok' for t in ck.values()):continue
  side=max(DD(t['side']) for t in ck.values());rows[it]['polished']=str(side)
  if side<best[0]:best=(side,bb,it)
 side,bb,it=best;(out/f'contract_best_{m}.csv').write_bytes(bb);ck=verify(bb,29)
 rec=dict(input_sha=hashlib.sha256(bb0).hexdigest(),output_sha=hashlib.sha256(bb).hexdigest(),side=str(side),i=it,v20=ck,elapsed_s=time.monotonic()-t0,rows=rows)
 (out/f'contract_{m}.json').write_text(json.dumps(rec));print(m,str(side),it,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
