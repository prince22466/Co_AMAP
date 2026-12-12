"""Frozen index-five 82->83: one matched finite pose registration."""
from pathlib import Path
import sys,csv,math,json,itertools,io,time,hashlib,warnings
import numpy as np,pandas as pd
from scipy.sparse import coo_matrix,csr_matrix,vstack
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from decimal import Decimal as D
from fractions import Fraction as F
L=9.560534;BETA=math.atan2(3,4);ARMS=['old','plus','minus','joint']
def need(t,m):
 if not t:raise ValueError(m)
def route(rows):
 f=io.StringIO();cols=['x','y','angle'];w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows([{k:e[k]for k in cols}for e in rows]);out={}
 for k,m in [('raw',None),('round_trip','round_trip'),('default',None)]:
  r=rows if k=='raw'else pd.read_csv(io.StringIO(f.getvalue()),float_precision=m).astype(str).to_dict('records');_,_,ss,reason=metric(len(r),[dict(v,square_id=str(i))for i,v in enumerate(r)]);out[k]=dict(side=ss,reason=reason)
 return out
def make(f):
 R=[]
 for t in csv.DictReader(open(f)):
  if int(t['n'])==82:R.append(t)
  if len(R)==82:break
 need(len(R)==82,'source only');q=np.array([[float(r[k])for k in('x','y','angle')]for r in R]);tilt=abs(q[:,2])>.02;P=q[tilt,:2];A=q[~tilt,:2];U=np.array([[1,1],[-1,1]])/math.sqrt(2);uv=P@U;uv-=uv.min(0);I=np.rint(uv).astype(int);need(set(map(tuple,I))==set(itertools.product(range(5),repeat=2))and len(P)==25 and abs(uv-I).max()<1e-7 and abs(q[tilt,2]-math.pi/4).max()<1e-7,'5x5 core')
 h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])));lo=(q[:,:2]-h[:,None]).min(0);hi=(q[:,:2]+h[:,None]).max(0);s=float(max(hi-lo));q[:,:2]+=((L-(hi-lo))*.5-lo);P=q[tilt,:2];A=q[~tilt,:2];C=P.mean(0)
 gen=[];tag=[]
 def add(x,y,a,t):
  hh=(abs(math.cos(a))+abs(math.sin(a)))/2
  if min(x-hh,y-hh,L-x-hh,L-y-hh)<2e-6:return
  z=[round(x,11),round(y,11),a]
  if z not in gen:gen.append(z);tag.append(t)
 for r in q:add(*r,'dia'if r[2]>.1 else'ax')
 need(len(gen)==82,'recover');ph=sorted(set(tuple(round(float(v%1),10)%1 for v in t)for t in A))
 for px,py in ph:
  for i,j in itertools.product(range(11),repeat=2):add(i+px,j+py,0,'ax')
 corners=set(tuple(round(x,10)for x in z)for r in A for z in (r+[-.5,-.5],r+[-.5,.5],r+[.5,-.5],r+[.5,.5]))
 anchor=np.array(min(corners,key=lambda z:(round(float(np.square(np.array(z)-C).sum()),9),z)))
 for sig,t in [(1,'plus'),(-1,'minus')]:
  e=np.array([.8,sig*.6]);g=np.array([-sig*.6,.8])
  for i,j in itertools.product(range(-15,16),repeat=2):
   x,y=anchor+(i+.5)*e+(j+.5)*g;add(x,y,sig*BETA,t)
 return np.array(gen),np.array(tag),R,dict(grid_residual=float(abs(uv-I).max()),raw_span=s,bank_phases=ph,anchor=anchor.tolist(),core_center=C.tolist(),vertex_pitches={'positive':[[2,1,1,2],[-1,2,-2,1]]},pool={t:tag.count(t)for t in set(tag)})
def graph(q):
 n=len(q);a=q[:,2];al=np.cos(a);be=np.sin(a);A=[]
 for i in range(n):
  d=q[:,:2]-q[i,:2];c,s=al[i],be[i];mx=np.maximum.reduce([abs(d[:,0]*c+d[:,1]*s),abs(d[:,1]*c-d[:,0]*s),abs(d[:,0]*al+d[:,1]*be),abs(d[:,1]*al-d[:,0]*be)])
  rad=.5+.5*(abs(c*al+s*be)+abs(s*al-c*be));p=mx<rad-1e-6;p[i]=False;A.append(int.from_bytes(np.packbits(p,bitorder='little').tobytes(),'little'))
 return A
def bits(p):
 while p:
  q=p&-p;yield q.bit_length()-1;p^=q
def cliques(N,A):
 out=[]
 def expand(r,p,x):
  if not p:
   if not x:out.append(r)
   return
  u=max(bits(p|x),key=lambda i:(p&A[i]).bit_count());v=p&~A[u]
  while v:
   f=v&-v;i=f.bit_length()-1;expand(r|f,p&A[i],x&A[i]);p^=f;x|=f;v^=f
 expand(0,(1<<N)-1,0);return sorted(out)
def writeq(path,q):
 z=q.copy();z[:,:2]*=1+3e-7;np.savetxt(path,z,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');return route(list(csv.DictReader(open(path))))
def arm(q,t,label,solver=True,frozen=None):
 inc=np.flatnonzero(np.isin(t,['ax','dia']+(['plus']if label=='plus'else ['minus']if label=='minus'else ['plus','minus']if label=='joint'else [])));z=q[inc];v=t[inc];n=len(z);A=graph(z);C=cliques(n,A);x=[];y=[]
 for i,b in enumerate(C):
  ids=list(bits(b));x.extend([i]*len(ids));y.extend(ids)
 mat=coo_matrix((np.ones(len(x)),(x,y)),shape=(len(C),n)).tocsr()
 if solver:
  lp=linprog(np.ones(len(C)),A_ub=-mat.T,b_ub=-np.ones(n),bounds=(0,None),method='highs',options={'threads':1})
  mult=np.ceil(np.maximum(lp.x,0)*10000000-1e-9).astype(int);defi=np.maximum(0,10000000-mat.T@mult).astype(int)
  cost=int(mult.sum()+defi.sum());up=cost//10000000
  # lexicographic count first; actual hardware stops, not a claim of matched CPU time. Source incumbent always retained.
  obj=-np.ones(n)*1000-np.isin(v,['plus','minus'])*.5
  if label=='joint':obj-=.0001*(v=='minus')
  con=[LinearConstraint(mat,-np.inf,1),LinearConstraint(np.ones((1,n)),82,np.inf)]
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');h=milp(obj,integrality=np.ones(n),bounds=Bounds(0,1),constraints=con,options={'time_limit':34,'mip_rel_gap':0,'threads':1,'random_seed':43})
  known=list(range(82));ids=known if h.x is None else np.flatnonzero(h.x>.5).tolist();need(len(ids)>=82,'floor');r=writeq(Path(label+'.csv'),z[ids]);suc=all(e['reason']=='ok'and D(e['side'])<=D(str(L))for e in r.values())
  if not suc and ids!=known:
   print('rejected proposed pose',label,len(ids),r,flush=True);ids=known;r=writeq(Path(label+'.csv'),z[ids])
  raw=dict(ids=ids,mult=[[i,int(w)]for i,w in enumerate(mult)if w],singleton_repairs=[[i,int(w)]for i,w in enumerate(defi)if w],cap=up,status=int(h.status),message=h.message,dual=None if h.mip_dual_bound is None else float(h.mip_dual_bound))
 else:raw=frozen;ids=raw['ids'];r=route(list(csv.DictReader(open(label+'.csv'))));rr=pd.read_csv(label+'.csv',float_precision='round_trip').to_numpy();zz=z[ids].copy();zz[:,:2]*=1+3e-7;need(np.allclose(rr,zz,rtol=0,atol=1e-14),'serialized identity')
 vals=np.zeros(n,dtype=np.int64);cash=0
 for i,w in raw['mult']:
  b=C[i];need(isinstance(w,int)and w>0,'weights')
  for u in bits(b):
   for vv in bits(b&~((1<<(u+1))-1)):need((A[u]>>vv)&1,'clique'); 
   vals[u]+=w
  cash+=w
 for i,w in raw['singleton_repairs']:need(w>0,'singleton');vals[i]+=w;cash+=w
 need(vals.min()>=10**7 and cash//10**7==raw['cap'],'cover');need(all(h['reason']=='ok'for h in r.values()),'parser');return dict(n=n,maximal_cliques=len(C),rational_graph_upper=str(F(cash,10**7)),count=len(ids),types={s:int(np.sum(v[ids]==s))for s in ['ax','dia','plus','minus']},v20=r,solver=raw)
def main(f,generate):
 q,t,R,info=make(f);control=route(R);out={}
 for a in ARMS:
  if generate:out[a]=arm(q,t,a);print(a,out[a]['count'],out[a]['types'],out[a]['rational_graph_upper'],out[a]['solver']['message'],file=sys.stderr,flush=True);Path('search.json').write_text(json.dumps(out))
  else:out[a]=arm(q,t,a,False,json.load(open('search.json'))[a]['solver'])
 return dict(source=control,source_sha=hashlib.sha256(f.read_bytes()).hexdigest(),target=L,preflight=info,arms={a:{k:v for k,v in z.items()if k!='solver'}|dict(state=z['solver']['message'])for a,z in out.items()})
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1]),'--generate'in sys.argv),sort_keys=True,indent=2))
