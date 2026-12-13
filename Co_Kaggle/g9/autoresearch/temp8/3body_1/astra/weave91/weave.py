import os,json,math,sys,csv,pathlib,itertools
from collections import Counter
import numpy as np
from shared import matrix,checks
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
P=1.000012;EPS=3e-6;L=9.999
def comp(ij,avail):
 rem=set(avail);com=[]
 while rem:
  k=rem.pop();q=[k];g={k}
  while q:
   i,j=q.pop()
   for e in [(i+1,j),(i-1,j),(i,j-1),(i,j+1)]:
    if e in rem:rem.remove(e);q.append(e);g.add(e)
  com.append(g)
 return com
def mesh(L):
 m=int(math.floor(L));u=np.arange(1,m+1)*(L/(1+m));return np.array(list(itertools.product(u,u)))
def grain(bearing,tip,ph,L,radius):
 c,s=math.cos(bearing),math.sin(bearing);R=np.array([[c,-s],[s,c]]);ij=np.array(list(itertools.product(range(-9,10),repeat=2)));xy=(ij+ph)*P@R.T+tip
 sz=(abs(c)+abs(s))*.5
 yes=(np.min(np.minimum(xy,L-xy),1)>sz+EPS)&(np.sum(((xy-tip)/radius)**2,axis=1)<1)
 ij=ij[yes];xy=xy[yes];pts=mesh(L);hit=np.max(abs((pts[None,:,:]-xy[:,None,:])@R),axis=2)<.5-2e-6
 # Sum of 1 minus distinct mesh points strictly buried by each (nonoverlapping) grain tile.
 w=1-hit.sum(1);return dict(indices=ij,p=np.c_[xy,np.full(len(xy),bearing)],w=w)
def choose(src,allowed,required=None):
 ij=src['indices'];p=src['p'];w=src['w']; ids={tuple(e):k for k,e in enumerate(ij)}
 # Whole selected train retained, even if a member covers two mesh points; avoid such cost in other teeth.
 ok=allowed&(w>=0)
 if required is not None:
  if not np.all(allowed[required]):return []
  ok[required]=True
 cc=comp(ij,[tuple(e) for e in ij[ok]])
 best=[]
 for g in cc:
  ix=[ids[k] for k in sorted(g)]
  if required is not None and not set(required).issubset(ix):continue
  if len(ix)>=5 and (not best or (sum(w[ix]),len(ix))>(sum(w[best]),len(best))):best=ix
 return best
def shape(k):
 # Unequal off-center elliptical reaches overlap: B is not an immutable halfplane of A.
 configs=[(math.pi/4,-math.atan(.5),[3.45,3.8],[6.4,6.0],[4.5,4.0],[4.1,4.5]),
          (math.atan(.5),-math.pi/4,[3.55,5.9],[6.2,3.7],[4.0,4.5],[4.5,4.1])]
 return configs[k]
def profile():
 opts=[];pairs=0
 phases=[np.array(p) for p in itertools.product((.0,.25,.5,.75),repeat=2)]
 for z in range(2):
  a,b,u,v,ra,rb=shape(z);left=[grain(a,np.array(u),ph,L,np.array(ra)) for ph in phases];right=[grain(b,np.array(v),ph,L,np.array(rb)) for ph in phases]
  for ii,A in enumerate(left):
   for jj,B in enumerate(right):
    C=matrix(A['p'],B['p'])<3e-6
    for priority in [0,1]:
     s,t=(B,A) if priority else (A,B);conf=C.T if priority else C
     for row in [-1,0,1]:
      # Promote a complete longitudinal row (up to ellipse/wall clip) on either grain;
      # clip the opposite grain against all actual chosen squares, not its bounding rectangle.
      rr=np.flatnonzero(s['indices'][:,1]==row)
      if len(rr)<4:continue
      i=choose(s,np.ones(len(s['p']),bool),rr)
      if not i:continue
      j=choose(t,~conf[i].any(0))
      if not j:continue
      p=np.r_[s['p'][i],t['p'][j]];delta=int(sum(s['w'][i])+sum(t['w'][j]));pairs+=1
      opts.append((delta,len(p),[z,ii,jj,priority,row],p,[len(i),len(j)],len(rr)))
 opts.sort(key=lambda o:(o[0],o[1]),reverse=True);return opts,pairs

def intervals(p,L,trans,anchor,phase):
 m=int(L);s=.5+EPS;end=L-s;free=L-2*s-(m-1)*P
 # First, last, or independently spread lanes (minimum normal separation is always P).
 ys=s+np.arange(m)*P+free*(np.linspace(0,1,m) if anchor==2 else anchor)
 out=[];segs=[]
 for y in ys:
  ban=[]
  for x0,y0,theta in p:
   if trans:x0,y0=y0,x0;theta=math.pi/2-theta
   dxdy=y-y0;c=math.cos(theta);ss=math.sin(theta);h=(1+abs(c)+abs(ss))*.5+EPS
   if abs(dxdy)>=h:continue
   lo,hi=-h,h
   for vx,vy in [(c,ss),(-ss,c)]:
    if abs(vx)<1e-14:
     if abs(vy*dxdy)>=h:lo=1;hi=-1;break
    else:
     f,g=sorted(((-h-vy*dxdy)/vx,(h-vy*dxdy)/vx));lo=max(lo,f);hi=min(hi,g)
   if lo<=hi:ban.append((max(s,x0+lo),min(end,x0+hi)))
  gap=[];start=s
  for lo,hi in sorted(ban):
   if hi<lo:continue
   if lo>start:gap.append((start,lo))
   start=max(start,hi)
  if start<end-1e-10:gap.append((start,end))
  for lo,hi in gap:
   k=1+int((hi-lo)//P);xx=lo+phase*(hi-lo-(k-1)*P)+np.arange(k)*P
   for x in xx:out.append([y,x,0] if trans else [x,y,0])
   segs.append((float(y),k))
 return np.array(out).reshape(-1,3),segs
def union(a,b):
 if not len(a) or not len(b):return np.r_[a,b]
 ed=np.max(abs(a[:,None,:2]-b[None,:,:2]),axis=2)<1+2e-6
 g=csr_matrix(ed);lt=maximum_bipartite_matching(g,perm_type='column');rt={j:i for i,j in enumerate(lt) if j>=0}
 sl=set(np.flatnonzero(lt<0));sr=set();Q=list(sl)
 while Q:
  i=Q.pop()
  for j in np.flatnonzero(ed[i]):
   if j==lt[i] or j in sr:continue
   sr.add(j)
   if j in rt and rt[j] not in sl:sl.add(rt[j]);Q.append(rt[j])
 p=np.r_[a[sorted(sl)],b[[j for j in range(len(b)) if j not in sr]]]
 assert len(p)==len(a)+len(b)-sum(lt>=0);return p
def fit(p,L,verify=True):
 H=[intervals(p,L,False,a,f)[0] for a,f in itertools.product((0,1,2),(.0,.5,1.))]
 V=[intervals(p,L,True,a,f)[0] for a,f in itertools.product((0,1,2),(.0,.5,1.))]
 best=max((union(a,b) for a,b in itertools.product(H,V)),key=len)
 q=np.r_[p,best];ch=checks(q) if verify else {};assert all(v['reason']=='ok' and float(v['side'])<=L+1e-7 for v in ch.values()),ch
 return q,dict(fixed=len(p),H=len(p)+max(map(len,H)),V=len(p)+max(map(len,V)),mixed=len(q),checks=ch)
def toy():
 rng=np.random.default_rng(4471)
 # Search for a positive control on a small side independently of the actual n91 experiment.
 for z in range(60):
  l=[4.75,5.55,5.85][z%3];p=np.c_[rng.uniform(.8,l-.8,(2,2)),[math.pi/4,-math.atan(.5)]]
  if matrix(p[:1],p[1:])[0,0]<2e-6:continue
  q,r=fit(p,l,False)
  if r['mixed']>max(r['H'],r['V']):
   q,r=fit(p,l);r.update(box=l,seed=z,screened_control_attempts=z+1)
   print('toy',z,l,r['H'],r['V'],r['mixed'],flush=True)
   np.savetxt('toy.csv',q,delimiter=',',header='x,y,angle',comments='',fmt='%.16g');pathlib.Path('toy.json').write_text(json.dumps(r,indent=2)+'\n');return
 raise ValueError('control did not establish mixed-lane improvement')
def scan():
 o,k=profile();best=o[0];print('screen',k,best[:3],best[4:],dict(Counter(81+x[0] for x in o)),flush=True);pathlib.Path('gate.json').write_text(json.dumps(dict(profile_arms=k,best=best[2],grain_sizes=best[4],whole_row=best[5],max_stabbing=81+best[0],n_pass=sum(x[0]>=10 for x in o),distribution=Counter(81+x[0] for x in o)),indent=2)+'\n')
 seen=[];res=[]
 for d,n,key,p,sz,rl in o:
  if d<10 or len(seen)>=4:break
  if any(k[:3]==key[:3] for k in seen):continue
  seen.append(key);q,r=fit(p,L);r.update(key=key,cap=81+d,sz=sz);res.append(r);print(key,r['H'],r['V'],r['mixed'],flush=True)
  np.savetxt('real_'+str(len(seen))+'.csv',q,delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
 pathlib.Path('actual.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__': {'toy':toy,'scan':scan}[sys.argv[1]]()
