import os,sys,hashlib,csv,math,json
from pathlib import Path
from decimal import Decimal as D
import numpy as np,pandas as pd
from fractions import Fraction as F
from certify import run,core,pins,need
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
L=9.946
def pack(rows,f):
 np.savetxt(f,rows,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');rs=list(csv.DictReader(open(f)));routes={}
 for row in rs:
  x,y,t=[F(row[k])for k in ('x','y','angle')];need(abs(t)<1,'taylor range')
  c=sum((-1)**k*t**(2*k)/math.factorial(2*k)for k in range(9));s=sum((-1)**k*t**(2*k+1)/math.factorial(2*k+1)for k in range(9))
  h=(abs(c)+abs(s))/2+F(1,10**14)
  need(min(x,y,F('9.946')-x,F('9.946')-y)>h,'fixed-box wall')

 for mode in ['raw','round_trip','default']:
  rr=rs if mode=='raw' else pd.read_csv(f,float_precision='round_trip' if mode=='round_trip' else None).astype(str).to_dict('records')
  _,_,s,msg=metric(len(rr),[dict(square_id=str(i),**r)for i,r in enumerate(rr)]);need(msg=='ok' and D(s)<D('9.946001'),msg);routes[mode]=s
 return dict(n=len(rs),routes=routes,sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest())
def core_from_s13(rows):
 w=np.array([[float(r[k])for k in ('x','y','angle')]for r in rows]);w[:,:2]*=1+3e-8;h=.5*(abs(np.cos(w[:,2]))+abs(np.sin(w[:,2])));w[:,:2]+=(L-(w[:,:2]+h[:,None]).max(0)-(w[:,:2]-h[:,None]).min(0))/2;return w
def caprow(w,socks):
 eps=1e-6;lo=.5+eps;hi=L-lo;corn=np.array([[x,y,0]for x in (lo,hi) for y in (lo,hi)]);a0=list(corn)
 for z in range(4):
  n=np.array([(z%2),1-(z%2)]);e=n[::-1];p=n*(lo if z<2 else hi);allowed=[(lo+1+eps,hi-1-eps)]
  for x,y,a in np.r_[w,np.array(socks).reshape(-1,3)]:
   c,s=math.cos(a),math.sin(a);dirs=[(1,0),(0,1),(c,s),(-s,c)];inf=-1e30;sup=1e30
   for vec in dirs:
    ax=np.array(vec);v=e@ax;o=(np.array([x,y])-p)@ax;r=(abs(ax[0])+abs(ax[1])+abs(ax@[c,s])+abs(ax@[-s,c]))/2+eps
    if not abs(v)>1e-10:
     if abs(o)>=r:inf,sup=1.,0.;break
    else:
     a1,b1=sorted([(o-r)/v,(o+r)/v]);inf=max(inf,a1);sup=min(sup,b1)
   if inf<sup:
    nxt=[]
    for l,h in allowed:
     if l<=min(h,inf):nxt.append((l,min(h,inf)))
     if max(l,sup)<=h:nxt.append((max(l,sup),h))
    allowed=nxt
  stop=-1e30
  for l,h in allowed:
   u=max(l,stop)
   while u<=h:
    a0.append([*(p+e*u),0]);u+=1+eps
   stop=u
 return np.r_[w,np.array(a0),np.array(socks).reshape(-1,3)]
def margins(p,socks):
 ps=np.array(p);out=[]
 for x,y,a in socks:
  d=ps-[x,y];c,s=np.cos(a),np.sin(a);out.append(float(np.maximum(abs(d@[c,s]),abs(d@[-s,c])).min()-.5))
 return out
def main(path):
 need(hashlib.sha256(path.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong baseline')
 rs={}
 for row in csv.DictReader(open(path)):
  n=int(row['n'])
  if n>89:break
  rs.setdefault(n,[]).append(row)
 w=core_from_s13(rs[55]);q=pack(w,'core.csv')
 boxes=[[0.6908293457031252,3.505139404296876,-0.5284563814266032],[3.4808571777343755,0.729680908203125,-0.7570195188215638],[9.252742431640627,7.526276123046877,0.4901068617294622],[6.482140380859376,9.209034423828125,-0.7692913651246489]]
 p=np.array(pins())/1e6;p0=p.copy()
 p0[np.isclose(p,.74)]=.974;p0[np.isclose(p,L-.74)]=L-.974
 old=margins(p0,boxes);new=margins(p,boxes)
 need(min(old)>0.001 and max(new)<-.001,'socket controls')
 g=[pack(caprow(w,s),f)for s,f in [([], 'ordinary.csv'),(boxes,'four_ports.csv')]]
 need(g[0]['n']==87,'sharp bound')
 bases={}
 for n in {55,87,88,89,*[r['n']for r in g]}:
  if n not in rs:bases[n]=str(math.ceil(math.sqrt(n)))
  else:_,_,v,msg=metric(n,rs[n]);need(msg=='ok','bad baseline');bases[n]=v
 for r in [q,*g]:r['own_side_gain']=str(D(bases[r['n']])-D(r['routes']['raw']))
 return dict(target=89,side=L,baseline=bases,core=q,fixtures=g,ordinary_pin_misses=old,adapted_pin_misses=new,all_position_bearing_nodes=run(core('core.csv')),arbitrary_entrant_cap=32,whole_cap=87)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
