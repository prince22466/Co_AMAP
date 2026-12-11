from pathlib import Path
import numpy as np,sys,json,ctypes as C,hashlib,copy
from decimal import Decimal as DD
from cavity import half
from transfer import read,length
from choose import align
from transfer_patch import serialize,verify,group
H=Path(__file__).parent
DP=C.POINTER(C.c_double);lib=C.CDLL(str(H/'cut.so'));lib.cuts.argtypes=[C.c_int,DP,C.c_double,C.c_double,C.c_double,C.c_double,DP];lib.cuts.restype=C.c_int
P=lambda a:a.ctypes.data_as(DP)
def rep(p,tr):
 q=align(p)
 if tr:q[:,:2]=q[:,[1,0]];q[:,2]=np.pi/2-q[:,2]
 return align(q)
def measure(p,T,eps):
 h=half(p[:,2,None]);lo=p[:,:2]-h;hi=p[:,:2]+h;b=np.ascontiguousarray(np.c_[lo[:,0],hi[:,0],lo[:,1],hi[:,1]]);W,H=hi.max(0);C0=np.zeros((2*len(p)+2,7));k=lib.cuts(len(p),P(b),W,H,T,eps,P(C0));a=C0[:k];return a,b,W,H
def select(p,T,x,y,d,eps):
 A,b,W,H=measure_cache(p,T,eps);dx=max(0,W-T);dy=max(0,H-T);l=b[:,1]-eps<=x;r=(~l)&(b[:,0]-dx+eps>=x)
 inside=l if d==0 else r;bottom=(b[:,3]-eps<=y);top=(~bottom)&(b[:,2]-dy+eps>=y)
 if dy==0:bottom[:]=True;top[:]=False
 q=p.copy();q[r,0]-=dx;q[top,1]-=dy;return q[inside&(bottom|top)]
def measure_cache(p,T,eps):
 ht=half(p[:,2,None]);lo=p[:,:2]-ht;hi=p[:,:2]+ht;b=np.ascontiguousarray(np.c_[lo[:,0],hi[:,0],lo[:,1],hi[:,1]]);return None,b,*hi.max(0)
def vet(p):
 # Exact final verification covers original within-block contacts, nominal
 # event touching, and all newly joined seams. Guards are not scored as wins.
 p=align(p);p[:,:2]*=1+3e-8;bb=serialize(p);ck=verify(bb,len(p));return bb,ck
def obj(x):return max(DD(z['side']) for z in x.values()) if all(z['reason']=='ok' for z in x.values()) else None
def fixture():
 p=np.array([(i+.5,j+.5,0.) for i in [0,1,3,4,5] for j in range(6) if j!=(1 if i<2 else 4)],float)
 a,b,W,H=measure(p,5.,0.);c=a[np.argmax(a[:,6])];s=a[np.argmax(a[:,2]+a[:,4])];x,yl,nl,yr,nr,cy,cn=s;q=np.r_[select(p,5.,x,yl,0,0.),select(p,5.,x,yr,1,0.)]
 bb=serialize(q);v=verify(bb,len(q));assert int(c[6])<25 and len(q)==25 and obj(v)==DD(5);return dict(common=int(c[6]),staggered=len(q),staggered_cut=[x,yl,yr],v20=v)
def main(src,out):
 out.mkdir(parents=True,exist_ok=True);data=read(src,[371,*range(372,521)]);sv=verify(group(src,371),371);orig=DD(sv['decimal']['side']);T=float(orig)-.0005;eps=2e-8
 controls=fixture();rows=[];lib=dict();best=[None,None];seen=0
 meta={'target':371,'baseline':str(orig),'strict_test_side':T,'donors':'all available complete S13 n=372..520; x-first and y-first cuts; both sides may donate independently','tolerance':eps,'decision':'validate maxima as positive witnesses, none of the numeric screens is a global packing bound; no new target or tuning after failure','controls':controls}
 (out/'registration.json').write_text(json.dumps(meta,indent=2))
 for n in sorted(set(data)-{371}):
  for tr in (0,1):
   p=rep(data[n],tr);a,b,W,G=measure(p,T,eps);seen+=len(a);s=a[:,2]+a[:,4];mx=[int(max(a[:,6])),int(max(s))]
   rows.append([n,tr,len(a),*mx])
   for arm,i in enumerate([a[:,6].argmax(),s.argmax()]):
    if best[arm] is None or mx[arm]>best[arm][0]:best[arm]=(mx[arm],n,tr,a[i].tolist())
   # For each possible component count keep only the narrowest conservative
   # geometric width of its guaranteed region. Horizontal layouts can be
   # translated to either side when combined.
   for r in a:
    x,yl,nl,yr,nr,cy,cn=r
    for d,w,y,c in [(0,x,yl,int(nl)),(1,min(T,W)-x,yr,int(nr))]:
     if c<1:continue
     if c not in lib or w<lib[c][0]:lib[c]=(w,n,tr,x,y,d)
 # Include a separate certified plain-grid wall section for either hand.
 for i in range(1,int(T)+1):
  c=i*int(T)
  if c not in lib or i<lib[c][0]:lib[c]=(i,-i,0,0.,0.,0)
 def piece(t):
  w,n,tr,x,y,d=t
  if n<0:return np.array([(i+.5,j+.5,0.) for i in range(-n) for j in range(int(T))])
  p=rep(data[n],tr);return select(p,T,x,y,d,eps)
 def save(q,key):
  bb,v=vet(q);value=obj(v);r=dict(n=len(q),side=None if value is None else str(value),v20=v,hash=hashlib.sha256(bb).hexdigest());(out/(key+'.csv')).write_bytes(bb);return r
 rec=[]
 for arm,(count,n,tr,r) in enumerate(best):
  p=rep(data[n],tr);x,yl,nl,yr,nr,cy,cn=r
  if not arm:yl=yr=cy
  q=np.r_[select(p,T,x,yl,0,eps),select(p,T,x,yr,1,eps)];assert len(q)==count;rec.append(dict(arm=['common','staggered'][arm],donor=n,transposed=tr,x=x,y_left=yl,y_right=yr,**save(q,'witness_'+str(arm))))
 top=max(((i+j,-(a[0]+b[0]),i,j) for i,a in lib.items() for j,b in lib.items() if a[0]+b[0]<=T+1e-12))
 _,_,i,j=top;a,b=lib[i],lib[j];qa=align(piece(a));qb=align(piece(b));ha=half(qa[:,2]);width=max(qa[:,0]+ha);qb[:,0]+=width;q=np.r_[qa,qb];assert len(q)==i+j;rec.append(dict(arm='mixed',left=i,right=j,left_spec=a,right_spec=b,**save(q,'witness_2')))
 offer=None
 for k,r in enumerate(rec):
  if r['n']>=371 and r['side'] and DD(r['side'])<orig:
   bb=(out/('witness_'+str(k)+'.csv')).read_bytes();import io,csv
   poses=np.array([[float(z[t]) for t in ('x','y','angle')] for z in csv.DictReader(io.StringIO(bb.decode()))]);offer=save(poses[:371],'offer_371')
   if not offer['side'] or not DD(offer['side'])<orig:offer=None
 result=dict(**meta,source_sizes=(len(data)-1),conditional_cut_positions=seen,per_arm=rec,shared_vs_staggered_cases_improved=sum(r[4]>r[3] for r in rows),pool_counts=len(lib),best_count_shortfall=371-max(r['n'] for r in rec),offer=offer)
 (out/'case_counts.json').write_text(json.dumps(rows));(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
