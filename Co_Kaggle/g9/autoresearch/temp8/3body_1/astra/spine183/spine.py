import numpy as np,math,itertools,sys,json,csv
from scipy.ndimage import minimum_filter1d
from scipy.spatial import cKDTree
from pathlib import Path
D=np.array([.8,.6]);E=np.array([-.6,.8]);pitch=.04;H=pitch/2;CLR=2e-6
# Wall jaw bears, sleeve bears, and tangential register of their shared corner-on-edge contact.
RANGE=(0.,0.);SHIFT=(0.,0.)
TYPES=[(-math.atan2(5,12),math.atan2(3,4),-.32),(math.atan2(5,12),-math.atan2(3,4),.27),(-math.atan2(7,24),math.atan2(5,12),.36)]
def unit(a):return np.array([math.cos(a),math.sin(a)])
def support(a,d):return .5*(abs(unit(a)@d)+abs(unit(a+np.pi/2)@d))
def cap(which,side,L,y):
 a,b,off=TYPES[which];off+=SHIFT[0 if side==1 else 1];n=unit(a);e=unit(a+np.pi/2);h=support(a,np.array([1.,0.]));w=np.array([h if side==1 else L-h,y]);
 # Face-normal separation plus signed contact slide; the sleeve's opposite support corner hits the jaw's face.
 t=np.array([unit(b),unit(b+np.pi/2)]);dots=t@(-side*n);corner=.5*(np.sign(dots)[:,None]*t).sum(0);q=w+side*.5*n+e*off-corner
 return np.r_[w,a],np.r_[q,b]
def corner_v(q,side,D,E):
 t=np.array([unit(q[2]),unit(q[2]+np.pi/2)]);dot=t@(side*D);mid=.5*(np.where(abs(dot)<1e-10,0,np.sign(dot))[:,None]*t).sum(0);span=.5*sum(abs(t[abs(dot)<1e-10]@E));return q[:2]@E+mid@E,span

def test(L,K,j0,j1,y,ang,guard,broken):
 d=unit(ang);e=unit(ang+np.pi/2);M=K-4;W,Q=cap(j0,1,L,y);Z,Y=cap(j1,-1,L,0);u0=Q[:2]@d+support(Q[2],d)+.5;u1=u0+M-1;Yd=u1+.5+support(Y[2],d);dy=(Yd-Y[:2]@d)/d[1];Z[1]+=dy;Y[1]+=dy;ends=np.array([W,Q,Y,Z]);hs=np.array([support(a,np.array([1.,0.]))for a in ends[:,2]]);bm=np.minimum(ends[:,:2],L-ends[:,:2])-hs[:,None];
 dyL,ds=RANGE if guard else (0.,0.);eL=unit(TYPES[j0][0]+np.pi/2);eR=unit(TYPES[j1][0]+np.pi/2);du=abs(d[1])*dyL+abs(d@eL)*ds;dyR=dyL+(abs(d@eL)+abs(d@eR))*ds/abs(d[1]);motions=np.array([dyL,dyL+ds,dyR+ds,dyR]);
 if (bm < -motions[:,None]-1e-8).any():return None
 V=(np.arange(-int(L/pitch)-3,int(L/pitch)+4)*pitch);mesh=(1+np.arange(int(L)))-(math.ceil(L)-L)/2;XX,YY=np.meshgrid(mesh,mesh);pts=np.stack([XX.ravel(),YY.ravel()],1);uu,vv=pts@d,pts@e;extra=H+2e-8 if guard else 0;g0,s0=corner_v(Q,1,d,e);g1,s1=corner_v(Y,-1,d,e);staticcost=0
 for t,dm in zip(ends,motions):
  a=unit(t[2]);b=unit(t[2]+np.pi/2);staticcost+=np.count_nonzero((abs((pts-t[:2])@a)<.5-dm-2e-8)&(abs((pts-t[:2])@b)<.5-dm-2e-8))
 h=support(ang,np.array([1.,0.]));dp=np.zeros(len(V),dtype=int);hist=[];distance=int((.90+2*extra)/pitch+1e-9);BAD=999
 for i in range(M):
  u=u0+i;xy=u*d+V[:,None]*e;valid=(np.minimum(xy,L-xy)>=h-extra-du-1e-8).all(1)
  if i==0:valid &= abs(V-g0)<=.45+s0+extra+motions[1]+1e-9
  if i==M-1:valid &= abs(V-g1)<=.45+s1+extra+motions[2]+1e-9
  mask=abs(uu-u)<.5-du-2e-8;cost=(abs(V[:,None]-vv[mask])<.5-extra-2e-8).sum(1)
  if i:dp= np.repeat(dp.min(),len(dp)) if broken and i==M//2 else minimum_filter1d(dp,size=2*distance+1,mode='constant',cval=BAD)
  dp=np.where(valid,dp+cost,BAD);hist.append(dp)
 if dp.min()>=BAD:return (None,None)
 best=int(dp.min())+staticcost;j=int(dp.argmin());out=[]
 for i in reversed(range(M)):
  out.append(np.r_[(u0+i)*d+V[j]*e,ang]);
  if i:
   a,b=(0,len(V)) if broken and i==M//2 else (max(0,j-distance),min(j+distance+1,len(V)));j=a+int(hist[i-1][a:b].argmin())
 return best,np.r_[ends,np.array(out[::-1])]

def fill(p,L):
 # Construct upright rows, each longitudinal center gets its own collision interval against every spine tile.
 best=[]
 for swap in [0,1]:
  for phase in np.linspace(0,L-math.floor(L)-.0001,9):
   cand=[]
   for y in .500006+phase+np.arange(int(L))*1.000007:
    intervals=[(.500006,L-.500006)];
    for X,Y,a in p:
     if swap:X,Y,a=Y,X,-a
     dy=y-Y;c,s=math.cos(a),math.sin(a);r=.5*(1+abs(c)+abs(s))+8e-6
     if abs(dy)>=r:continue
     seg=[(X-r,X+r)];
     for ex,ey in [(c,s),(-s,c)]:
      if abs(ex)>1e-12:seg.append(tuple(sorted([X+(-r-ey*dy)/ex,X+(r-ey*dy)/ex])))
     lo=max(x for x,_ in seg);hi=min(y1 for _,y1 in seg)
     if lo>=hi:continue
     intervals=[w for a1,b1 in intervals for w in [(a1,min(b1,lo)),(max(a1,hi),b1)] if w[0]<=w[1]]
    for lo,hi in intervals:
     for x in np.arange(lo,hi+1e-12,1.000007):cand.append((y,x,0.) if swap else (x,y,0.))
   if len(cand)>len(best):best=cand
 return np.r_[p,best]

def run():
 summary={};out=[]
 for L,ks,name in [(5.99,[5,6,7,8],'toy'),(13.99,[14,15,16],'real')]:
  res=[]
  for K,j0,j1,a,y in itertools.product(ks,range(3),range(3),[math.atan2(5,12),math.atan2(3,4)],[1.45,2.52,3.54,4.52] if name=='real' else [1.01,1.48,2.03]):
   z=test(L,K,j0,j1,y,a,True,False)
   if z is None:continue
   b,p=z;w,_=test(L,K,j0,j1,y,a,True,True);s,P=test(L,K,j0,j1,y,a,False,False);t,T=test(L,K,j0,j1,y,a,False,True);res.append([K,j0,j1,y,a,b,w,s,t]);
  summary[name]=res
  viable=[r for r in res if r[5] is not None and r[7] is not None];print(name,'tested',len(res),'viable',len(viable),'caps',sorted(set(int(L)**2+r[0]-r[5] for r in viable)),flush=True)
  if not viable:continue
  # Max hit-sparing budget, different caps; as a diagnostic prefer genuine single-link effect in toy.
  rank=sorted(viable,key=lambda r:((r[7]-r[8]) if name=='toy' else (r[0]-r[5]),r[1]!=r[2],r[0]-r[7]),reverse=True);sel=[(name,rank[0])]
  if name=='real':sel.append(('cost',max(viable,key=lambda r:(r[5]-r[6],r[7]-r[8],r[0]-r[7]))))
  for label,r in sel:
   K,j0,j1,y,a=r[:5]
   for br in [False,True]:
    _,P=test(L,K,j0,j1,y,a,False,br);q=fill(P,L);q[:,:2]*=1+2e-8;F=f'{label}_{int(br)}.csv';np.savetxt(F,q,fmt='%.17g',header='x,y,angle',delimiter=',',comments='');out.append([F,r,len(q)])
 Path('raw.json').write_text(json.dumps({'rows':summary,'witnesses':out},indent=1,default=int)+'\n')
if __name__=='__main__':run()
