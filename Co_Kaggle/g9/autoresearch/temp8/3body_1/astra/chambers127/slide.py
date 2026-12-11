from work import *
lib2=ct.CDLL(str(Path('intervals.so').resolve()));F=lib2.slide;F.restype=I;F.argtypes=[A,I,A,I,D,D,D,ct.POINTER(D)]
memo={}
def ylim(p,H):
 k=id(p),H
 if k not in memo:
  hi,lo=shape(p);memo[k]=(-lo[1]+1e-8,H-hi[1]-1e-8)
 return memo[k]
def shift(p,q,W,H):
 lp,hp=ylim(p,H);lq,hq=ylim(q,H)
 if lp>hp+1e-12 or lq>hq+1e-12:return
 d=D();s=F(p,len(p),q,len(q),W,lq-hp,hq-lp,ct.byref(d))
 if not s:return
 d=d.value;vp=p.copy();vq=q.copy();dy=.5*(max(lp,lq-d)+min(hp,hq-d));vp[:,1]+=dy;vq[:,1]+=dy+d;vq[:,0]=W-vq[:,0];return vp,vq,d
