"""Conservative integer-grid stabbing capacities for arbitrary axis-aligned exterior placements."""
from weave import *
from decimal import Decimal as D
from functools import lru_cache
S=10**6;Z=9999000;H=int(os.environ.get("REACH_CELL","40000"));R=H//2; lo=500000
W=(Z-S+H-1)//H; N=W*W; full=(1<<N)-1
axis=lo+R+np.arange(W)*H
X,Y=np.meshgrid(axis,axis); xx=X.ravel();yy=Y.ravel()
def bits(v):return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def key(q):return tuple(format(v,'.16g') for v in q)
@lru_cache(maxsize=None)
def exc(a):
 x,y,t=map(D,a); bx=int((x*S).to_integral_value());by=int((y*S).to_integral_value())
 angs=[(math.pi/4,1,1),(-math.pi/4,1,-1),(math.atan(.5),2,1),(-math.atan(.5),2,-1)]
 tang,A,B=min(angs,key=lambda s:abs(float(t)-s[0]))
 assert abs(float(t)-tang)<1e-14 and abs(x)<15 and abs(y)<15
 D0=A*A+B*B;norm=abs(A)+abs(B);cut=math.isqrt(499998**2*D0) # inner square defined by |n.d|,|perp.d|<=cut integer microunits.
 dx=xx-bx;dy=yy-by
 # The max of each SAT projection for any center in this cell (including cell boundaries).
 h=(S//2)*D0+cut*norm
 g=((abs(dx)+R)*D0<h)&((abs(dy)+R)*D0<h);ii=np.flatnonzero(g)
 da=dx[ii];db=dy[ii];h2=cut+(S//2)*norm
 g[ii]=(abs(A*da+B*db)+R*norm<h2)&(abs(-B*da+A*db)+R*norm<h2)
 return bits(g)
mesh_int=np.arange(1,10,dtype=np.int64)*(Z//10)
site_mask=[bits((abs(xx-a)<=S//2+R)&(abs(yy-b)<=S//2+R)) for a,b in itertools.product(mesh_int,repeat=2)]
def bound(p):
 free=full
 for q in p:free&=~exc(key(q))
 avail=[i for i,m in enumerate(site_mask) if m&free];return len(p)+len(avail),len(avail),free.bit_count()
def main():
 opts,n=profile();hist=Counter();hh=Counter();best=None;named={};act=json.load(open('actual.json'));keys={tuple(z['key']) for z in act}
 for d,k,id,p,ss,rl in opts:
  a,r,c=bound(p);hist[a]+=1
  if d>=10:hh[a]+=1
  if best is None or a>best[0]:best=(a,id,k,r,c)
  if tuple(id) in keys:named[str(id)]=[a,k,r,c]
 d=dict(grains=n,cell_size=H/S,mesh_spacing=Z/10/S,cap_histogram=sorted(hist.items()),initial_pass_subset_histogram=sorted(hh.items()),max=best,selected=named,unique_fixed_poses=exc.cache_info().currsize,proof_scope='fixed serialized grains; arbitrary axis-aligned remaining centers')
 print(d,flush=True);pathlib.Path('reachable.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
