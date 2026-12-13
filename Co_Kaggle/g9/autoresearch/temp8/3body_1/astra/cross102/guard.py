from cross import *
from scipy.ndimage import label
S=10**6;Z=10605500;H=10000;R=7080
from decimal import Decimal as D
def outer(rows):
 a=np.arange((Z+H-1)//H)*H+H//2;u=a[(a+H//2>=S//2)&(a-H//2<=Z-S//2)];X,Y=np.meshgrid(u,u);x=X.ravel();y=Y.ravel()
 for r in rows:
  bx,by,t=map(D,r);dx=x-int((bx*S).to_integral_value());dy=y-int((by*S).to_integral_value());assert max(abs(bx),abs(by))<16
  if t==0:d=np.maximum(abs(dx)-499998,0)**2+np.maximum(abs(dy)-499998,0)**2;g=d>=(S//2-R)**2
  else:
   assert abs(t-D('.785398163397448'))<D('1e-14');d=np.maximum(abs(dx+dy)-707103,0)**2+np.maximum(abs(dx-dy)-707103,0)**2;g=d>=2*(S//2-R)**2
  x=x[g];y=y[g]
 m=np.zeros((1062,1062),bool);m[x//H,y//H]=True;l,n=label(m,structure=np.ones((3,3)));c=l[x//H,y//H];return [np.c_[x[c==i],y[c==i]] for i in range(1,n+1)]
def strips(p,dim):
 # One or more static brooms: greedy longest prefix in coordinate order whose bounding
 # rectangle has diameter <1. Full 0.01 cells, not just centers, enter each rectangle.
 axis=p[:,dim];order=np.argsort(axis);p=p[order];done=0;boxes=[]
 while done<len(p):
  def rect(k):
   z=p[done:k];l=z.min(0)-H//2;r=z.max(0)+H//2;return np.r_[l,r]
  low=done+1;hi=len(p)
  while low<hi:
   k=(low+hi+1)//2;b=rect(k);v=b[2:]-b[:2]
   if v@v<S*S:low=k
   else:hi=k-1
  boxes.append(rect(low).tolist());done=low
 return boxes
def cover(p,depth=1):
 zs=[strips(p,j) for j in (0,1)];best=min(zs,key=len)
 if len(best)>2 and depth>0:
  for dim in (0,1):
   ax=p[:,dim];marks=np.unique(np.quantile(ax,[.15,.25,.35,.5,.65,.75,.85]))
   for v in marks:
    a=ax<v
    if 0<a.sum()<len(p):
     q=cover(p[a],0)+cover(p[~a],0)
     if len(q)<len(best):best=q
 return best
def main():
 out=[]
 for f in sys.argv[1:]:
  rows=[[r[k] for k in ('x','y','angle')] for r in csv.DictReader(open(f))];parts=outer(rows[:82]);c=[cover(p) for p in parts];ub=82+sum(map(len,c));print(f,len(rows),ub,[len(x) for x in c],flush=True);out.append(dict(f=f,source=82,incumbent=len(rows),outer_samples=sum(map(len,parts)),cover=c,ub=ub))
 pathlib.Path('cover.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
