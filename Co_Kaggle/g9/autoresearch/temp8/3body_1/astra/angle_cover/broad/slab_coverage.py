"""Generate/replay conservative analytic strip certificates over subintervals of tan(theta/2)."""
from fractions import Fraction as F
import math,sys,json
def bound(L,lo,hi,p):
    t=(lo+hi)/2;c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
    H=(L*(1+hi-lo)-c-s)/2; xmax=H*(c+s);xpeak=H*(c-s)
    def top(z):
        if not s:return H
        return min((H-c*z)/s,(H+s*z)/c)
    tot=0
    for j in range(math.floor(-xmax-p),math.floor(xmax-p)+1):
        a,b=max(-xmax,j+p),min(xmax,j+p+1)
        if a>b:continue
        # Both endpoints included to favor conservative overcount; original strips half-open side 1.
        length=top(max(a,min(b,xpeak)))+top(max(-b,min(-a,xpeak)))
        tot+=1+math.floor(length)
    return tot
def grids():return [F(0),F(1,2),F(1,4),F(3,4),F(1,8),F(3,8),F(5,8),F(7,8)]
def cover(L,n,qs=(16,64,256,1024,8192)):
 ans=[];open_=[(F(0),F(27,64))]
 for d in qs:
    unresolved=[]
    for a,b in open_:
        if d>1024 and a>=F(3,100):
            unresolved.append((a,b));continue
        nodes=[a]+[F(i,d) for i in range(math.floor(a*d)+1,math.ceil(b*d))]+[b]
        for x,y in zip(nodes,nodes[1:]):
            mid=(x+y)/2;c=(1-mid*mid)/(1+mid*mid);s=2*mid/(1+mid*mid)
            h=(L*(1+y-x)-c-s)/2
            # Include translations inferred from exact polygon vertices as well as a simple phase grid.
            candidates=[(v%1) for v in (h*(c+s),-h*(c+s),h*(c-s),-h*(c-s))]+grids()
            for p in candidates:
                k=bound(L,x,y,p)
                if k<n:
                    ans.append([str(L),str(x),str(y),str(p),k]);break
            else:unresolved.append((x,y))
    open_=unresolved
 return ans
def check(rows):
 for l,x,y,p,k in rows:
    l,x,y,p=map(F,(l,x,y,p))
    if not (l>0 and 0<=x<=y<=F(1,2) and 0<=p<1 and type(k) is int):raise ValueError('invalid strip row')
    if bound(l,x,y,p)!=k:raise ValueError('bad strip bound')
if __name__=='__main__':
    if len(sys.argv)>1:check(json.load(open(sys.argv[1])));print('all strip certificates pass')
    else:
        ans=[]
        for l,n in [('14.990',219),('13.992',190)]:
            v=cover(F(l),n);ans+=v;print(l,len(v),flush=True)
        check(ans);open('slab_coverage.json','w').write(json.dumps(ans,separators=(',',':'))+'\n')
