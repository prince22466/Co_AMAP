from fractions import Fraction as F
import sys,json,collections,itertools,time
from pathlib import Path
L=F(337,50);D=F(37,50);half=F(1,2);f=[2,2,2,4,4,4];remove={14,15,20,21}
U=[(F(2*i+1,2)+D*(i>=f[j]),F(2*j+1,2)+D*(j>=f[i]))for i,j in itertools.product(range(6),repeat=2)if 6*i+j not in remove];O=U+[(F(q)+D/2,F(q)+D/2) for q in (2,4)];S=[(L/2+d,L/2-d)for d in (-F(11,25),0,F(11,25))];rad=F(7071,10000)
def row(b,numeric):
 cv=float if numeric else (lambda x:x);X,xx,Y,yy,A,aa=map(cv,b);x=(X+xx)/2;y=(Y+yy)/2;t=(A+aa)/2;hx=(xx-X)/2;hy=(yy-Y)/2
 c=(1-t*t)/(1+t*t);s=2*t/(1+t*t);bs=(cv(half)-hx-hy)/(1+aa-A)
 return x,y,hx,hy,c,s,bs
def witness(p,op,ix,numeric):
 cv=float if numeric else (lambda x:x);x,y,hx,hy,c,s,bs=p;H=cv(half);guards=1e-10 if numeric else 0
 if op=='P':
  if bs<=0:return False
  u,v=map(cv,S[ix]);dx=x-u;dy=y-v;return max(abs(c*dx+s*dy),abs(-s*dx+c*dy))<bs-guards
 u,v=map(cv,O[ix]);dx=x-u;dy=y-v
 if op=='D':
  rx=abs(dx)+hx;ry=abs(dy)+hy
  if ix<32:return max(0,rx-H)**2+max(0,ry-H)**2<H*H-guards
  return rx*rx+ry*ry<1-guards
 if bs<=0:return False
 # Strict overlap with fixed square or a strictly inscribed rational diamond.
 r=abs(c)+abs(s);m=max(abs(c),abs(s));rho=cv(rad)
 e=max(abs(c*dx+s*dy),abs(-s*dx+c*dy));eps=guards
 if ix<32:return max(abs(dx),abs(dy))<H+bs*r-eps and e<bs+H*r-eps
 return max(abs(dx+dy),abs(dx-dy))<rho+2*bs*m-eps and e<bs+rho*m-eps
def split(b,i):
 u=list(b);v=list(b);k=2*i;u[k+1]=v[k]=(b[k]+b[k+1])/2;return tuple(u),tuple(v)
def build(b,depth,hist):
 p=row(b,True);x,y,hx,hy,c,s,r=p
 # Try closer fixed obstacles only (proof reader does not rely on this ordering).
 order=sorted(range(len(O)),key=lambda i:(x-float(O[i][0]))**2+(y-float(O[i][1]))**2)[:7]
 for op,inds in [('D',order),('P',range(3)),('C',order)]:
  for i in inds:
   if witness(p,op,i,True):hist[op]+=1;return f'{op}{i}'
 if depth>=33:hist['unresolved']+=1;return 'U'
 w=[float(b[1]-b[0]),float(b[3]-b[2]),.64*float(b[5]-b[4])];k=w.index(max(w));left,right=split(b,k);return [k,build(left,depth+1,hist),build(right,depth+1,hist)]
def verify(b,t,hs,dep=0):
 if isinstance(t,str):
  hs['maxdepth']=max(hs['maxdepth'],dep)
  if t=='U':hs['unresolved']+=1;return
  op=t[0];i=int(t[1:]);assert witness(row(b,False),op,i,False);hs[op]+=1;return
 k,A,B=t;l,r=split(b,k);verify(l,A,hs,dep+1);verify(r,B,hs,dep+1)
def main(o):
 b=(half,L-half,half,L-half,-F(5,12),F(5,12));hist=collections.Counter();tree=build(b,0,hist);print('built',dict(hist),flush=True);hs=collections.Counter();verify(b,tree,hs)
 assert rad**2<F(1,2) and (1+F(5,12))**2>2 # covers tan(pi/8)=sqrt(2)-1 incl endpoints.
 j=dict(marker_positions=[[str(u),str(v)]for u,v in S],fixed_uprights=len(U),fixed_diamonds=2,remaining_center_search_region=list(map(str,b)),leaf_proof=dict(hs),fixed_exterior_upper_total=(37 if not hs['unresolved'] else None),conditional_true_more_than_3_forbidden=not bool(hs['unresolved']))
 (o/'tree.json').write_text(json.dumps(tree,separators=(',',':')));(o/'proof.json').write_text(json.dumps(j,indent=2));print(j,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
