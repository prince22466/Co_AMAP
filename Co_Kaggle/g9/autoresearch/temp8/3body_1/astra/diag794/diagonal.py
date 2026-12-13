"""Continuous diagonal singleton scheduling; raw S13 geometry only for the two lower donors."""
from fractions import Fraction as Q
import itertools,csv,io,math,sys,json,hashlib
from pathlib import Path
from transfer_patch import group,verify
F=Q;W=F(717,25);H=F(1,2);PI0=F('3.14159265358979323846264338327950288');PI1=PI0+F(1,10**35)
def down(x,k):return F(math.floor(x*k),k)
def up(x,k):return F(math.ceil(x*k),k)
def cosb(x):
 p=F(1);s=p
 for i in range(1,17):
  p*=(-x*x)/((2*i)*(2*i-1));s+=p
 return s+p*(-x*x)/(33*34),s
def sinb(x):
 p=x;s=p
 for i in range(1,17):
  p*=(-x*x)/((2*i)*(2*i+1));s+=p
 return s+p*(-x*x)/(34*35),s
def angles(a):
 k=round(float(2*a/PI0));l,r=sorted((a-k*PI0/2,a-k*PI1/2));assert max(abs(l),abs(r))<F(79,100)
 return [down(cosb(max(abs(l),abs(r)))[0],10**26),up(cosb(max(F(0),l,-r))[1],10**26),down(sinb(l)[0] if l>=0 else -sinb(-l)[1],10**26),up(sinb(r)[1] if r>=0 else -sinb(-r)[0],10**26)]
def source(src,n):
 b=group(src,n);rr=csv.DictReader(io.StringIO(b.decode()));out=[]
 for r in rr:
  c,C,s,S=angles(F(r['angle']));lo=max(0,s,-S);hi=max(abs(s),abs(S));out.append((F(r['x']),F(r['y']),c,C,s,S,(c+lo)/2,(C+hi)/2))
 return b,out
def mount(z,p,q,sw):
 t=[]
 for x,y,c,C,s,S,h,H0 in z:
  x*=p;y*=q
  if p*q==-1:s,S=-S,-s
  if sw:x,y=y,x;s,S=-S,-s
  t.append([x,y,c,C,s,S,h,H0])
 ax=max(h-x for x,y,c,C,s,S,h,H0 in t),max(H0-x for x,y,c,C,s,S,h,H0 in t)
 ay=max(h-y for x,y,c,C,s,S,h,H0 in t),max(H0-y for x,y,c,C,s,S,h,H0 in t)
 aa=[];amb=[];eps=F(1,10**11)
 for i,(x,y,c,C,s,S,h,H0) in enumerate(t):
  # min corner coordinate difference y-x is (y-x)-max(|cos|,|sin|).
  ablo=max(0,s,-S);abhi=max(abs(s),abs(S));rlo=max(c,ablo);rhi=max(C,abhi)
  diff=y-x;lo=diff+ay[0]-ax[1]-rhi;hi=diff+ay[1]-ax[0]-rlo
  if hi<0:continue
  if lo<0:amb.append(i);continue
  X=x+sum(ax)/2;Y=y+sum(ay)/2;u=down((c+C)/2,10**11);v=down((s+S)/2,10**11);assert max(abs(c-u),abs(C-u),abs(s-v),abs(S-v))<2*eps and max(ax[1]-ax[0],ay[1]-ay[0])<eps
  aa.append((X,Y,u,v,i))
 # Any source square retained and its mirror both fit if unit donor extent lies in box.
 span=[max(ti[j]+aa0+ti[7]for ti in t) for j,aa0 in enumerate([ax[1],ay[1]])];assert max(span)<W
 return aa,amb,span
G=10**13;A0=F(math.isqrt(G*G//2),G);A1=A0+1/F(G);assert A0*A0<H<A1*A1
def intervals(row,t,upper):
 eps=F(1,10**8);half=H-eps if upper else H+eps
 r=A0 if upper else A1
 ans=[]
 for x,y,u,v,i in row:
  # If collision is impossible by elementary circumballs for all line centers, skip.
  if abs(y-x)>F(21,10):continue
  lo=None;hi=None
  for a,b in [(u,v),(-v,u)]+([(1,0),(0,1)]if not t else [(1,1),(-1,1)]):
   a,b=F(a),F(b);rad=half*(abs(a*u+b*v)+abs(-a*v+b*u))+(H*(abs(a)+abs(b)) if not t else r*max(abs(a),abs(b)))
   d=a+b;center=a*x+b*y
   if d==0:
    if abs(center)>=rad:lo=F(1);hi=F(0);break
   else:
    aa,bb=sorted(((center-rad)/d,(center+rad)/d));lo=aa if lo is None else max(lo,aa);hi=bb if hi is None else min(hi,bb)
  if lo is not None and hi is not None and lo<hi:ans.append((lo,hi,i))
 merged=[]
 for a,b,i in sorted(ans):
  if merged and a<merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
  else:merged.append([a,b])
 return merged
def schedule(rect,types,upper):
 r=A0 if upper else A1;obs=[intervals(rect,t,upper)for t in types];h=[(r if t else H) for t in types];w=[r if t else F(1)for t in types]
 def earliest(k,x):
  for l,u in obs[k]:
   if l<x<u:x=u
  return x
 state=[(earliest(k,h[k]),[]) for k in range(len(h))];best=[];last=0
 while any(x<=W-h[k] for k,(x,seq) in enumerate(state)):
  k=next(i for i,(x,s) in enumerate(state) if x<=W-h[i]);best=state[k][1]+[(types[k],str(state[k][0]))];last+=1
  nv=[]
  for k in range(len(h)):
   tprev=min(range(len(h)),key=lambda i:state[i][0]+w[i]/2)
   x,seq=state[tprev]
   nv.append((earliest(k,x+(w[k]+w[tprev])/2),seq+[(types[tprev],str(x))]))
  state=nv
 assert last==len(best)
 return dict(count=last,singleton_parameter_witness=best if not upper else None)
def main(src):
 out=[];refs={}
 for n in [792,793]:
  b,z=source(src,n);refs[n]=dict(sha=hashlib.sha256(b).hexdigest(),v20=verify(b,n))
  for p,q,sw in itertools.product((1,-1),(1,-1),(0,1)):
   aa,amb,ss=mount(z,p,q,sw);r=dict(n=n,mount=[p,q,sw],retained=len(aa),rounding_ambiguous=amb,mirror_only=2*len(aa),span_upper=[str(i) for i in ss])
   for name,types in [('upright',[0]),('mixed',[0,1])]:
    a=schedule(aa,types,False);u=schedule(aa,types,True)
    r[name]=dict(witness=2*len(aa)+a['count'],upper=2*(len(aa)+len(amb))+u['count'],singles_lower=a['count'],singles_upper=u['count'],selected=a['singleton_parameter_witness'])
   out.append(r);print(n,p,q,sw,r['retained'],len(amb),r['upright']['witness'],r['mixed']['witness'],r['mixed']['upper'],flush=True)
 best=max(v['mixed']['witness']for v in out);cap=max(v['mixed']['upper'] for v in out)
 return dict(width=str(W),sources=refs,cases=out,achieved_material=best,scoped_upper=cap,deficit=794-cap,complete_target_assembled=False)
if __name__=='__main__':
 j=main(Path(sys.argv[1]));print('SCOPE',j['achieved_material'],j['scoped_upper'])
 if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(j,indent=2))

