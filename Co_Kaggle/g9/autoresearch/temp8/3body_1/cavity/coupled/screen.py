from pathlib import Path
import numpy as np,csv,sys,json,math
from transfer import read,length
from choose import align
from cavity import half
from scipy.spatial import cKDTree
P=np.pi
def allsep(p,i,j):
 a=p[i,2];b=p[j,2];T=np.stack([a,a+P/2,b,b+P/2],axis=1);u=np.stack([np.cos(T),np.sin(T)],axis=2);dx=p[i,:2]-p[j,:2];dd=np.einsum('ic,ijc->ij',dx,u);u*=np.sign(dd)[:,:,None];gd=abs(dd)-half(a[:,None]-T)-half(b[:,None]-T);return u,gd
def calc(y,z,D,T,d):
 return D*np.cos(y)+T*np.sin(y)-.5-half(d+z-y)
def screen(p,n):
 i,j=cKDTree(p[:,:2]).query_pairs(1.43,output_type='ndarray').T;U,g=allsep(p,i,j);r=[];cc=0;ss=0
 for k in np.flatnonzero(abs(g.max(1))<.0004):
  idx=g[k].argmax();o,b=(int(i[k]),int(j[k])) if idx<2 else (int(j[k]),int(i[k]));v=U[k,idx]*(1 if idx<2 else -1);dx=p[o,:2]-p[b,:2];D=float(dx@v);T=float(dx@np.array([-v[1],v[0]]));ph=np.arctan2(v[1],v[0]);d=p[b,2]-ph
  # The nearest cusp distance for h(delta) is absolute folded angle.
  cusp=abs((d+P/4)%(P/2)-P/4)
  if cusp<.035:continue
  cc+=1;h0=float(half(d));hp=.5*(-np.sign(np.cos(d))*np.sin(d)+np.sign(np.sin(d))*np.cos(d))
  if abs(hp)<.035:continue
  rat=(T+hp)/hp
  if rat>=-.12 or rat< -7.5:continue
  curv=-D+h0*(rat-1)**2
  if curv<=.02:continue
  ss+=1;t=min(np.deg2rad(2.2)/max(1,abs(rat)),.43*cusp/abs(1-rat));res=[]
  for sign in (-1,1):
   a=sign*t;bta=rat*a;base=calc(0,0,D,T,d);c=calc(a,bta,D,T,d)-base;uni=calc(a,0,D,T,d)+calc(0,bta,D,T,d)-2*base;mx=c-uni
   if c<.00004 or mx<.00005:continue
   res.append([float(c),float(mx),sign,float(a),float(bta)])
  if not res:continue
  g0,mx,sign,a,bta=max(res);r.append(dict(ij=[o,b],rates=[1.,rat],steps=[a,bta],normal=v.tolist(),centroid=((p[o,:2]+p[b,:2])/2).tolist(),start_gap=float(g[k,idx]),first_derivative_sum=float(T+hp-hp*rat),curvature=curv,mixed_derivative=-h0,cusp_distance=cusp,exact_gain=g0,mixed_finite_gain=mx))
 return dict(n=n,active_mixed=int(cc),opposite_tangent_positive_curvature=ss,passes=len(r),pairs=r)
def main(src,gaps,out):
 gg={int(r['n']):float(r['reported_frontier_side']) for r in csv.DictReader(open(gaps))};N=[295,298,304,327,338,342,343,365,376,380,381,382,410,414,419,421,448,449,450,452,455,458,460,461,463,492,495,499,500,504,505,508];D=read(src,N);data=[]
 for n,p in D.items():
  g=length(p)-gg.get(n,length(p))
  if g<.0004:continue
  p=align(p);s=screen(p,n);pairs=s.pop('pairs');co=[]
  for i,a in enumerate(pairs):
   for j,b in enumerate(pairs[:i]):
    sep=np.linalg.norm(np.array(a['centroid'])-b['centroid'])
    if len(set(a['ij']+b['ij']))==4 and sep>3.5:co.append((min(a['exact_gain'],b['exact_gain']),sep,j,i))
  co.sort(reverse=True);s.update(width=length(p),scalar_gap=g,conditional_estimate=length(p)*g/n,separated_options=len(co),options=co[:5],pairs=pairs);data.append(s)
 (out/'inventory.json').write_text(json.dumps(data,indent=2));print(sorted([(max([x[0] for x in s['options']]+[0]),s['n'],s['scalar_gap'],s['passes']) for s in data],reverse=True))
if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
