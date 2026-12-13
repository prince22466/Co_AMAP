"""Equal budgets: direct square environments vs free-aspect seam excursions."""
import argparse, itertools as it,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from ..vacancy_relax import residual,repair_uniform,repair_fixed_axis,MARGIN
from ..insert_configuration import fixed_vertices
from .ladders import cert
def rectangular(p,W,H,T):
 h=np.array([W,H]);big=max(h);n=len(p)
 def wall(q,L):
  a=q[:,2];c,s=np.cos(a),np.sin(a);w=(abs(c)+abs(s))*.5
  g=.5*(-s*np.sign(c)+c*np.sign(s))
  r=np.maximum(0,q[:,:2]+w[:,None]+MARGIN-L)
  return float(np.sum(r*r)),np.column_stack((2*r,2*r.sum(axis=1)*g)).ravel()
 def fun(q):
  e,g,_=residual(q,big);x=q.reshape(n,3)
  a,b=wall(x,big);c,d=wall(x,h)
  return e+c-a,g+d-b
 res=minimize(fun,np.asarray(p).ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=T,ftol=1e-18,gtol=1e-10,maxls=40))
 return res.x.reshape(n,3),float(res.fun),int(res.nfev)
def center(p,W,H):
 v=fixed_vertices(p);q=p.copy();q[:,:2]+=(np.array([W,H])-v.min((0,1))-v.max((0,1)))/2
 return q
def release(c,n,target,mode):
 p=np.asarray(c['polished_witness'],float);v=fixed_vertices(p);W=max(v.max((0,1))-v.min((0,1)))
 q=center(p,W,W);steps=[]
 # Same area at each gross scale and identical max steps; aspect is an intentional
 # transient width/height exchange giving banks room to pass, not an easier final box.
 for L in np.linspace(W,max(target-.000001,1.),6)[1:]:
  trial=[0.0,0.] if mode=='square' else [mode*.021,0.]
  for s in trial:
   H,W0=float(L*math.exp(-s)),float(L*math.exp(s))
   q,e,r=rectangular(q,W0,H,215)
   steps.append([W0,H,e,r])
 best=None;raw=[]
 for label,w in [('fixed_axis',repair_fixed_axis(q)),('uniform',repair_uniform(q))]:
  p,z=w
  if z is None:continue
  C=cert(p,target)
  if C.get('polished_routes'):
   val=max(map(float,C['polished_routes']))
   raw.append(dict(method=label,side=val))
   if best is None or val<best[0]:best=(val,C)
 return dict(n=n,aspect=mode,steps=steps,valid_repair_sides=raw,witness=best[1] if best else None)
def main():
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('out',type=Path);z=a.parse_args();d=json.loads(z.input.read_text())
 # Positive non-square control: two loose trios must fill a 3×2 rectangle.
 Q=np.array([(.5+i*(1+4e-7)+2e-7,.5+j*(1+4e-7)+2e-7,0.)for i,j in it.product(range(3),range(2))])
 rng=np.random.default_rng(16);q,e,r=rectangular(Q+rng.normal(0,.001,Q.shape),3.00001,2.00001,300)
 C=cert(q,3.00001);assert e<1e-13 and all(C['raw']),(e,C)
 out=dict(control=C,records=[])
 for n in (17,18):
   S=[x for x in d[f'minimum{n}'] if x.get('witness',{}).get('polished_routes')]
   S.sort(key=lambda t:t['witness']['polished']);used=set()
   picks=[]
   for ix in S:
    j=ix.get('index',ix.get('source'))
    if j in used:continue
    used.add(j);picks.append(ix)
    if len(picks)>=4:break
   for ix,mode in it.product(picks,['square',1,-1]):
    g=release(ix['witness'],n,d['references'][str(n)],mode)
    out['records'].append(dict(source=ix.get('index',ix.get('source')),**g))
    z.out.write_text(json.dumps(out,indent=2))
    print(n,ix.get('index',ix.get('source')),mode,g.get('witness',{}).get('polished') if g.get('witness') else None,flush=True)
if __name__=='__main__':main()
