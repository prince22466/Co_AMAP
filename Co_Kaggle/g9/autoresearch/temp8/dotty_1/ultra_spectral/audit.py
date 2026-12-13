"""Independent three-parser and spectral-gradient checks; summarize strict own-count failures."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from ..ultra_transfer.n74.audit import check
from .fourier import Reflect,PIN
from .voids import desc
def read(z,path=''):
 if isinstance(z,dict):
  if z.get('witness'):
   yield path,z;return
  for k,v in z.items():yield from read(v,path+'/'+str(k))
 if isinstance(z,list):
  for i,s in enumerate(z):yield from read(s,path+'/'+str(i))
def row(v,ref,L):
 s=[q['side'] for q in v if q.get('side') is not None]
 return dict(trials=len(v),verified=len(s),min_side=min(s),median_side=float(np.median(s)),beats_S13=sum(x<ref for x in s),passes_strict_box=sum(x<L for x in s),
   near_incumbent_2e6=sum(abs(ref-x)<2e-6 for x in s))
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args();d=z.dir
 data={k:(d/(k+'.json')).read_bytes() for k in ('receipt','voids','lock')}
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN;D={k:json.loads(v) for k,v in data.items()};V={}
 for k,t in D.items():
  values=[]
  for p0,s in read(t):
   r=check(s['witness']);assert s['side']==max(r['sides'])
   assert list(map(float,s['routes']))==r['sides']
   values.append(dict(path=p0,**r))
  V[k]=dict(hash=hashlib.sha256(data[k]).hexdigest(),legal_witnesses=len(values),verified=values)
 controls=D['receipt']['control'];V['analytical_n5']=check(controls['analytic_n5'])
 for j in D['lock']['records']:
  for arm in ('locked_spectral','locked_direct'):
   p=np.asarray(j[arm]['locked']['witness'],float)
   theta=np.abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)[j['labels']]
   assert min(theta)>np.deg2rad(12)-1e-10
 R={}
 for n in (5,10,20):
  x=[a for a in D['receipt']['records']if a['n']==n];r=D['receipt']['references'][str(n)]
  R[str(n)]={k:row([a[k]for a in x],r,x[0]['L']) for k in ('spectral','direct')}
  R[str(n)]['paired_spectral_wins_gt1e6']=sum(a['spectral']['side']<a['direct']['side']-1e-6 for a in x)
 tv=D['voids']['records'];V['void_table']={str(n):row([a for a in tv if a['n']==n],D['voids']['targets'][str(n)],next(a['L']for a in tv if a['n']==n))for n in (17,20)}
 spin={}
 for n in (12,20):
  q=[x for x in D['lock']['records'] if x['n']==n];ref=D['lock']['references'][str(n)];L=q[0]['L']
  spin[str(n)]={arm:{state:row([x[arm][state]for x in q],ref,L)for state in ('locked','unlocked')}for arm in ('locked_spectral','locked_direct')}
 V['table']=R;V['rotation_lock_table']=spin
 f=Reflect(2,4,96);P=np.array([[.75,.90,0.],[2.65,2.4,0.]])
 e=f.raw(np.array([P[0],P[0]]))[0]-f.raw(P)[0];assert 7<e<8.5,e
 rng=np.random.default_rng(815);P=rng.uniform(-.1,3.8,(8,3));f=desc(P,8,3.8,7,.5,.75);q=P.ravel()
 e0,j=f(q);dx=np.eye(len(q))*1e-6
 f1=np.array([(f(q+t)[0]-f(q-t)[0])/2e-6 for t in dx]);err=float(max(abs(j-f1)));assert err<4e-6,err
 V['math_conformance']=dict(truncated_double_coverage_difference=e,exact_infinite_difference=8,void_gradient_err=err)
 print(json.dumps(V,indent=2))
if __name__=='__main__':main()
