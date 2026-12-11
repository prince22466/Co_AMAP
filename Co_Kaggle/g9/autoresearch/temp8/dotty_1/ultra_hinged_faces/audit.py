"""Re-read all witnesses with three parser routes and independently check the straight-segment path guards."""
import argparse,hashlib,math,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..ultra_transfer.n74.audit import check
from .hardhinge import PIN,Model,normalize
def iterposes(x):
 if isinstance(x,dict):
  if x.get('rows'):
   yield x;return
  for y in x.values():yield from iterposes(y)
 if isinstance(x,list):
  for y in x:yield from iterposes(y)
def gap(p,i,j,U):
 u=np.column_stack((np.cos(p[:,2]),np.sin(p[:,2])));v=np.column_stack((-u[:,1],u[:,0]))
 proj=lambda z:np.einsum('nk,nk->n',U,z)
 d=proj(p[j,:2]-p[i,:2])
 return d-.5*(abs(proj(u[i]))+abs(proj(v[i]))+abs(proj(u[j]))+abs(proj(v[j])))
def arrays(x):return np.array(x['rows'],float)
def min_guard(P,i,j,N):
 x=float(min(np.min(gap(p,i,j,N)) for p in P))
 assert x>1e-8,x
 return x
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args();d=z.dir
 data={k:(d/(k+'.json')).read_bytes() for k in ['receipt','birth']}
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
 incumbent=dict(groups(z.baseline))
 R,X=map(json.loads,data.values());out={}
 for name,D in zip(data,(R,X)):
  w=[]
  for p in iterposes(D):
   if p['side'] is None:
    w.append(None);continue
   v=check(p['rows']);assert v['sides']==[float(t) for t in p['route_sides']]
   w.append(v)
  out[name]=dict(source_sha256=hashlib.sha256(data[name]).hexdigest(),checked_saved_legal_witnesses=sum(z is not None for z in w),uncertified_rows=w.count(None))
 results=[]
 for o,t in zip(R['tests'],X):
  n=o['n'];p=normalize(incumbent[n]);A=Model(p[:,2]);B=A.choices(p[:,:2]);N=A.uv[np.arange(A.P),B];i,j=A.i,A.j
  x=arrays(o['baseline_branch']);cats={}
  for tag in ('dual','matched'):
   fixed=[y for y in o['attempts'] if y['arm']==tag and y.get('gate')]
   born=[y for y in t['records'] if y['arm']==tag and y.get('physically_safe')]
   F=[];G=[];breaks=0;brk=0
   for y in fixed:
    e=y['e'];h=arrays(y['gate']);b=N.copy();b[e]=A.uv[e,y['s']]
    guards=[min_guard([x,h],i,j,N)]
    if y.get('face_fixed_endpoint'):
     p=arrays(y['face_fixed_endpoint'])
     guards.append(min_guard([h,p],i,j,b))
     if gap(p,i,j,N)[e]<-1e-6:brk+=1
    F.extend(guards)
   for y in born:
    p,q,h,z=map(lambda b:arrays(y[b]),['cushion','rotated','hinge','new_endpoint']);e=y['edge'];k=y['rotated_tile']
    assert np.array_equal(p[:,:2],q[:,:2])
    c=np.zeros(len(q));c[k]=math.sqrt(.5)*abs(y['delta'])
    clearance=gap(p,i,j,N)-c[i]-c[j]
    assert min(clearance)>1e-8,clearance.min()
    w=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
    assert np.all(p[k,:2]-w[k]-c[k]>-1e-8)
    assert np.all(p[k,:2]+w[k]+c[k]<=o['reference']+.085+1e-8)
    new=N.copy();U=np.column_stack((np.cos(q[k,2]+np.arange(4)*np.pi/2),np.sin(q[k,2]+np.arange(4)*np.pi/2)));new[e]=U[np.argmax(U@N[e])]
    G.extend([min_guard([x,p],i,j,N),float(min(clearance)),min_guard([q,h],i,j,N),min_guard([h,z],i,j,new)])
    if gap(z,i,j,N)[e]<-1e-6:breaks+=1
   cats[tag]=dict(fixed_hinges=len(fixed),worst_fixed_path_projection_guard=min(F)if F else None,fixed_old_face_broken=brk,
          birth_hinges=len(born),worst_born_path_projection_guard=min(G)if G else None,born_old_face_broken=breaks)
  results.append(dict(n=n,path_verification=cats))
 out['independent_path_checks']=results
 for name in ('angle_lp','nonlinear_repair','tighten'):
  f=d/(name+'.json')
  if not f.exists():continue
  blob=f.read_bytes();diagnostics=[]
  for r in json.loads(blob):
   u=r.get('witness')
   if not u or u.get('side') is None:continue
   v=check(u['rows']);assert v['sides']==[float(x) for x in u['route_sides']]
   n=r['n'];e=r['edge'];M=Model(np.array(incumbent[n],float)[:,2]);B=M.choices(normalize(incumbent[n])[:,:2]);N=M.uv[np.arange(M.P),B]
   old=float(gap(arrays(u),M.i,M.j,N)[e])
   if r.get('kept_break',r.get('enforced_face_change',False)):assert old<-9e-7,(name,old)
   diagnostics.append(dict(n=n,edge=e,arm=r['arm'],hold=r.get('kept_break',r.get('enforced_face_change')),side=max(v['sides']),old_face_gap=old))
  out[name]=dict(source_sha256=hashlib.sha256(blob).hexdigest(),diagnostics=diagnostics)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
