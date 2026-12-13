"""Loose asymmetric ladder-width minimization and chosen single-door deletion benchmark."""
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_array
from .ladders import Solver,module,opposite,cert,PIN,PAD
from ..insert_configuration import Overlay,fixed_vertices,center_insert
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
def envelope(ref,win,top,T,Lmin):
 m=Solver(ref,win,top);m.build()
 if m.bad:return None,dict(status='guarded_box_conflict')
 lid=m.var(Lmin,top,False)
 for i,a in enumerate(ref[:,2]):
  w=.5*(abs(math.cos(a))+abs(math.sin(a)))
  for j in (0,1):m.row({2*i+j:1,lid:-1},max_=-w-PAD)
 nn=len(m.b);rows=[];cols=[];val=[]
 for i,z in enumerate(m.rows):
  for j,e in z.items():
   if abs(e)>1e-14:rows.append(i);cols.append(j);val.append(e)
 A=coo_array((val,(np.asarray(rows,dtype=np.int32),np.asarray(cols,dtype=np.int32))),shape=(len(m.rows),nn)).tocsc()
 c=np.zeros(nn);c[lid]=1
 z=milp(c,integrality=m.ig,bounds=Bounds(*np.array(m.b).T),constraints=LinearConstraint(A,m.lower,m.upper),options={'time_limit':T,'mip_rel_gap':0})
 meta=dict(status=int(z.status),message=z.message,objective=float(z.fun) if z.fun is not None else None,dual=float(z.mip_dual_bound) if getattr(z,'mip_dual_bound',None) is not None else None,binaries=sum(m.ig))
 if z.x is None:return None,meta
 xy=z.x[:2*len(ref)].reshape(-1,2);p=np.column_stack((xy,ref[:,2]))
 return p,meta
def place(k,L=4.94):
 # Deliberately unequal sides, opposite bank origins and different central bearings.
 W,t,W2,t2,mode=k
 X=module(W,np.deg2rad(t),(0.,.1));Y=opposite(module(W2,np.deg2rad(t2),(.55,.35)),L)
 P=np.vstack((X,Y))
 if mode==1:
  w=P[[1,6,9,16],:2];w+=np.array([[.15,-.025],[-.12,.025],[-.13,.08],[.23,-.025]])
  P[[1,6,9,16],:2]=w;P[[1,6,9,16],2]=np.deg2rad([10,14,-11,-13])
 if mode==2:
  w=P[[2,5,12,16,17],:2];w+=np.array([[-.05,.12],[.15,-.06],[.20,-.08],[-.07,.15],[.06,-.2]])
  P[[2,5,12,16,17],:2]=w;P[[2,5,12,16,17],2]=np.deg2rad([12,-16,11,15,-18])
 if mode==3:
  w=P[[1,3,5,7,10,12,14,16],:2];w+=.10*np.array([[1,-1],[-1,1],[1,-1],[-1,1],[-1,1],[1,-1],[-1,1],[1,-1]])
  P[[1,3,5,7,10,12,14,16],:2]=w;P[[1,3,5,7,10,12,14,16],2]=np.deg2rad([12,-6,-10,14,-12,6,10,-14])
 return P
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));a.add_argument('--time',type=float,default=1.6);z=a.parse_args()
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN;D=dict(groups(z.baseline))
 references={n:float(verify((n,D[n]))[2]) for n in (17,18,19)}
 refshape=np.array([(.5+i*(1+4*PAD)+PAD,.5+j*(1+4*PAD)+PAD,0.) for i,j in it.product(range(3),range(2))])
 Q,control=envelope(refshape,.12,3.01,2.,2.8);assert Q is not None;C=cert(Q,3.01);assert 3<=max(map(float,C['raw']))<3.00001
 specs=[(2.61,45,2.77,45),(2.62,45,2.81,40),(2.73,42,2.68,44),
   (2.79,37,2.75,45),(2.66,43,2.89,37),(2.92,35,2.63,45),(2.81,40,2.74,35),(2.67,45,2.85,43)]
 out=dict(control=C,references=references,minimum18=[],minimum17=[],loose_growth=[])
 def save():z.out.write_text(json.dumps(out,indent=2))
 for j,k in enumerate(it.product(specs,(0,1,2,3))):
  spec=(*k[0],k[1]);P=place(spec);placement,q=envelope(P,.72,5.08,z.time,4.675)
  data=dict(spec=spec,solver=q,index=j)
  if placement is not None:data['witness']=cert(placement,5.08)
  out['minimum18'].append(data);save();print(18,j,q['status'],data.get('witness',{}).get('polished'),flush=True)
 options=[q for q in out['minimum18'] if q.get('witness',{}).get('polished_routes')]
 if not options:return
 opt=sorted(options,key=lambda p:max(map(float,p['witness']['polished_routes'])))
 # Each independent niche readback can attempt a true one-door replacement at n17.
 for k,o in enumerate(opt[:5]):
  parent=np.asarray(o['witness']['raw_witness'],float)
  for rem in [1,4,10,13,16]:
   P=np.delete(parent,rem,axis=0);p,q=envelope(P,.6,4.9,z.time,4.54)
   v=dict(source=o['index'],removal=rem,solver=q)
   if p is not None:v['witness']=cert(p,4.9)
   out['minimum17'].append(v);save()
 # If any exact 18-tile box fits below the n19 gate, test insertions without importing a 19th pose.
 ov=Overlay()
 try:
  for o in opt[:6]:
   P=np.asarray(o['witness']['polished_witness'],float)
   L=references[19]-1e-6
   if max(np.ptp(fixed_vertices(P),axis=(0,1)))>=L:continue
   for a in np.arange(24)*np.pi/48:
    pos=center_insert(ov,fixed_vertices(P),L,a)
    if pos is None:continue
    V=cert(np.vstack((P,pos)),L);out['loose_growth'].append(dict(source=o['index'],angle=float(a),**V));save()
 finally:ov.close()
if __name__=='__main__':main()
