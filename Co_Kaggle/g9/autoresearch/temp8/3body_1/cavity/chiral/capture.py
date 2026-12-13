"""One-way symbolic encoder; physically measured SAT gaps and coordinates never leave this module."""
from pathlib import Path
import numpy as np,json,sys
from scipy.spatial import cKDTree
from transfer import read,length
from choose import align
from cavity import half
P=np.pi
def binang(a):return np.rint(((a+P/4)%(P/2)-P/4)*48/P).astype(int)%24
def fold(b):return (b+12)%24-12
def code32(d):return int(np.rint(np.arctan2(d[1],d[0])*16/P))%32
def ob(b):return 2<=abs(fold(b))<=11
def canon(a,b,c):
 """Under any D4 action, signed oblique owner material face angular class and its reflected partner coincide."""
 A=fold(int(a));B=fold(int(b));c=int(c)
 if not ob(a):return None
 sig=1 if A>0 else -1;rel=fold(sig*(B-A));level=0 if abs(A)<=4 else (1 if abs(A)<=8 else 2)
 other='co' if abs(rel)<=1 else ('axis' if abs(B)<=1 else ('diag' if abs(B)==12 else ('plus' if rel>0 else 'minus')))
 # 32 directions per turn. 1 material-angle bin is 3.75° = 1/3 compass bin.
 # Use integer balanced rounding; ties are impossible for denominator three.
 local=((sig*c*3-abs(A)+1)//3)%8
 return f'{level}/{other}/{local}'
def axial(a,b,c):
 if abs(fold(int(a)))<=1 and abs(fold(int(b)))<=1:return 'a/'+str(int(np.rint(c/4))%8)
 return None
def desc(p):
 p=align(p);L=length(p);a=p[:,2];n=len(p);B=binang(a);h=half(a);walls=[]
 for k in range(4):
  ax=k%2;g=p[:,ax]-h if k<2 else L-p[:,ax]-h;f=np.flatnonzero(g<.07);walls.append(f[np.argsort(p[f,1-ax])].tolist())
 ij=np.sort(cKDTree(p[:,:2]).query_pairs(1.70,output_type='ndarray'),axis=1);ij=ij[np.lexsort(ij[:,::-1].T)];i,j=ij.T;T=np.stack([a[i],a[i]+P/2,a[j],a[j]+P/2],axis=1);d=p[j,:2]-p[i,:2];h0=half(a[i,None]-T)+half(a[j,None]-T);gp=abs(np.einsum('ic,ikc->ik',d,np.stack([np.cos(T),np.sin(T)],axis=2)))-h0;contact=gp.max(1)<.012;C=np.rint(np.arctan2(d[:,1],d[:,0])*16/P).astype(int)%32
 hist={};eh={};raw={};cnt=np.bincount(B,minlength=24).tolist()
 for I,J,c,t in zip(i,j,C,contact):
  for A,B2,di in [(B[I],B[J],c),(B[J],B[I],(c+16)%32)]:
   for ds,k in [(hist,canon(A,B2,di)),(eh,axial(A,B2,di))]:
    if k is None:continue
    v=ds.setdefault(k,[0,0]);v[0]+=1;v[1]+=int(t)
   k=canon(A,B2,di)
   if k is not None:
    kk=k+('/R' if fold(int(A))>0 else '/L');v=raw.setdefault(kk,[0,0]);v[0]+=1;v[1]+=int(t)
 return dict(n=n,bearings=binang(a).tolist(),bearing_hist=cnt,wall_order=walls,edges=np.c_[i,j,C,contact.astype(int)].tolist(),ob_hist=hist,ax_hist=eh,hand_hist=raw)
def transfer(z1,z2,name):
 A=z1[name];B=z2[name]
 def conf(v):return (v[1]+1)/(v[0]+2)
 def report(a,b):
  accepted=[k for k in a if a[k][0]>=8 and conf(a[k])>=.77];selected=[sum(b.get(k,[0,0])[i] for k in accepted) for i in [0,1]];base=[sum(x[i] for x in b.values()) for i in [0,1]]
  return dict(learned_bins=len(accepted),tested_edges=selected[0],precision=selected[1]/max(1,selected[0]),background=base[1]/base[0],enrichment=selected[1]/max(1,selected[0])-base[1]/base[0])
 weights={k:min(conf(v),conf(B[k])) for k,v in A.items() if k in B and min(v[0],B[k][0])>=8 and min(conf(v),conf(B[k]))>=.77}
 return dict(roles=weights,trainA_testB=report(A,B),trainB_testA=report(B,A))
if __name__=='__main__':
 src,o=map(Path,sys.argv[1:]);o.mkdir(parents=True,exist_ok=True)
 cases=[(638,542,589,25.7582),(540,452,495,23.74985),(506,422,463,22.94797),(582,490,535,24.6288),(500,416,457,22.84292)]
 D=read(src,{k for n,a,b,H in cases for k in (a,b)});pending=[];best=None
 for n,a,b,H in cases:
  Z={str(k):desc(D[k]) for k in (a,b)};K={name:transfer(Z[str(a)],Z[str(b)],name) for name in ['ax_hist','ob_hist']};rr=K['ob_hist'];gate=len(rr['roles'])>=4 and all(rr[k]['tested_edges']>=200 and rr[k]['enrichment']>.04 for k in ['trainA_testB','trainB_testA']);K.update(n=n,source=[a,b],pass_gate=gate,target=H);pending.append(K);print(n,len(rr['roles']),rr['trainA_testB'],rr['trainB_testA'],gate,flush=True)
  if gate:best=(Z,K);break
 (o/'screen.json').write_text(json.dumps(pending,indent=2))
 if best is not None:
  Z,K=best;(o/'symbolic.json').write_text(json.dumps(Z,separators=(',',':')));(o/'preflight.json').write_text(json.dumps(K,indent=2))
 else:raise SystemExit('no admissible source pair; stop')
