import os,sys,math,csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,vstack
from scipy.spatial import cKDTree
L=9.733;SCALE=.70712
def read(path):
 w=[]
 for r in csv.DictReader(open(path)):
  n=int(r['n'])
  if n==175:w.append(list(map(float,[r['x'],r['y'],r['angle']])))
  if n>175:break
 return np.array(w)
def generate(w,L,wh=None,margin=3e-7):
 h=.5*(abs(np.cos(w[:,2]))+abs(np.sin(w[:,2])));wh=np.array(wh or (L,L));w=w.copy();w[:,:2]-=.5*((w[:,:2]+h[:,None]).max(0)+(w[:,:2]-h[:,None]).min(0));w[:,:2]=w[:,:2]*SCALE+wh/2
 ds=[];nom=[]
 for j,(x,y,a) in enumerate(w):
  c,s=np.cos(a),np.sin(a);b=a+np.pi/4;b=(b+np.pi/4)%(.5*np.pi)-np.pi/4
  for k,(i0,i1) in enumerate([(0,0),(-1,-1),(-1,1),(1,-1),(1,1)]):
   q=np.array([x+.5*SCALE*(i0*c-i1*s),y+.5*SCALE*(i0*s+i1*c),b]);hh=.5*(abs(np.cos(b))+abs(np.sin(b)));p=q[:2]
   if np.min(np.r_[p-hh,wh-p-hh])>=margin:ds.append([*q,j,k])
 return np.array(ds)
def graph(q,pad):
 xy=q[:,:2];a=q[:,2];c=np.cos(a);s=np.sin(a);I,J=cKDTree(xy).query_pairs(1.415+2*pad,output_type='ndarray').T;dx,dy=(xy[I]-xy[J]).T;d=.5*(1+abs(c[I]*c[J]+s[I]*s[J])+abs(c[I]*s[J]-s[I]*c[J]))+pad
 bad=np.maximum.reduce([abs(dx*c[I]+dy*s[I]),abs(dy*c[I]-dx*s[I]),abs(dx*c[J]+dy*s[J]),abs(dy*c[J]-dx*s[J])])<d
 return I[bad],J[bad]
def markers(q,L,half=.5):
 # integer decimal marker set over all centers: use grid .125 + input centers, corners and
 # both sides of each apparent boundary. Each selected marker is an actual point in all its columns.
 pts=np.array([(i/8,j/8)for i in range(math.ceil(8*L)+1)for j in range(math.ceil(8*L)+1)]+[(r[0],r[1]) for r in q]);pts=np.unique(np.rint(pts*10**6).astype(int),axis=0);x,y,a=q[:,:3].T;c=np.cos(a);s=np.sin(a);I=[];J=[]
 for u in range(0,len(pts),120):
  xx,yy=pts[u:u+120].T*1e-6;dx=xx[:,None]-x;dy=yy[:,None]-y;m=np.maximum(abs(dx*c+dy*s),abs(dy*c-dx*s))<half-30e-6;r,j=np.where(m);I.extend(r+u);J.extend(j)
 A=csr_matrix((np.ones(len(I)),(I,J)),shape=(len(pts),len(q)));o=linprog(-np.ones(len(q)),A_ub=A,b_ub=np.ones(len(pts)),bounds=(0,None),method='highs');assert o.success
 D=1000000;w=np.ceil(np.maximum(0,-o.ineqlin.marginals)*D).astype('int64');p=w>0;return pts[p],w[p],int(np.min(A.T@w)),float(-o.fun),A
def search(q,L,budget):
 pp,v,m,ub,A=markers(q,L);print('fractional',len(q),ub,v.sum()//m,flush=True);I,J=graph(q,2e-7);N=len(I);B=csr_matrix((np.ones(2*N),(np.r_[np.arange(N),np.arange(N)],np.r_[I,J])),shape=(N,len(q)));C=vstack((A,B));z=milp(-np.ones(len(q)),constraints=LinearConstraint(C,-np.inf,1),integrality=np.ones(len(q)),bounds=Bounds(0,1),options={'time_limit':budget,'mip_rel_gap':0.0001,'threads':1});sel=np.nonzero(z.x>.5)[0] if z.x is not None else []
 if not len(sel):
  used=np.zeros(len(q),bool);ids=[]
  for i0 in np.argsort(np.bincount(np.r_[I,J],minlength=len(q))):
   if used[i0]:continue
   ids.append(i0);used[J[I==i0]]=True;used[I[J==i0]]=True
  sel=np.array(ids)
 print('selected',len(sel),z.message,flush=True);return np.c_[pp,v].tolist(),q[sel],ub
if __name__=='__main__':
 w=read(sys.argv[1]);q=generate(w,L);np.savetxt('all.csv',q,delimiter=',',header='x,y,angle,microtile,kind',comments='',fmt=['%.17g']*3+['%d']*2)
 for tag,vv in [('center',q[q[:,4]==0]),('joint',q)]:
  cert,sol,ub=search(vv,L,5.);Path(tag+'_dual.json').write_text(json.dumps(cert));np.savetxt(tag+'.csv',sol,delimiter=',',header='x,y,angle,microtile,kind',comments='',fmt=['%.17g']*3+['%d']*2)
