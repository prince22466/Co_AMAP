import os,sys,math,csv,json
from pathlib import Path
import numpy as np
from itertools import product
from scipy.optimize import linprog,linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
def save(f,w):np.savetxt(f,w,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
def rays(a):return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
def sep(a,b):return .5*(1+abs(np.cos(b-a))+abs(np.sin(b-a)))
def pitch(a,b,dy):
 ns=np.r_[rays(a),rays(b)];r=sep(a,b)+2e-7;lo,hi=-1e30,1e30
 for x,y in ns:
  if abs(x)<1e-12:
   if abs(y*dy)>=r:return -100.
  else:
   v=sorted([(-r-y*dy)/x,(r-y*dy)/x]);lo=max(lo,v[0]);hi=min(hi,v[1])
 return hi+2e-7 if lo<hi else -100.
def control(n=9):
 best={}
 for t0 in [17,21,24,27,30]:
  t=np.deg2rad(t0);middle=n//2;F=np.minimum(np.arange(n),np.arange(n)[::-1])*np.sin(t);sg=np.sign(middle-np.arange(n));sg[middle]=1
  for tag,aa in [('one',np.ones(n)*t),('turn',t*sg)]:
   hw=(abs(np.cos(aa))+abs(np.sin(aa)))/2;xx=[]
   for i in range(n):
    xx.append(max([hw[i]]+[xx[j]+pitch(aa[j],aa[i],F[i]-F[j])for j in range(i)]))
   W=max(xx+hw);p=np.c_[xx,F+hw.max(),aa];dy=0.
   # The two parallel rows may move together; choose the smallest vertical shift
   # placing the second on the positive separation branch for every cross-row pair.
   for x,y,a in p:
    for u,v,b in p:dy=max(dy,pitch(np.pi/2-a,np.pi/2-b,u-x)+y-v)
   z=p.copy();z[:,1]+=dy;w=np.vstack((p,z));best[t0,tag]=(W,dy,w)
 for tag in ['one','turn']:save('toy_'+tag+'.csv',best[24,tag][2])
 return {str(k):[v[0],v[1]]for k,v in best.items()}
def create(theta,k,reversed=True):
 m=13;c=np.array([4,8]);r=np.array([3,9]);I,J=np.meshgrid(np.arange(m),np.arange(m),indexing='ij');i,j=I.ravel(),J.ravel();t=np.deg2rad(theta);si=np.sin(t)
 # Independently pivot the two row and two column lean reversals; triangular profile stays bounded at walls.
 dx=np.zeros(len(i));dy=dx.copy();ax=dx.copy();ay=dx.copy();wx=dx.copy();wy=dx.copy()
 for idx,row in enumerate(r):
  apex=([5,7],[6,6],[4,8])[k%3][idx];v=np.minimum(i,apex*(12-i)/(12-apex));pol=[1,(-1 if k//3%2==0 else 1)][idx]
  g=np.exp(-((j-row)/1.60)**2);dy+=si*(v-np.max(v)/2)*pol*g;ax+=np.sign(apex-i+.001)*pol*t*g;wx+=g
 for idx,col in enumerate(c):
  apex=([7,5],[5,7],[6,6])[k%3][idx];v=np.minimum(j,apex*(12-j)/(12-apex));pol=([1,1],[-1,1],[1,-1])[k%3][idx]
  g=np.exp(-((i-col)/1.60)**2);dx-=si*(v-np.max(v)/2)*pol*g;ay+=np.sign(apex-j+.001)*pol*t*g;wy+=g
 rr=np.isin(j,r);cc=np.isin(i,c);ang=np.where(wx>=wy,ax,ay);ang[np.maximum(wx,wy)<.50]=0
 if k//3%2:ang[rr&cc]=(ax[rr&cc]+ay[rr&cc])/2
 if not reversed:ang=abs(ang)
 q=np.c_[i+.5+dx,j+.5+dy,ang];A=rarr(q);a,b=cKDTree(q[:,:2]).query_pairs(1.7,output_type='ndarray').T;ns=np.concatenate((A[a],A[b]),axis=1);delta=q[b,:2]-q[a,:2];dd=abs(np.einsum('ijk,ik->ij',ns,delta)).max(1);depth=np.maximum(0, .5*(1+abs(np.cos(ang[a]-ang[b]))+abs(np.sin(ang[a]-ang[b])))-dd);score=np.bincount(np.r_[a,b],np.tile(depth,2),minlength=169).reshape(m,m)
 ix=np.setdiff1d(np.arange(m),c);jx=np.setdiff1d(np.arange(m),r);ix1,jx1=linear_sum_assignment(-score[np.ix_(ix,jx)]);bad=set(zip(ix[ix1],jx[jx1]));use=np.array([(u,v)not in bad for u,v in zip(i,j)]);return i[use],j[use],q[use],r,c,sorted([list(map(int,p))for p in bad])
def rarr(q):
 c,s=np.cos(q[:,2]),np.sin(q[:,2]);return np.stack((np.c_[c,s],np.c_[-s,c]),axis=1)
def solve(i,j,q,r,c,chain=True,tol=2.,top=18,fix=None):
 n=len(q);A=rarr(q);xy=q[:,:2];h=.5*(abs(A[:,0,0])+abs(A[:,0,1]));out=[];eq=[];idx={(u,v):l for l,(u,v)in enumerate(zip(i,j))}
 for l in range(n):
  for d in (0,1):
   out.append(([(2*l+d,-1.)],-h[l]-4e-7));out.append(([(2*l+d,1.),(2*n,-1.)],-h[l]-4e-7))
   k=[i[l],j[l]][d];isfull=(j[l]in r)if d==0 else(i[l]in c)
   if isfull and k in (0,12):eq.append(([(2*l+d,1.)]+([(2*n,-1.)]if k==12 else[]), (1 if k==0 else -1)*(h[l]+4e-7)))
 # Choose fixed SAT branch from the independent rail profiles; then all centers and common L are variables.
 # New collisions among omitted distant pairs are checked explicitly and added on a fresh separation branch.
 pairs=cKDTree(xy).query_pairs(2.5,output_type='ndarray');mandatory=set()
 for l,(u,v) in enumerate(zip(i,j)):
  for d,k in [(0,(u+1,v)),(1,(u,v+1))]:
   if k in idx and (v in r if d==0 else u in c):mandatory.add(tuple(sorted((l,idx[k]))))
 def add(a,b,z,isjoint):
  ns=np.r_[A[a],A[b]];dot=ns@z;k=np.argmax(abs(dot));nn=ns[k]*np.sign(dot[k]+1e-20);g=sep(q[a,2],q[b,2])+6e-7;coeff=[(2*a,nn[0]),(2*a+1,nn[1]),(2*b,-nn[0]),(2*b+1,-nn[1])];(eq if isjoint and chain else out).append((coeff,-g))
  if isjoint and chain:
   # A single active face does not ensure physical touch when two segments
   # slide past. Uniformly expanded tiles must overlap along ALL four normals.
   for v in ns:
    for sgn in (1.,-1.):
     xx,yy=v*sgn;out.append(([(2*a,xx),(2*a+1,yy),(2*b,-xx),(2*b+1,-yy)],g+3e-7))
 hit=set()
 for a,b in set(map(tuple,pairs))|mandatory:add(a,b,xy[b]-xy[a],(a,b)in mandatory);hit.add((a,b))
 def mat(L):
  ii=[];jj=[];dd=[];bb=[]
  for t,(co,g) in enumerate(L):
   bb.append(g)
   for l,x in co:ii.append(t);jj.append(l);dd.append(x)
  return coo_matrix((dd,(ii,jj)),shape=(len(L),2*n+1)).tocsr(),np.array(bb)
 for iteration in range(10):
  M,v=mat(out);E,f=mat(eq);res=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=v,A_eq=E,b_eq=f,bounds=[(z-tol,z+tol)for z in xy.ravel()]+[(11.5,top) if fix is None else (fix,fix)],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not res.success:return None,res.status,iteration
  p=res.x[:-1].reshape(n,2);new=0
  for a,b in cKDTree(p).query_pairs(1.415):
   if (a,b)in hit:continue
   nrm=np.r_[A[a],A[b]];d=p[b]-p[a]
   if max(abs(nrm@d))<sep(q[a,2],q[b,2])+5e-7:add(a,b,d,False);hit.add((a,b));new+=1
  if not new:return np.c_[p,q[:,2]],float(res.fun),iteration
 return None,-1,10
def main():
 toy=control();print(toy,flush=True);rec=[];win={}
 for k,t in [(0,18),(1,24),(2,29),(3,21),(4,27),(5,30)]:
  for mode in ['one','turn']:
   i,j,q,r,c,holes=create(t,k,mode=='turn')
   for family,mask,bond in [('net',np.isin(j,r)|np.isin(i,c),True),('all',i==i,True),('release',i==i,False)]:
    w,z,it=solve(i[mask],j[mask],q[mask],r,c,bond)
    rec.append(dict(k=k,deg=t,mode=mode,holes=holes,arm=family,n=int(mask.sum()),status='ok' if w is not None else 'unsolved',value=z,iteration=it))
    if w is not None and z<win.get((family,mode),100):win[family,mode]=z;save(f'{family}_{mode}.csv',w)
 print(win,flush=True);Path('search.json').write_text(json.dumps(dict(toy=toy,results=rec),indent=2))
if __name__=='__main__':main()
