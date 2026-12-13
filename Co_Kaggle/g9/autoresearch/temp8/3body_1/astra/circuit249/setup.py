import csv,math,numpy as np,sys,json
from scipy.optimize import linear_sum_assignment
from pathlib import Path
L=15.99
p=np.array([[float(r[z]) for z in ('x','y','angle')] for r in csv.DictReader(open(sys.argv[1])) if r['n']=='241']);p[:,:2]*=1+3e-9;h=((np.abs(np.cos(p[:,2]))+np.abs(np.sin(p[:,2])))/2)[:,None];p[:,:2]+=(L-(p[:,:2]+h).max(0)-(p[:,:2]-h).min(0))/2;grid=np.array([(i,j) for i in range(16) for j in range(16)]);xy=.5+(L-1)*grid/15;a,b=linear_sum_assignment(((p[:,None,:2]-xy)**2).sum(2));ids=np.zeros(256,dtype=int)-1;ids[b]=a;x=xy.copy();x[b]=p[a,:2];np.savetxt('donor.txt',p,fmt='%.17g');shape=np.array([(0,0),(4,0),(4,2),(3,2),(3,3),(2,3),(2,4),(0,4)])
def loop(poly):
 out=[]
 for u,v in zip(poly,np.roll(poly,-1,axis=0)):
  d=v-u;n=int(max(abs(d)));out +=[u+k*d//n for k in range(n)]
 return np.array(out)
choices=[]
for pat,poly in enumerate([shape, np.array([(0,0),(5,0),(5,2),(4,2),(4,3),(3,3),(3,4),(1,4),(1,3),(0,3)])]):
 for turn in range(4):
  w=loop(poly);w-=w.min(0);span=w.max(0)
  for i in range(1,15-span[0]):
   for j in range(1,15-span[1]):
    z=w+[i,j];I=z[:,0]*16+z[:,1];mask=ids[I]>=0;K=mask.sum();P=x[I];ang=p[ids[I][mask],2];mm=int(mask.size-K);D=np.linalg.norm(P-np.roll(P,1,axis=0),axis=1);count=[sum(ang<-.07),sum(ang>.07),sum(abs(ang)<.02)];
    if mm not in (1,2) or min(count)<1 or max(D)>2.35:continue
    # Prioritize vacancy with wall-remote access, both physical grains, then large surplus arclength.
    D0=np.linalg.norm(P[~mask,None,:]-p[~np.isin(np.arange(len(p)),ids[I]),:2],axis=2).min(axis=1);key=(min(count),min(D0),D.sum()-K)
    choices.append((key,pat,turn,i,j,x[I],ids[I]));
  poly=np.c_[-poly[:,1],poly[:,0]]
choices.sort(key=lambda t:t[0],reverse=True);selected=[]
for r in choices:
 if all((r[1]!=a[1] or r[2]!=a[2]) and len(set(r[-1])&set(a[-1]))<.68*len(a[-1]) for a in selected):selected.append(r)
 if len(selected)==3:break
for k,r in enumerate(selected):
 print(k,r[:5]);np.savetxt('loop%d.txt'%k,np.c_[r[-2],r[-1]],fmt=['%.17g','%.17g','%d']);
# A control staircase has 16 intended slots and one missing on its long lower leg. Rephase that leg's three instead of two gaps.
q=loop(shape).astype(float)*1.00005+1.;native=np.c_[q,np.zeros(len(q))];rem=2;native=np.delete(native,rem,axis=0);native[1,0]=1+4.0002/3;native[2,0]=1+8.0004/3;np.savetxt('toy_input.txt',native,fmt='%.17g');np.savetxt('toyloop.txt',np.c_[q,np.where(np.arange(len(q))==rem,-1,np.arange(len(q))-(np.arange(len(q))>rem))],fmt=['%.17g','%.17g','%d'])
