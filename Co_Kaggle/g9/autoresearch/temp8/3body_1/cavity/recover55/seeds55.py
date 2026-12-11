from pathlib import Path
import numpy as np,sys,json,hashlib,itertools
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from donor54 import read54
from transfer import length
from choose import align
def fold(a):return (a+np.pi/4)%(np.pi/2)-np.pi/4
def corners(core,L,rng,offset):
 # integer Ferrers stairs from a walk within distance of the source row counts
 c=core.copy()
 for _ in range(rng.integers(0,7)):
  j=int(rng.integers(len(c)));c[j]=np.clip(c[j]+rng.choice([-1,1]),0,7)
 c=np.sort(c)[::-1];c=np.array([i for i in c if i>0]);return np.array([(j+.5-L/2,L/2-(i+.5)) for i,k in enumerate(c) for j in range(k)])
def seedprep(src,out):
 out.mkdir(parents=True,exist_ok=True);p,bb=read54(src);p=align(p);p[:,:2]-=length(p)/2;p[:,2]=fold(p[:,2]);rng=np.random.default_rng(144355);theta=np.median(p[abs(p[:,2])>.08,2]);L=7.95;core=p[(p[:,0]+.02<p[:,1])&(abs(p[:,2])<.08)&(p[:,0]<L/2-1)&(p[:,1]>-L/2+1)] # derive actual 18-tile bank from donor (ids 0–17 found by connected component)
 first=p[:27];large=first[(abs(first[:,2])<.08)&(first[:,1]>-length(p)/2+.51)];_,cnt=np.unique(np.round(-large[:,1],3),return_counts=True);assert sorted(cnt)==[1,2,4,5,6];core=np.r_[cnt,0]
 source=np.r_[p,[[0,0,theta]]];samples=[];cost=[];cats=[]
 xx=np.array(list(itertools.product(range(-7,8),repeat=2)));corn=np.array([.5-L/2,.5-L/2])
 for k in range(6000):
  a=corners(core,L,rng,0);b=-a.copy() if k%3 else -corners(core,L,rng,0);ax=np.r_[a,b]
  if k%4!=3:ax=np.r_[ax,[corn,-corn]]
  if len(ax)<31 or len(ax)>43:continue
  # Compatible banks: both nonoverlap and not counting duplicate corners.
  ia,ja=np.triu_indices(len(ax),1)
  if (abs(ax[ia]-ax[ja]).max(1)<1-1e-8).any():continue
  an=theta*[.56,.75,.9,1.,1.16][k%5];c,s=np.cos(an),np.sin(an);R=np.array([[c,s],[-s,c]]);extent=.5*(abs(c)+abs(s));lim=L*.5-extent; pr=xx+rng.uniform(-.5,.5,2) if k%5 else xx.copy().astype(float)
  if k%2:pr[:,0]+=rng.uniform(-.45,.45,15)[xx[:,1]+7]
  xy=pr@R; xy=xy[abs(xy).max(1)<lim+.48];d=xy[:,None,:]-ax[None,:,:]
  dep=np.maximum(0,.5+extent-np.maximum(abs(d).max(2),abs(d@R.T).max(2)));pen=(dep**2).sum(1)+2*(np.maximum(0,abs(xy)-lim)**2).sum(1)
  need=55-len(ax);ii=np.argsort(pen,kind='stable')[:need];val=pen[ii].sum();q=np.r_[np.c_[ax,np.zeros(len(ax))],np.c_[xy[ii],np.full(need,an)]];samples.append(q);cost.append(float(val));cats.append((k%5,k%2))
 order=np.argsort(cost,kind='stable');ids=set(order[:120].tolist())
 for cat in sorted(set(cats)):
  sel=[i for i in order if cats[i]==cat and i not in ids];ids.update(sel[:6])
 others=[i for i in order if i not in ids];ids.update(rng.choice(others,15,replace=False).tolist())
 starts=[];desc=[]
 for j in sorted(ids):
  z=samples[j];ii,jj=linear_sum_assignment(cdist(source[:,:2],z[:,:2]));starts.append(z[jj]);desc.append(['construct',int(j),cost[j],cats[j]])
 ang=[0.,theta];g=np.arange(-3.45,3.46,.125);gr=np.stack(np.meshgrid(g,g),axis=-1).reshape(-1,2)
 for variant in range(8):
  q=p.copy();q[:,:2]*=1+(L-length(q))*.13
  if variant:
   v=variant-1;tilt=abs(q[:,2])>.08;q[tilt,:2]+=np.array([np.sin(v*1.78),np.cos(v*1.78)])*.19;q[tilt,2]*=[.78,1.12,1.,.72,1.15,.88,1.][v]
  for a in ang:
   R=lambda a:np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
   d=gr[:,None,:]-q[None,:,:2];ct=np.cos(q[:,2]);st=np.sin(q[:,2]);h=.5+.5*(abs(np.cos(q[:,2]-a))+abs(np.sin(q[:,2]-a)))
   dr=d@R(a).T;z1=np.maximum(abs(d[:,:,0]*ct+d[:,:,1]*st),abs(-d[:,:,0]*st+d[:,:,1]*ct));pen=(np.maximum(0,h-np.maximum(abs(dr).max(2),z1))**2).sum(1)+2*(np.maximum(0,abs(gr)+.5*(abs(np.cos(a))+abs(np.sin(a)))-L/2)**2).sum(1)
   for kk in range(4):
    j=pen.argmin();star=np.r_[q,[[*gr[j],a]]];starts.append(star);desc.append(['donor',variant,kk,float(a)]);pen[np.linalg.norm(gr-gr[j],axis=1)<.7]=1e8
 A=np.array(starts,dtype=float);np.save(out/'starts.npy',A);(out/'specs.json').write_text(json.dumps(desc));r=dict(donor_sha=hashlib.sha256(bb).hexdigest(),donor_side=length(p),donor_bank_rows=cnt.tolist(),donor_tilt=float(theta),compatible_staircases=len(cost),stair_seeds=len(ids),original_seeds=64,count=len(starts),input_hash=hashlib.sha256(A.astype('<f8').tobytes()).hexdigest());(out/'seeds.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':seedprep(*map(Path,sys.argv[1:3]))
