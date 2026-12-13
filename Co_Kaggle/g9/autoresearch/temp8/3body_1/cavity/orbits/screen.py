from pathlib import Path
import numpy as np,csv,sys,json
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from transfer import read,length
from choose import align
from cavity import half
def trans(q,k):
 r=q.copy()
 if k==0:r[:,:2]*=-1;r[:,2]+=np.pi
 elif k==1:r[:,0]*=-1;r[:,2]=np.pi-r[:,2]
 elif k==2:r[:,1]*=-1;r[:,2]=-r[:,2]
 elif k==3:r[:,:2]=q[:,[1,0]];r[:,2]=np.pi/2-r[:,2]
 else:r[:,:2]=-q[:,[1,0]];r[:,2]=3*np.pi/2-r[:,2]
 return r
def ctr(p):
 p=align(p);h=half(p[:,2,None]);p[:,:2]-=(p[:,:2]+h).max(0)/2;return p
def fold(y):return (y+np.pi/4)%(np.pi/2)-np.pi/4
def match(p,k):
 q=trans(p,k);b=fold(q[:,None,2]-p[None,:,2]);d=cdist(q[:,:2],p[:,:2]);s=d**2+.42*b**2
 i,j=linear_sum_assignment(s);return j,float(np.sqrt(s[i,j].mean())),float(d[i,j].max()),int((j[j]!=np.arange(len(j))).sum()),int((i==j).sum())
def collect(src,gaps):
 d={int(r['n']):float(r['reported_frontier_side']) for r in csv.DictReader(open(gaps))};N=[n for n in range(165,512) if n in d and n not in [199,201,203,219,232,241,242,264,266,271,272,290,303,308,309,332,344,345,369,371,384]];D=read(src,N);data=[]
 for n,p in D.items():
  g=length(p)-d[n]
  if g<.0004:continue
  p=ctr(p);ms=[match(p,k)[1:] for k in range(5)];data.append(dict(n=n,width=length(p),gap=g,lever=length(p)/n*g,by_sym=ms))
 return data
if __name__=='__main__':
 z=collect(Path(sys.argv[1]),Path(sys.argv[2]));Path(sys.argv[3]).write_text(json.dumps(z));w=[]
 for r in z:
  m=min((t[0],k,t) for k,t in enumerate(r['by_sym']));w.append((m[0],r['n'],m[1],r['gap'],m[2]))
 print(sorted(w)[:50])
