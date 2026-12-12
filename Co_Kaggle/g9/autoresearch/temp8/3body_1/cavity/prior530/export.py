"""One-way symbolic encoder; target optimizer reads only JSON, not donor or target CSVs."""
from pathlib import Path
import numpy as np,json,sys
from scipy.spatial import cKDTree
from transfer import read,length
from choose import align
from cavity import half
from collections import Counter
P=np.pi
def anglebin(a):return np.rint(((a+P/4)%(P/2)-P/4)*24/P).astype(int)%12
def code8(d):return int(np.rint(np.arctan2(d[1],d[0])*4/P))%8
def typ(b):return 0 if b==0 else (1 if b==6 else (2 if b<6 else 3))
def key(a,b,c):return f'{typ(a)}/{typ(b)}/{c}'
def desc(p):
 p=align(p);L=length(p);n=len(p);bs=anglebin(p[:,2]);ed=[];wall=[[] for i in range(4)];counts={}
 h=half(p[:,2])
 for k in range(4):
  ax=k%2;g=p[:,ax]-h if k<2 else L-p[:,ax]-h
  ids=np.flatnonzero(g<.07);wall[k]=ids[np.argsort(p[ids,1-ax])].tolist()
 for i,j in cKDTree(p[:,:2]).query_pairs(1.70,output_type='ndarray'):
  i,j=int(i),int(j)
  for a,b in [(i,j),(j,i)]:
   d=p[b,:2]-p[a,:2];cd=code8(d);angs=np.array([p[a,2],p[a,2]+P/2,p[b,2],p[b,2]+P/2]);ax=np.c_[np.cos(angs),np.sin(angs)]
   G=abs(ax@d)-half(p[a,2]-angs)-half(p[b,2]-angs);z=G.argmax();contact=float(G[z])<.012;ka=key(bs[a],bs[b],cd);cnt=counts.setdefault(ka,[0,0]);cnt[0]+=1;cnt[1]+=int(contact)
   if a==i:
    # Encode only topological edge, 8-way center direction, bearing class and exact-vs-near contact bit.
    ed.append([i,j,cd,int(contact)])
 return dict(n=n,bearing_bins=bs.tolist(),wall_order=wall,edges=ed,contact_histogram=counts)
if __name__=='__main__':
 src,o=map(Path,sys.argv[1:]);o.mkdir(parents=True,exist_ok=True)
 d=read(src,[442,485]);z={str(n):desc(p) for n,p in d.items()};(o/'symbolic.json').write_text(json.dumps(z,separators=(',',':')))
