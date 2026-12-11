from fractions import Fraction as F
import numpy as np,itertools,sys,json,math,hashlib
from pathlib import Path
D=F(13,20)
E0=[(21,20,29),(21,-20,29),(12,5,13),(12,-5,13),(4,3,5),(4,-3,5)]
def des(raw):
 a,b,k,x,y=raw;return F(a,k),F(b,k),F(x,32),F(y,32)
def ncount(p,tiles):
 counts=[]
 for raw in tiles:
  c,s,x,y=des(raw);v=0
  for i,j in itertools.product(range(-1,2),repeat=2):
   a=p[0]+i-x;b=p[1]+j-y
   v+=int(abs(c*a+s*b)<F(1,2) and abs(-s*a+c*b)<F(1,2))
  counts.append(v)
 return counts
def clip(P,a,b,d,side):
 R=[]
 for x,y in zip(P,P[1:]+P[:1]):
  tx=side*(a*x[0]+b*x[1]-d);ty=side*(a*y[0]+b*y[1]-d)
  if tx>=0:R.append(x)
  if tx*ty<0:
   f=tx/(tx-ty);R.append((x[0]+f*(y[0]-x[0]),x[1]+f*(y[1]-x[1])))
 return R
def area(P):return sum(x[0]*y[1]-x[1]*y[0] for x,y in zip(P,P[1:]+P[:1]))/2
def arrange(tiles,d=D,rec=True):
 Q=[(d,d),(F(1),d),(F(1),F(1)),(d,F(1))];lines=set()
 for raw in tiles:
  c,s,x,y=des(raw)
  for a,b in [(c,s),(-s,c)]:
   for sg in (-1,1):
    for i,j in itertools.product(range(-1,2),repeat=2):
     v=F(sg,2)+a*(x-i)+b*(y-j);evals=[a*xx+b*yy-v for xx,yy in Q]
     if min(evals)<0<max(evals):
      normal=(a,b,v)
      if a<0:normal=tuple(-t for t in normal)
      lines.add(normal)
 cells=[Q]
 for a,b,v in sorted(lines):
  res=[]
  for p in cells:
   vals=[a*xx+b*yy-v for xx,yy in p]
   if min(vals)<0<max(vals):res.extend([clip(p,a,b,v,sg) for sg in (-1,1)])
   else:res.append(p)
  cells=res
 out=[];A=F(0);mi=100;hist={}
 for p in cells:
  s=area(p);assert s>0;A+=s;v=tuple(sum(x[k] for x in p)/len(p) for k in (0,1));cc=ncount(v,tiles);cl=len(tiles)-sum(cc);mi=min(mi,cl);key=','.join(map(str,cc));hist[key]=hist.get(key,F(0))+s
  if rec:out.append(dict(test=list(map(str,v)),count=cc,net=cl,area=str(s),polygon=[list(map(str,x)) for x in p]))
 assert A==(1-d)**2
 return dict(minimum=mi,cells=len(cells),area=str(A),lines=len(lines),signed_occupancy_areas={k:str(v) for k,v in sorted(hist.items())},partition=out)
def probe(raw,d,nn):
 # interior plus boundary-adjacent probes for candidate discovery. Deliberately never certifies.
 v=d+(1-d)*np.linspace(.00001,.99999,nn);xx,yy=np.meshgrid(v,v);px=xx.ravel();py=yy.ravel();rows=[]
 for a,b,k,ix,iy in raw:
  c=a/k;s=b/k;x=ix/32;y=iy/32;cs=np.zeros(len(px),dtype=int)
  for i,j in itertools.product([-1,0,1],repeat=2):
   dx=px+i-x;dy=py+j-y;cs+=(abs(c*dx+s*dy)<.5)&(abs(-s*dx+c*dy)<.5)
  rows.append(1-cs)
 return np.array(rows,dtype=np.int8)
def main(o):
 raw=[[*e,x,y] for e in E0 for x,y in itertools.product(range(32),repeat=2)];h=probe(raw,float(D),17);ids=np.flatnonzero((h>=0).all(1)&(h>0).any(1));assert not (h>0).all(1).any();pairs=[]
 # For TWO tilted kernels, a negative h at any sample cannot be offset by the other's h<=1.
 for z,i in enumerate(ids):
  js=ids[z+1:];ok=(h[js]+h[i]>=1).all(1)
  for j in js[ok]:pairs.append((int(i),int(j)))
 # Rank stability against small expansions of U (lower delta), favoring robust overlap.
 H=probe([raw[i] for i in ids],.60,17);index={i:k for k,i in enumerate(ids)}
 ranks=sorted(pairs,key=lambda p:(-int(((H[index[p[0]]]+H[index[p[1]]])>=1).sum()),-int(((h[p[0]]+h[p[1]])>=2).sum()),p))
 # Different direction/sign/residue combinations: limit near-duplicate pairs within a descriptor bin.
 keep=[];seen=set()
 for i,j in ranks:
  a,b=raw[i],raw[j];key=(tuple(a[:3]),tuple(b[:3]),(a[3]-b[3])//2,(a[4]-b[4])//2)
  if key in seen:continue
  t=arrange([a,b],rec=False)
  if t['minimum']<1:continue
  seen.add(key);keep.append(dict(ids=[i,j],tiles=[a,b],proof=t))
  if len(keep)==16:break
 assert keep
 full=arrange(keep[0]['tiles']);(o/'partition.json').write_text(json.dumps(full,indent=2))
 # Adversarial signed control: add one bad tilted kernel to near-boundary of a robust two-witness cover,
 # construct a sampled false positive for union-of-holes that exact signed counting rejects.
 p=keep[0];hi=h[p['ids'][0]]+h[p['ids'][1]];bad=next(i for i in range(len(h)) if (hi+h[i]<1).any());adv=arrange(p['tiles']+[raw[bad]],rec=False);assert adv['minimum']<1
 result=dict(delta=str(D),raw_single_kernels=len(raw),screened_uncovered_single=int(sum((h>0).all(1))),screened_eligible_singles=len(ids),screened_signed_pairs=len(pairs),kept=keep,adversarial_false_union=dict(tiles=p['tiles']+[raw[bad]],proof=adv),single_arbitrary_bearing_obstruction='disk radius 1/2 vs maximum distance delta/sqrt(2) from the phase obstacle union',selected=keep[0]['tiles'])
 (o/'synth.json').write_text(json.dumps(result,indent=2));print('raw',len(raw),'eligible',len(ids),'pairs',len(pairs),'exact',len(keep),'winner',keep[0]['tiles'],full['minimum'],full['cells'],full['signed_occupancy_areas'],'adversarial',adv['minimum'])
if __name__=='__main__':main(Path(sys.argv[1]))
