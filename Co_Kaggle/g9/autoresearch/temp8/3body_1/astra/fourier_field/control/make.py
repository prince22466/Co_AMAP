"""Reproduce the 3 exact seedwise n17 control outputs; not another parameter run."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from pressure import *
for n,L in [(17,4.95)]:
 o=Press(L,12,8)
 for seed in range(3):
  for tag in ['cold','grow']:
   v,l=o.anneal(n,seed+742,tag,250);w,ds=decode(o,v,seed,cap=1600,nt=3);assert len(w)==([13,12,11][seed]if tag=='cold'else 17)
   np.savetxt(f'n17_{tag}_{seed}.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
   if tag=='grow':
    q,wt,ids=candidates(o,v,1600);mass=np.rint(wt*1e7).astype(np.int64);keep=mass>0
    import csv
    with open(f'n17_{tag}_{seed}_weights.csv','w')as fp:
     wr=csv.writer(fp);wr.writerow(['x','y','angle','mass']);wr.writerows([[*map(lambda a:format(a,'.17g'),p),int(t)]for p,t in zip(q[keep],mass[keep])])
