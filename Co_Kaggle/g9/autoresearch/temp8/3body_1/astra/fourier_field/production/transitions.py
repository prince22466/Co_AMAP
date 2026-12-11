"""Read-only diagnostic replay of the three predeclared growth trajectories."""
import sys,json,copy
from pathlib import Path
src=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(src))
from pressure import *
result=[];o=Press(9.529,12,8)
for seed in range(3):
 snaps={};v,_=o.anneal(82,742+seed,'grow',250,snapshots=snaps)
 for it,sc in [(60,.64),(105,.78),(150,.90),(250,1.)]:
  fp=copy.copy(o);fp.phys=o.phys.copy();fp.phys[:,:,:,:2]/=sc
  pts,ds=decode(fp,snaps[it],seed,cap=1600,nt=3);pts[:,:2]*=sc
  # Full-unit collisions on exactly the same poses. Matching is a necessary
  # number of removed sites, not an optimal maximum feasible subset.
  G=gram(pts);np.fill_diagonal(G,False);edges=np.c_[np.where(np.triu(G,1))];used=set();M=0
  for i,j in edges:
   if i not in used and j not in used:used.update([i,j]);M+=1
  if sc==1:assert np.allclose(pts,np.loadtxt(f'grow_{seed}.csv',skiprows=1,delimiter=','),rtol=0,atol=2e-15)
  result.append(dict(seed=742+seed,iteration=it,proxy_size=sc,proxy_count=len(pts),raw_same_pose_fullsize_conflicts=len(edges),disjoint_conflicts=M,unchanged_pose_unit_count_upper=len(pts)-M))
Path('transitions.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
