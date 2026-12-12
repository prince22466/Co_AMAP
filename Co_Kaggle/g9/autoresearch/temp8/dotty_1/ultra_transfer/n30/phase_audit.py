"""Enumerate angle-independent possibilities before continuous search (five extra tilted cells)."""
import argparse,itertools,json,math
from pathlib import Path
from ..experiment import routes
def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);args=p.parse_args()
 k=5;r=5;delta=.98;m=(1<<k)-1
 allowed=[]
 for i,j in itertools.product(range(-1,k),repeat=2):
  if i not in (-1,k-1) or j not in (-1,k-1):allowed.append((i,j))
 t={j:sum(1<<l for l in (j,j+1) if 0<=l<k) for j in range(-1,k)}
 # Compare 2*q*(sqrt(2)-1) <= 49*lines/50 by squaring positive
 # integer sides: 2*(100*q)^2 <= (100*q+49*lines)^2.
 th=[max(q for q in range(r+1) if 2*(100*q)**2<=(100*q+49*mask.bit_count())**2)
     for mask in range(1<<k)]
 flags={}
 for cols in itertools.combinations_with_replacement(range(-1,k),r):
  masks=[t[i] for i in cols]
  flags[cols]=(m==__import__('functools').reduce(int.__or__,masks,0),
         all(sum((u&mask)==u for u in masks)<=th[mask] for mask in range(1,1<<k)))
 total=math.comb(len(allowed),r);ncover=nhall=ncanon=0
 canon=set()
 for sites in itertools.combinations(allowed,r):
  x=tuple(sorted(q[0] for q in sites));y=tuple(sorted(q[1] for q in sites))
  ncover+=flags[x][0] and flags[y][0]
  if flags[x][1] and flags[y][1]:
   nhall+=1
   orbit=[]
   for swap,a,b in itertools.product((False,True),repeat=3):
    flip=lambda j:k-2-j
    cells=[(flip(v) if a else v,flip(w) if b else w) for v,w in [(j,i) if swap else (i,j) for i,j in sites]]
    orbit.append(tuple(sorted(cells)))
   canon.add(min(orbit))
 assert nhall<=ncover<=total
 records={}
 for name,rec in sorted(json.loads(Path(__file__).with_name('evidence.json').read_text()).items()):
  if not isinstance(rec.get('witness'),list):continue
  sides=routes(rec['witness'])
  assert all(q is not None for q in sides),(name,sides)
  records[name]={'n':len(rec['witness']),'pinned_v20_sides':sides}
 w=(1+math.sqrt(1-delta**2))/delta
 cutoff=math.degrees(math.pi/4-math.acos(w/math.sqrt(2)))
 output={'n':30,'L':5.98,'about':'exact finite enumeration of necessary slot constraints; not packing existence','tilted_count':5,'entire_grid_slots':36,'corner_pruned_slots':len(allowed),'unfiltered_sets_without_four_corners':total,'sets_covering_all_10_probes':ncover,'sets_passing_all_hall_masks':nhall,'d4_orbits_of_remaining_sets':len(canon),'min_folded_angle_for_edge_strips_deg':cutoff,'revalidated_witnesses':records}
 args.output.write_text(json.dumps(output,indent=2));print({k:v for k,v in output.items() if k!='revalidated_witnesses'})
if __name__=='__main__':main()
