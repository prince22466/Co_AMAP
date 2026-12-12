"""Recompute the witnessed entrant clearance before/after (not an optimality claim)."""
import json,csv,math,sys
from pathlib import Path
from decimal import Decimal as DD
import numpy as np
from diskcover import readp
def cap(q,z,L):
 p=q[:,:2];a,b=z[2],q[:,2];d=z[:2]-p
 def h(x):return (abs(np.cos(x))+abs(np.sin(x)))/2
 def vmin(t):
  return np.maximum(abs(d[:,0]*np.cos(t)+d[:,1]*np.sin(t)),abs(d[:,1]*np.cos(t)-d[:,0]*np.sin(t)))
 ind=np.maximum(2*(vmin(a)-h(a-b)),(vmin(b)-.5)/h(a-b));return float(min(min(*z[:2],*(L-z[:2]))/h(a),min(ind)))
def main(path):
 r=json.loads((path/'result.json').read_text());src=readp(path/'placed146.csv');rr=[]
 for a in r['arms']:
  q=readp(path/a['file']);z=np.array(a['final_pose']);r0=cap(src,z,r['target']);r1=cap(q,z,r['target']);assert abs(r1-a['best'])<1e-10
  checks=a['intermediate_sweep_checks'];rr.append(dict(arm=a['arm'],partial_cap_at_same_terminal_pose_original=r0,partial_cap_at_same_terminal_pose_after=r1,changed_ids=[t[0] for t in a['trail']],distance_sum=sum(t[4] for t in a['trail']),lower_count_side_delta_vs_exact_S13=str(DD(a['v20']['decimal']['side'])-DD(r['source']['decimal']['side'])),min_winning_swept_translation_axis_gap=min(t['min_translation_swept_polygon_clearance'] for t in checks),min_winning_rotation_axis_gap=min(t['min_rotation_positive_axis_clearance'] for t in checks),attempted_events=sum(t['attempted'] for t in a['stats']),legal_endpoints=sum(t['legal_endpoints'] for t in a['stats'])))
 (path/'comparison.json').write_text(json.dumps(rr,indent=2));print(json.dumps(rr,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
