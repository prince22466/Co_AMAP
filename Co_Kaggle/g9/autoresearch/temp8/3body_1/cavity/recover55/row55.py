"""Diagnose finalist-only geometry, without any source CSV or target access; doesn't optimize."""
from check55 import *
def inspect(out):
 rows=[];ids=[18,54,32,31,30,29,28,27]
 for m in [0,1]:
  bb=(out/f'best_{m}.csv').read_bytes();q=align(read_pose(bb));p=q[ids];x=p[:,0];he=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))
  rows.append(dict(arm=m,group_sha=hashlib.sha256(bb).hexdigest(),row_ids=ids,x=np.round(x,12).tolist(),max_abs_fold_angle_rad=float(max(abs(fold(p[:,2])))),y_spread=float(np.ptp(p[:,1])),minimum_horizontal_center_spacing=float(min(np.diff(x))),row_horizontal_bounding_span=float(max(x+he)-min(x-he)),total=float(length(q)),relevant_to='these two sealed finalists only, not a global impossibility proof'))
 (out/'wall_row.json').write_text(json.dumps(rows,indent=2));print(rows)
if __name__=='__main__':inspect(Path(sys.argv[1]))
