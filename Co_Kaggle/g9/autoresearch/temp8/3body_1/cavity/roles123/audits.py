from go import *
from mpmath import iv,mp
import csv,io
def audit(src,out):
 iv.dps=50;mp.dps=60;s=group(src,123);rows=list(csv.DictReader(io.StringIO(s.decode())));ff=[[] for i in range(4)]
 for row in rows:
  x,y,t=[iv.mpf(row[k]) for k in ['x','y','angle']];h=(abs(iv.sin(t))+abs(iv.cos(t)))/2
  for arr,v in zip(ff,[x-h,y-h,-x-h,-y-h]):arr.append(v)
 result=[]
 for arr in ff:
  m=min(a.b for a in arr);lo=min(a.a for a in arr);possible=[i for i,a in enumerate(arr) if not a.a>m];near=[i for i,a in enumerate(arr) if a.b-lo<iv.mpf('1e-7')];far=[a for i,a in enumerate(arr) if i not in near];v=min(a.a for a in far)-m
  result.append(dict(exact_extremum_contenders=possible,near_tie_1e_7=near,nearest_nontied_lower_gap=float(v.a),near_tie_upper_spread=float((max(arr[i].b for i in near)-lo).b),guaranteed_exact_ties_if_same_coordinate_and_same_angle=all(rows[i]['angle']==rows[possible[0]]['angle'] and rows[i][['x','y'][len(result)%2]]==rows[possible[0]][['x','y'][len(result)%2]] for i in possible)))
 rr=[]
 for k in (0,1):
  q=read(out/f'polished_{k}.csv',[123])[123];a=json.loads((out/f'arm_{k}.json').read_text());r=a['rows'][a['best'][1]];vs=faces(q);vs-=vs.min(0);ind=r['wall_ids']+[r['donated_bearing_from']]
  rr.append(dict(arm=k,role_ids=ind,final_angles_deg=np.rad2deg(q[ind,2]).tolist(),old_carrier_min_clearance=[float(vs[result[w]['near_tie_1e_7'],w].min()) for w in r['walls']]))
 (out/'supports.json').write_text(json.dumps(dict(walls=result,polished=rr),indent=2));print([(w['exact_extremum_contenders'],w['nearest_nontied_lower_gap']) for w in result])
if __name__=='__main__':audit(*map(Path,sys.argv[1:3]))
