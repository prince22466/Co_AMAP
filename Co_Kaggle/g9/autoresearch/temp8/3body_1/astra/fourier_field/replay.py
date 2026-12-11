import os,sys,json,math,csv,hashlib
from pathlib import Path
from decimal import Decimal as D
import numpy as np,pandas as pd
from exact import proof,need
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def check(f):
 rs=list(csv.DictReader(open(f)));r={}
 for tag,k in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rr=rs if tag=='raw'else pd.read_csv(f,float_precision=k).astype(str).to_dict('records')
  _,_,s,msg=metric(len(rs),[dict(a,square_id=str(i))for i,a in enumerate(rr)]);need(msg=='ok',str(f)+' '+msg);r[tag]=s
 return dict(n=len(rs),routes=r,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','incorrect baseline')
 ans={};pf={}
 for d,L in [('control',4.95),('production',9.529)]:
  for f in sorted(Path(d).glob('*.csv')):
   if f.stem.endswith('_weights'):pf[f.as_posix()]=proof(f,L)
   else:ans[f.as_posix()]=check(f)
 groups={v['n']:[]for v in ans.values()};groups.update({17:[],82:[],81:[],11:[]})
 for rr in csv.DictReader(open(src)):
  n=int(rr['n'])
  if n in groups:groups[n].append(rr)
  if n>max(groups):break
 old={}
 for n,g in groups.items():
  if g:_,_,s,msg=metric(n,g);need(msg=='ok','S13');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for v in ans.values():v['gain']=str(D(old[v['n']])-D(v['routes']['raw']))
 import fixture
 wd=os.getcwd();os.chdir('control')
 try:out=fixture.run();need(out==json.loads(Path('fixture.json').read_text()),'planted oracle')
 finally:os.chdir(wd)
 for k in range(3):need(ans[f'control/n17_grow_{k}.csv']['n']==pf[f'control/n17_grow_{k}_weights.csv']['certified_floor_count']==17,'control mismatch')
 nominal=json.loads(Path('production/raw.json').read_text());tr=json.loads(Path('production/transitions.json').read_text())
 for z in range(3):
  actual=ans[f'production/grow_{z}.csv']['n'];v=tr[(z+1)*4-1];need(v['proxy_size']==1 and v['proxy_count']==actual and v['raw_same_pose_fullsize_conflicts']==0,'production end')
 return dict(baseline=old,fixtures=ans,finite_grid_proof=pf,synthetic_oracle=out,production_transition=tr)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
