"""Replay v20 on the unchanged field bytes and compare every returned count against the pinned incumbent."""
from pathlib import Path
import math,csv,hashlib,sys,json
from decimal import Decimal
import numpy as np
from refit import checks
from autoresearch.common.metric_v20 import evaluate_single_puzzle
def need(t,s):
 if not t:raise ValueError(s)
def run(path):
 data=Path(path).read_bytes();need(hashlib.sha256(data).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong incumbent')
 res=[];wanted={307,308}
 for f in [Path('toy.csv')]+sorted(Path('.').glob('strict*.csv')):
  rr=list(csv.DictReader(f.open()));rows=[{'square_id':str(i),**r} for i,r in enumerate(rr)];n=len(rr);wanted.add(n)
  q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rr]);_,_,s,msg=evaluate_single_puzzle(n,rows);a=checks(q)
  need(msg=='ok' and all(v['reason']=='ok' for v in a.values()),'fixture rejected')
  z,h=np.unique(q[:,2].round(9),return_counts=True);res.append(dict(file=f.name,n=n,exact=s,parser_sides={k:v['side'] for k,v in a.items()},bearing_counts=list(zip(map(float,z),map(int,h)))))
 old={n:[] for n in wanted}
 for r in csv.DictReader(open(path)):
  n=int(r['n'])
  if n>max(wanted):break
  if n in wanted:old[n].append(r)
 baseline={}
 for n,r in old.items():
  if r:
   _,_,s,msg=evaluate_single_puzzle(n,r);need(msg=='ok','S13 rejected');baseline[n]=s
  else:baseline[n]=str(math.ceil(math.sqrt(n)))
 for o in res:o['gain']=str(Decimal(baseline[o['n']])-Decimal(o['exact']));o['beats_S13']=Decimal(o['gain'])>0
 cc=[list(map(int,l.split())) for l in Path('bounds.txt').read_text().splitlines()];wide=[list(map(int,l.split())) for l in Path('wideguard.txt').read_text().splitlines()];need(cc==wide and [l[3] for l in cc]==[302]*3,'unstable conditional upper')
 return dict(s13=baseline,strict_witnesses=res,geometry_bound=dict(retained_root_cells=sum(l[2] for l in cc),upper_all=[l[3] for l in cc],upper_two_walls=[l[4] for l in cc],classification='guarded double geometry; integer fixed-point interval count'))
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
