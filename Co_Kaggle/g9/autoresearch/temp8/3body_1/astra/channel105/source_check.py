"""Known lower witness: original n104 group, unchanged on all three official-v20 parser routes."""
import csv,io,json,hashlib,sys
from fractions import Fraction as F
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
def run(src):
 with open(src,'rb') as f:
  h=f.readline();R=[]
  for raw in f:
   if raw.split(b',',2)[1]==b'104':R.append(raw)
   if len(R)==104:break
 B=h+b''.join(R);rows=list(csv.DictReader(io.StringIO(B.decode())));ck={}
 assert len(R)==104 and [int(r['square_id']) for r in rows]==list(range(104))
 for route in ['decimal','default','round_trip']:
  rr=rows if route=='decimal' else pd.read_csv(io.BytesIO(B),float_precision=None if route=='default' else route).astype(str).to_dict('records')
  _,_,s,reason=evaluate_single_puzzle(104,rr);assert reason=='ok' and F(s)<F('10.707107781186556');ck[route]={'side':s,'reason':reason}
 perimeter={}
 for name,ids in [('all_upright_ids',range(92)),('fixed_90',[i for i in range(92) if i not in (45,91)])]:
  sides={}
  for k in ('x','y'):
   vv=[F(rows[i][k]) for i in ids];lo,hi=min(vv),max(vv)
   for prefix,end in [('min',lo),('max',hi)]:
    sides[prefix+'_'+k]=[i for i,v in zip(ids,vv) if abs(v-end)<=F('0.0000000001')]
  perimeter[name]=dict(graphic_criterion='axis-aligned outer face within 1e-10 of corresponding native wall',counts={k:len(v) for k,v in sides.items()},distinct=len(set(sum(sides.values(),[]))),ids=sides)
 return dict(n=104,group_sha256=hashlib.sha256(B).hexdigest(),routes=ck,fixed_host_count=90,remaining_true_placements=14,perimeter=perimeter)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
