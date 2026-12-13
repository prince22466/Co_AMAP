from weave import *
import hashlib
from decimal import Decimal as D
from autoresearch.common.metric_v20 import evaluate_single_puzzle
def need(t,s):
 if not t:raise ValueError(s)
def run(path):
 data=pathlib.Path(path).read_bytes();need(hashlib.sha256(data).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','not exact S13')
 fs=['toy.csv']+['real_%d.csv'%i for i in range(1,5)]
 sizes={91,90};cand=[]
 for f in fs:
  rows=list(csv.DictReader(open(f)));q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows]);n=len(q);sizes.add(n)
  er=[{'square_id':str(i),**r} for i,r in enumerate(rows)];_,_,s,why=evaluate_single_puzzle(n,er);c=checks(q)
  need(why=='ok' and all(v['reason']=='ok' for v in c.values()),'fixture invalid')
  cand.append(dict(file=f,n=n,exact=s,parser_sides={k:v['side'] for k,v in c.items()}))
 sr={n:[] for n in sizes}
 for r in csv.DictReader(open(path)):
  n=int(r['n'])
  if n>max(sizes):break
  if n in sizes:sr[n].append(r)
 baseline={}
 for n,r in sr.items():
  if r:
   _,_,s,msg=evaluate_single_puzzle(n,r);need(msg=='ok','S13 rejection');baseline[n]=s
  else:baseline[n]=str(math.ceil(math.sqrt(n)))
 for o in cand:o['beats_S13']=D(o['exact'])<D(baseline[o['n']])
 sat=json.load(open('saturation.json'));actual=json.load(open('actual.json'));need([t['total_upper'] for t in sat]==[t['mixed'] for t in actual],'upper/lower mismatch')
 gate=json.load(open('reachable.json'));need(gate['max'][0]==82 and gate['grains']==2676,'wrong overall bound')
 return dict(baseline=baseline,fixtures=cand,conditional_tight_bounds=[t['total_upper'] for t in sat])
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
