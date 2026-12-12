from guard import *
from finish import main as full
from autoresearch.common.metric_v20 import evaluate_single_puzzle
import hashlib
def run(path):
 data=pathlib.Path(path).read_bytes();assert hashlib.sha256(data).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
 ls=json.load(open('cover.json'));out=[];target={102,101,82,16}
 for t in ls:
  rows=list(csv.DictReader(open(t['f'])));n=len(rows);target.add(n)
  er=[{'square_id':str(i),**r} for i,r in enumerate(rows)];_,_,s,msg=evaluate_single_puzzle(n,er);q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows]);c=checks(q);assert msg=='ok' and all(v['reason']=='ok' for v in c.values())
  if not t['f'].startswith('collar'):
   p=np.concatenate(outer([[r[k] for k in ('x','y','angle')] for r in rows[:82]]));cov=np.zeros(len(p),bool)
   for g in t['cover']:
    for b in np.array(g):
     assert sum((b[2:]-b[:2])**2)<S*S;cov|=((p-H//2>=b[:2])&(p+H//2<=b[2:])).all(1)
   assert cov.all()
  out.append(dict(file=t['f'],n=n,side=s,fixed_upper=101 if t['f'].startswith('collar') else t['ub']))
 sr={n:[] for n in target}
 for r in csv.DictReader(open(path)):
  n=int(r['n'])
  if n>max(target):break
  if n in target:sr[n].append(r)
 baseline={}
 for n,r in sr.items():
  if r:
   _,_,s,msg=evaluate_single_puzzle(n,r);assert msg=='ok';baseline[n]=s
  else:baseline[n]=str(math.ceil(math.sqrt(n)))
 toyrows=list(csv.DictReader(open('toy.csv')));nt=len(toyrows);toyraw=[{'square_id':str(i),**r} for i,r in enumerate(toyrows)];_,_,ts,msg=evaluate_single_puzzle(nt,toyraw);assert msg=='ok'
 toy_comp=dict(n=nt,side=ts,S13_side=baseline[nt],beats_S13=D(ts)<D(baseline[nt]))
 for item in out:item['beats_S13']=D(item['side'])<D(baseline[item['n']])
 full();return dict(s13=baseline,toy_control=toy_comp,actual=out)
if __name__=='__main__':r=run(sys.argv[1]);pathlib.Path('summary.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
