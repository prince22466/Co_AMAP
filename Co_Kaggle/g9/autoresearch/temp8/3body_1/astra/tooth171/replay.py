import csv,subprocess as sp,sys,hashlib,os,json,math,collections
from pathlib import Path
from decimal import Decimal as D
from fractions import Fraction as F
import pandas as pd,numpy as np
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric

def need(ok,m):
 if not ok:raise ValueError(m)
def run(*args,wide=None):
 e=os.environ.copy();e.pop('SUPPORT_SPAN',None)
 if wide:e['SUPPORT_SPAN']=wide
 return sp.check_output(list(map(str,args)),text=True,env=e).strip()
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong incumbent');run('g++','-std=c++17','-O3','enum.cpp','-o','enum');res={};trials=[]
 for m in [7,8,12,13]:run(sys.executable,'make.py',m);trials+=json.load(open(f'm{m}.json'))
 for ref,S in [('fixed',None),('interval','13.5:13.5714285714')]:
  run(sys.executable,'words.py',wide=S);hist=run('./enum');h={int(l.split()[0]):int(l.split()[1]) for l in hist.splitlines()};need(sum(h.values())==2**22 and max(h)<=170,'word preflight');res[ref]={'L':S or '13.5699','h':h,'forbidden':Path('ban.txt').read_text().strip(),'lookup_sha256':hashlib.sha256(Path('local.txt').read_bytes()).hexdigest()}
  if S is None:keys=Path('masks.txt').read_text().split();run(sys.executable,'words.py',*keys)
 files=sorted(list(Path('.').glob('m*_*.csv'))+[Path('word'+k+'_'+tag+'.csv') for k in keys for tag in ['free','rigid']]);out=[];rejected=[]
 for f in files:
  rows=[{'square_id':str(i),**r} for i,r in enumerate(csv.DictReader(f.open()))];n=len(rows);_,_,side,why=metric(n,rows);
  if why!='ok':need(f.name in ('m13_2_free.csv','m13_2_rigid.csv'),'bad raw '+str(f));rejected.append([f.name,why]);continue
  ds={}
  for key,prec in [('round_trip','round_trip'),('default',None)]:
   p=pd.read_csv(f,float_precision=prec).astype(str);p.insert(0,'square_id',list(map(str,range(n))));_,_,ss,why=metric(n,p.to_dict('records'));need(why=='ok','parser fail '+str(f));ds[key]=ss
  out.append(dict(file=f.name,n=n,side=side,routes=ds))
 need(len(files)==28,'unexpected fixture count');wanted={170,171}|{x['n'] for x in out};groups=collections.defaultdict(list)
 for r in csv.DictReader(src.open()):
  n=int(r['n']);
  if n in wanted:groups[n].append(r)
  if n>max(wanted):break
 old={}
 for n in sorted(wanted):
  if groups[n]:_,_,side,why=metric(n,groups[n]);need(why=='ok','incumbent rejected');old[n]=side
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for v in out:v['side_gain']=str(D(old[v['n']])-D(v['side']))
 p=np.array([[float(r[z]) for z in ('x','y','angle')] for r in groups[50]]);t=p[np.abs(p[:,2])>.01,:];need(len(t)==16 and max(abs(np.cos(t[:,2])-.8))<1e-12 and max(abs(np.sin(t[:,2])-.6))<1e-12,'incorrect source bearing');u=t[:,0]*.8+t[:,1]*.6;from collections import Counter;regs=Counter(np.round(u%1,8));comm=regs.most_common(1)[0][0];fold=Counter()
 for v,k in regs.items():
  d=float(v-comm);fold[str(F(d-round(d)).limit_denominator(210))]+=k
 need(dict(fold)=={'0':10,'-4/21':3,'4/21':3},'incorrect tilt phases');res['derivation']={'group':50,'tilted':len(t),'center_line_u_shifts':sorted(fold.items()),'stair_advance_uv':['7/5','1/5'],'period5':['7','1']};return dict(screens=res,rejected_controls=rejected,s13=old,fixtures=out,fixed_cases=trials,word_controls=json.load(open('bestwords.json')))
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
