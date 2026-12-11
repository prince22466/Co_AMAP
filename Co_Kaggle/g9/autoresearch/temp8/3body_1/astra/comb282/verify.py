"""Independent tile-level SAT (all distances, no neighborhood skipping), source-byte metric and small DP oracle."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
from decimal import Decimal
from collections import defaultdict
import numpy as np
import pandas as pd
from refit import checks
from autoresearch.common.metric_v20 import evaluate_single_puzzle
from control import margin
def need(ok,m):
 if not ok:raise ValueError(m)
def rd(path):
 states=[]
 for l in (path/'states.txt').read_text().splitlines():
  raw=l.split();v=list(map(int,raw[:7]));p=np.array(list(map(float,raw[7:]))).reshape(-1,3);need(len(p)==v[6] and v[0]==len(states),'bad state');states.append((v,p))
 return states
def small_test(states,folder,guard=2e-6):
 # Three consecutive supercells across one central stripe; independently check all two-hand states,
 # including three advertised poses + empty per marker (4^6=4096 complete configurations).
 options=defaultdict(list);edges=set()
 for s,q in states:
  if s[2] in (-1,0,1) and s[3]==0 and s[5] in (6,10,19):options[s[2],s[4]].append(s[0]);
 for l in (folder/'edges.txt').read_text().splitlines():edges.add(tuple(map(int,l.split())))
 ids=sorted({n for v in options.values() for n in v}); collision={};
 for a,b in itertools.combinations(ids,2):
  if states[a][0][1]==states[b][0][1]:continue
  val=margin(states[a][1],states[b][1])<=-guard;need(val==((a,b) in edges),'C++ overlap graph mismatch');collision[a,b]=val
 def good(a,b):return a<0 or b<0 or not collision[min(a,b),max(a,b)]
 def weight(sel):return sum(states[v][0][-1] for v in sel if v>=0)
 slots=[[ -1,*options[i,h]] for i in (-1,0,1) for h in (-1,1)];total=0;best=-1
 for z in itertools.product(*slots):
  total+=1
  if all(good(a,b) for a,b in itertools.combinations(z,2)):best=max(best,weight(z))
 pre=[];val=[]
 for ix in range(3):
  st=[(a,b) for a,b in itertools.product(*slots[2*ix:2*ix+2]) if good(a,b)];v=[weight(s)+max((w for p,w in zip(pre,val) if all(good(a,b) for a in s for b in p)),default=0) for s in st];pre,val=st,v
 need(max(val)==best,'small stripe oracle disagrees');return {'labeled_configurations':total,'bruteforce':best,'stripe_dp':max(val)}
def verify(path):
 need(hashlib.sha256(path.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong incumbent');want={273,274,282};out=[];t=Path('toy.csv'); trials=[{'csv':t}];meta=[]
 for k in range(4):
  u=Path(f'u{k}');us=rd(u);S=defaultdict(int)
  for z,_ in us:S[z[1]]=max(S[z[1]],z[6]);
  U=sum(S.values()); lines=[l.split() for l in (u/'status.txt').read_text().splitlines()];upper=[int(l[-1]) for l in lines if l[:2]==['stripe','upper']];V=min(upper); m={'profile':k,'raw_slots':U,'within_block_upper':int(lines[0][-1]),'undeleted_stripe_uppers':upper,'arbitrary_interior_chip_upper':(V+3*U)//4,'small_oracle':small_test(us,u)};meta.append(m)
  vdir=Path(f'v{k}');vst=rd(vdir);vv=defaultdict(int)
  for z,_ in vst:vv[z[1]]=max(vv[z[1]],z[6]);
  U2=sum(vv.values());vvlines=[l.split() for l in (vdir/'status.txt').read_text().splitlines()];V2=[int(l[-1]) for l in vvlines if l[:2]==['stripe','upper']];m['independent_tooth_Hausdorff_0.025']={'slots':U2,'stripe_uppers':V2,'arbitrary_interior_chip_upper':(min(V2)+3*U2)//4,'small_oracle':small_test(vst,vdir,.050002)}
  p=Path(f'p{k}');ps=rd(p);select=list(map(int,(p/'winning.txt').read_text().split()));need(len({ps[j][0][1] for j in select})==len(select),'two poses for marker');foo=[ps[t][1] for t in select];q=np.concatenate(foo); labels=[ps[t][0] for t in select]; mn=min(margin(a,b) for ai,a in enumerate(foo) for b in foo[:ai]);need(mn>1e-8,'winning union overlaps');fn=Path('strict%d.csv'%k);np.savetxt(fn,q,delimiter=',',header='x,y,angle',comments='',fmt='%.17g');trials.append({'csv':fn});m.update(strict_count=len(q),strict_min_separation=mn,active_hands={str(h):sum(z[4]==h for z in labels) for h in (-1,1)},strict_bearings=len(np.unique(q[:,2])))
 for t in trials:
  f=t['csv'];rr=list(csv.DictReader(f.open()));rows=[{'square_id':str(i),**r} for i,r in enumerate(rr)];q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rr]);n=len(q);want.add(n);_,_,side,msg=evaluate_single_puzzle(n,rows);metrics=checks(q);need(msg=='ok' and all(v['reason']=='ok' for v in metrics.values()),'metric rejection');forms={}
  for route,prec in [('round_trip','round_trip'),('default',None)]:
   frame=pd.read_csv(f,float_precision=prec).astype(str);frame.insert(0,'square_id',list(map(str,range(n))));_,_,ss,why=evaluate_single_puzzle(n,frame.to_dict('records'));need(why=='ok','saved bytes rejected');forms[route]=ss
  out.append({'file':f.name,'n':n,'side':side,'saved_bytes_routes':forms})
 rr=defaultdict(list)
 for r in csv.DictReader(path.open()):
  n=int(r['n']);
  if n in want:rr[n].append(r)
  if n>max(want):break
 old={}
 for n in sorted(want):
  if rr[n]:_,_,s,reason=evaluate_single_puzzle(n,rr[n]);need(reason=='ok','S13 rejected');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for d in out:d['gain_over_S13']=str(Decimal(old[d['n']])-Decimal(d['side']))
 return {'conditional_uppers':meta,'verified_layouts':out,'S13':old}
if __name__=='__main__':
 import sys;print(json.dumps(verify(Path(sys.argv[1])),indent=2))
