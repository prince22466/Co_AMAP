import csv,json,sys,hashlib,itertools,math
from pathlib import Path
from decimal import Decimal as D
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from material import *
def area(p):return int(sum(cross(a,b)for a,b in zip(p,np.roll(p,-1,axis=0))))
def sep(a,b):
 axis=np.concatenate([normals(a),normals(b)]);p=a@axis.T;q=b@axis.T;return int(np.maximum(p.min(0)-q.max(0),q.min(0)-p.max(0)).max())
def window(f,p,z):
 orig=[j for j,(a,b)in enumerate(p)if U[a]@U[b]==0];alls=list(f[orig]);labels=[(int(f[j].sum(0)[0]//4),int(f[j].sum(0)[1]//4),int(p[j][0]))for j in orig];coll={}
 def extra(e):
  x,y,a,*t=e;b=a+2;q=poly(np.array([x,y])-(U[a]+U[b])//2,U[a],U[b]);need(inside(q[None,:,:],H)[0],'outside host');aff=[j for j,z in enumerate(f)if sep(q,z)<0];need(sorted(aff)==sorted(t)and not(set(t)&set(orig))and len(t)<=4 and connected(f,t),'exact slack faces');need(area(q)==800,'unit');return q
 for e in z['extra']: alls.append(extra(e));labels.append(tuple(e[:3]))
 need(all(sep(a,b)>=0 for a,b in itertools.combinations(alls,2)),'joint collisions')
 x,y,L=z['window'];clip=[i for i,q in enumerate(alls)if np.all(q.min(0)>=[x,y])and np.all(q.max(0)<=[x+L,y+L])];need(len(clip)==z['count']and [orig[i]for i in clip if i<len(orig)]==z['faces'],'clip count');return [labels[i]for i in clip],labels
def gen(f,labels):
 q=np.array([[x/20*1.0000003,y/20*1.0000003,0 if a==0 else math.atan2(3,4)]for x,y,a in labels]);np.savetxt(f,q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
def route(f):
 rows=list(csv.DictReader(open(f)));r={}
 for k,p in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rr=rows if k=='raw'else pd.read_csv(f,float_precision=p).astype(str).to_dict('records');_,_,s,msg=metric(len(rr),[dict(v,square_id=str(i))for i,v in enumerate(rr)]);need(msg=='ok',f'{f}: {msg}');r[k]=s
 return r
def main(src):
 raw=Path('book.json').read_bytes();d=json.loads(raw);need(d==mainbook(),'reconstructed material search');ih=json.load(open('inherited_hex.json'));flip=ih['physical_local_flip'];need([a['endpoint']for a in flip]==[['3/5','4/5'],['0','0']]and all(a['covered_area']=='12/5' for a in flip),'shared hex witness')
 D0={}
 for z in d['sets']:
  f,p,w=braid(None if z['lane']=='fixed'else z['seed']);need(z['word']==w and len(f)==24 and sum(area(q)for q in f)==area(H)and min(sep(a,b)for a,b in itertools.combinations(f,2))>=0,'braid coverage');need(all(inside(q[None,:,:],H)[0]for q in f),'braid containment');d0={}
  for k in ['best','whole']:
   v=z[k];u,allx=window(f,p,v);d0[k]=(u,allx)
  D0[z['lane'],z['seed']]=d0
 S=hashlib.sha256(src.read_bytes()).hexdigest();need(S=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');d0={}
 for z in csv.DictReader(open(src)):
  n=int(z['n'])
  if n>15:break
  d0.setdefault(n,[]).append(z)
 o={};tot=0
 for a in ('fixed','word'):
  z=[r for r in d['sets']if r['lane']==a];o[a]={}
  for k in ('best','whole'):
   xx=max(z,key=lambda r:r[k]['count']);s=xx['seed'];labels=D0[a,s][k][0];n=len(labels);file=Path(f'{a}_{k}_{n}.csv')
   if '--generate'in sys.argv:gen(file,labels)
   r=route(file);own=metric(n,d0[n])[2]if n in d0 else str(math.ceil(math.sqrt(n)));need(D(r['raw'])>=D(own),'unexpected offer');o[a][k]=dict(seed=s,window=xx[k]['window'],inside_originals=xx[k]['face_count'],slack=n-xx[k]['face_count'],all_preserved_across_host=8,count=n,transport=r,own_s13=own)
  o[a]['all_clip']=[x['best']['count']for x in z];o[a]['clip_faces_only']=[x['clip_raw']for x in z]
 R=[x-y for x,y in zip(o['word']['all_clip'],o['fixed']['all_clip'])]
 return dict(book_sha=hashlib.sha256(raw).hexdigest(),inherited_hex=ih,micro=d['micro'],unnudged_exact_with_all_originals=True,receipts=o,variable_word_wins=sum(x>0 for x in R),ties=R.count(0),losses=sum(x<0 for x in R),S13_SHA=S)
from material import main as mainbook
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
