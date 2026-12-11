"""Read-only archive census. Alignment registers static measurements; it does not change any pose candidate."""
import sys,os,csv,io,hashlib,json,math,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from autoresearch.common.metric_v20 import evaluate_single_puzzle
import pandas as pd
def verify(byte,n):
 direct=list(csv.DictReader(io.StringIO(byte.decode())));out={}
 for key in ['decimal','round_trip','default']:
  d=direct if key=='decimal' else pd.read_csv(io.BytesIO(byte),float_precision=None if key=='default' else key).astype(str).to_dict('records')
  _,s,L,reason=evaluate_single_puzzle(n,d);out[key]={'side':L,'reason':reason,'score':s}
 return out
def group(path,n):
 with path.open('rb') as f:
  header=f.readline();sn=str(n).encode();rows=[v for v in f if v.split(b',',2)[1]==sn]
 assert len(rows)==n
 return header+b''.join(rows)
ROOT=Path('.')
D=ROOT/'research_astra_solver/qdinventory'
head=b'id,n,square_id,x,y,angle\n'
names=['s1','s2','s3','s4','s5','s6','s13','t6','t7','s7_polished']
def source(n):
 archive=os.environ.get('G9_ARCHIVE')
 if archive:
  p=Path(archive)
  if n=='s7_polished':return p/'autoresearch/temp1/polished.csv'
  if n in ['t6','t7']:return p/('autoresearch/temp'+n[1:]+'/submission.csv')
  return p/('submissions/submission_'+n[1:]+'.csv')
 return D/'snapshots/polished65.csv' if n=='s7_polished' else ROOT/(n+'.csv')
def snap(p):
 x=group(p,65);return head+b'\n'.join(x.splitlines()[1:])+b'\n'
def props(b):
 rows=list(csv.DictReader(io.StringIO(b.decode())));rows.sort(key=lambda z:int(z['square_id']))
 assert [int(v['square_id']) for v in rows]==list(range(65))
 return np.array([[float(z[k]) for k in ['x','y','angle']] for z in rows])
def gaps(q):
 xy=q[:,:2];z=q[:,2];c=np.cos(z);s=np.sin(z);dx=(xy[None,:,0]-xy[:,None,0]);dy=(xy[None,:,1]-xy[:,None,1]);A=abs(dx*c[:,None]+dy*s[:,None]);B=abs(-dx*s[:,None]+dy*c[:,None]);H=.5*(1+abs(np.cos(z[:,None]-z))+abs(np.sin(z[:,None]-z)))
 return np.maximum.reduce([A,B,A.T,B.T])-H
def posefit(q,t):
 x=q[:,:2]-q[:,:2].mean(0);y=t[:,:2]-t[:,:2].mean(0)
 gx,gy=gaps(q),gaps(t);M=np.triu(np.ones((65,65),bool),1);best=None
 for sg in [1,-1]:
  u=x.copy();u[:,1]*=sg
  for angle in np.arange(32)*np.pi/16:
   for it in range(35):
    c=np.cos(angle);s=np.sin(angle);v=u@np.array([[c,s],[-s,c]])
    idx=linear_sum_assignment(cdist(v,y,'sqeuclidean'))[1];w=y[idx]
    phi=math.atan2(np.sum(u[:,0]*w[:,1]-u[:,1]*w[:,0]),np.sum(u*w))
    if abs(np.sin((phi-angle)/2))<1e-13:break
    angle=phi
   c=np.cos(angle);s=np.sin(angle);v=u@np.array([[c,s],[-s,c]])
   idx=linear_sum_assignment(cdist(v,y,'sqeuclidean'))[1];w=y[idx];d=np.linalg.norm(v-w,axis=1)
   da=np.rad2deg(np.arctan2(np.sin(4*(sg*q[:,2]+angle-t[idx,2])),np.cos(4*(sg*q[:,2]+angle-t[idx,2])))/4)
   aa=gy[idx][:,idx]
   cont=[]
   for th in [1e-4,.012]:
    e=(gx<=th)&M;f=(aa<=th)&M
    cont.append(dict(threshold=th,old=int(e.sum()),new=int(f.sum()),symdiff=int(np.count_nonzero(e^f)),jaccard=int((e&f).sum())/max(1,int((e|f).sum()))))
   pair=dict(rms=float(np.sqrt(np.mean(d**2))),max=float(d.max()),rmsdeg=float(np.sqrt(np.mean(da**2))),hand=sg,deg=float(np.rad2deg(angle)),contacts=cont)
   score=(round(pair['rms'],10),round(pair['rmsdeg'],7),sum(k['symdiff'] for k in cont))
   if best is None or score<best[0]:best=(score,pair)
 p=best[1];p['numerical_duplicate']=p['rms']<=.002 and p['max']<=.01 and p['rmsdeg']<=.2 and max(x['symdiff'] for x in p['contacts'])<=4
 p['near_duplicate']=p['rms']<=.03 and p['max']<=.12 and p['rmsdeg']<=1.25 and min(x['jaccard'] for x in p['contacts'])>=.93
 return p
def run():
 z={};q={};digests={};pairs={}
 for name in names:
  b=snap(source(name));h=hashlib.sha256(b).hexdigest();digests[name]=h
  if h in z:continue
  vv=verify(b,65);assert all(x['reason']=='ok' for x in vv.values()),vv
  z[h]=dict(name=name,v20=vv);q[name]=props(b)
 for n,m in itertools.combinations(q,2):pairs[n+'|'+m]=posefit(q[n],q[m])
 return dict(bytes_by_source=digests,unique=z,registered_pairs=pairs)
if __name__=='__main__':print(json.dumps(run(),indent=2))

