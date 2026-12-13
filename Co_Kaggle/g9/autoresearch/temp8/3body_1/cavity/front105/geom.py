"""Rational infinite front geometry, discrete rank source loading, literal reviewer."""
import os,itertools,csv,io,sys,json,math,hashlib,time,tempfile,shutil,subprocess
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import mpmath as mp
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
ROOT=Path(__file__).resolve().parent
iv=mp.iv;iv.dps=55;I=iv.mpf;W=F(1071,100);pad=F(100000001,100000000);c=F(12,13);s=F(5,13);g=F(1,13);V=F(29,26);h=(c+s)/2;F0=h*(c-s)
def need(p,m):
    if not p:raise ValueError(m)
def ivf(x):return I(x.numerator)/x.denominator
def source(src):
    src=Path(src);need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source')
    with src.open()as f:
        hdr=f.readline();rr=[]
        for l in f:
            if l.split(',',2)[1]=='104':rr+=list(csv.DictReader([hdr,l]))
            if len(rr)==104:break
    need([int(q['square_id'])for q in rr]==list(range(104)),'IDs')
    ex=[(F(q['x'])+W/2,W/2-F(q['y']))for q in rr[:45]]
    off=min(q[0]for q in ex);keys=[(round(x-off),round(y-off))for x,y in ex]
    need(set(keys)=={(i,j)for i in range(9)for j in range(9-i)}and all(F(q['angle'])==0 for q in rr[:45]),'wrong bank');return rr
def routes(rr,walls=True):
    b=io.StringIO();ww=csv.DictWriter(b,fieldnames=('id','n','square_id','x','y','angle'));ww.writeheader();ww.writerows(rr);txt=b.getvalue();out={}
    for k,opt in [('raw',None),('round_trip','round_trip'),('default',None)]:
        row=rr if k=='raw'else list(csv.DictReader(io.StringIO(pd.read_csv(io.StringIO(txt),float_precision=opt).to_csv(index=False))))
        _,_,side,msg=metric(len(row),row);need(msg=='ok','metric '+msg);P=[(I(str(r['x'])),I(str(r['y'])),iv.cos(I(str(r['angle']))),iv.sin(I(str(r['angle']))))for r in row]
        wall=min((ivf(W/2)-max(abs(x),abs(y))-(abs(a)+abs(b))/2).a for x,y,a,b in P)if walls else I(1)
        need(wall>0,'wall');ming=None
        for i,j in itertools.combinations(range(len(row)),2):
            x,y,a,b=P[i];X,Y,A,B=P[j];z=max((abs((x-X)*u+(y-Y)*v)-(abs(a*u+b*v)+abs(-b*u+a*v)+abs(A*u+B*v)+abs(-B*u+A*v))/2).a for u,v in ((a,b),(-b,a),(A,B),(-B,A)))
            if z<0:
                u,v=row[i],row[j];ok=F(u['angle'])==F(v['angle'])==0 and max(abs(F(u['x'])-F(v['x'])),abs(F(u['y'])-F(v['y'])))>=1;need(ok,'literal pair '+str((i,j,float(z))));z=I(0)
            ming=z if ming is None else min(z,ming)
        out[k]=dict(side=side,smallest_SAT_lower=float(ming),wall_margin_lower=(float(wall)if walls else None))
    return out,txt
def relabel(rr):
    return [dict(id=i,n=len(rr),square_id=i,x=q['x'],y=q['y'],angle=q['angle'])for i,q in enumerate(rr)]
def control(src,quad):
    quad=Path(quad).resolve();rr=source(src);actual,_=routes(rr);fixed,_=routes(relabel(rr[45:]));old=json.loads((quad/'exact.json').read_text())
    # Reuse the independently certified prior control. The original validator writes inside a temporary copy only.
    with tempfile.TemporaryDirectory()as tm:
        d=Path(tm)
        for f in ['exact.json','mixed.csv','slanted.csv','upright.csv','mixed_rational.json','upright_rational.json','slanted_rational.json']:shutil.copy(quad/f,d)
        cmd=[sys.executable,str(quad/'check.py'),str(d)];result=subprocess.run(cmd,capture_output=True,text=True);need(result.returncode==0,result.stderr)
        ctl=json.loads((d/'checks.json').read_text());need(ctl==json.loads((quad/'checks.json').read_text()),'inherited control')
    need([a['upper']for a in ctl['upper']]==[47,48]and ctl['witness']['mixed']['count']==49,'lost true advantage')
    return dict(S13_n104=actual,untouched_59=fixed,bank_original_ids=list(range(45)),quad_rational_control=dict(mixed=49,upright_max=47,inclined_max=48,checks_sha=hashlib.sha256((quad/'checks.json').read_bytes()).hexdigest()),orientation='local (world +x,world -y) rooted at northwest box corner')
def loc(i,j,d,arm):
    k=j+d+1
    if arm=='inclined' or(arm=='mixed'and i<k):return (pad*(h+c*j+g*i),pad*(h+s*j+V*i),1)
    if arm=='upright':return (pad*(j+F(1,2)),pad*(i+F(1,2)),0)
    x=j+F(1,2);y=(F0+k-F(1,2)+h+s*x)/c+(i-k)
    return (pad*x,pad*y,0)
def sites(arm):
    pts=[];index={};terms=[];xmin,xmax=F(-1,2),F(1,2);ymin,ymax=F(-8),F(8)
    for j in range(-32,33):
        for d in (range(3)if arm=='mixed'else[0]):
            for i in range(-32,33):
                p=loc(i,j,d,arm);x,y,z=p;hh=h if z else F(1,2)
                if x+xmax<hh or x+xmin>W-hh or y+ymax<hh or y+ymin>W-hh:continue
                if p not in index:index[p]=len(pts);pts.append(p)
                terms.append((j,d,i,index[p]))
    return pts,terms
if __name__=='__main__':print(json.dumps(control(sys.argv[1],sys.argv[2]),indent=2))

