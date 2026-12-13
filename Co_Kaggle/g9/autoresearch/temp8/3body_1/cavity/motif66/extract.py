"""Export incidence and discrete topology from the admitted n37 ONLY; never emit poses/angles/lengths."""
import csv,json,hashlib,sys,itertools,math
from pathlib import Path
import numpy as np
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def need(k,m):
    if not k:raise ValueError(m)
def export(src):
    f=Path(src);need(hashlib.sha256(f.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source')
    with f.open()as z:
        h=z.readline();r=[]
        for l in z:
            if l.split(',',2)[1]=='37':r+=list(csv.DictReader([h,l]))
            if len(r)==37:break
    need(metric(37,r)[3]=='ok','not admitted')
    p=np.array([[float(a[k])for k in ('x','y')]for a in r]);an=np.array([float(a['angle']) for a in r]);axes=np.array([[(math.cos(t),math.sin(t)),(-math.sin(t),math.cos(t))]for t in an]);out={};banks={};trains={};groups=np.array(['bank'if abs(t)<1e-7 else 'mid'if abs(t-math.pi/4)<1e-6 else 'negative'if t<0 else'positive'for t in an]);rows={}
    bankids=np.where(groups=='bank')[0];remaining=set(bankids.tolist())
    while remaining:
        c={min(remaining)};fr=c.copy()
        while fr:
            nxt={j for j in remaining-c if any(np.linalg.norm(p[j]-p[i])<1.01 for i in fr)};c|=nxt;fr=nxt
        remaining-=c;ls=sorted(c);sx,sy=np.where(p[ls].mean(axis=0)<0,-1,1);code=('L'if sx<0 else'R')+('B'if sy<0 else'T');xx,yy=p[ls,0]*(-sx),p[ls,1]*(-sy)
        ds=[(j,int(round(x-min(xx))),int(round(y-min(yy))))for j,x,y in zip(ls,xx,yy)];banks[code]=ds
    for g in ('negative','mid','positive'):
        idx=np.where(groups==g)[0];t=an[idx[0]];a=abs(t);c,s=math.cos(a),math.sin(a);u=np.array([c,-s]if g=='negative'else[s,-c]);v=np.array([-u[1],u[0]]);norm=p[idx]@v
        rr=[int(round(x-min(norm)))for x in norm];trains[g]=[sorted([int(i)for i,j in zip(idx,rr)if j==k],key=lambda i:p[i]@u) for k in sorted(set(rr))]
    cont=[]
    for i,j in itertools.combinations(range(37),2):
        if groups[i]==groups[j]=='bank':continue
        ee=np.concatenate((axes[i],axes[j]));proj=ee@(p[j]-p[i]);h=np.sum(abs(ee@ee.T),axis=1)/2;dd=abs(proj)-h
        if max(dd)>2e-7:continue
        k=next(k for k in range(4)if dd[k]>=max(dd)-1e-10)
        cont.append([i,j,k,1 if proj[k]>0 else-1])
    need(sorted(len(v)for v in banks.values())==[3,3,6,10]and [len(q)for q in trains['negative']]==[3,3]and [len(q)for q in trains['positive']]==[3,3]and [len(q)for q in trains['mid']]==[3],'motif membership')
    return dict(n=37,bank_rank_sites=banks,train_rank_ids=trains,signed_incidence=cont)
if __name__=='__main__':print(json.dumps(export(sys.argv[1]),indent=2,sort_keys=True))

