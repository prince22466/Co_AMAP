"""n211 to n212. Strict any <15: independent return certificates."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):
    name=str(f)
    p=Path('submissions')/name if name=='submission_13.csv' else (here.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(f))
    return hashlib.sha256(p.read_bytes()).hexdigest()
dual='dotty_1/astra63_birth212/dual_11/assembly_209_14.99900.csv'
pins={
    dual:'b08dd64973ebab4ba15d5abb5269685670ccc3aaabdde0ba6f62f5f9783fba0c',
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

}
assert all(sha(k)==v for k,v in pins.items())
from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert

def distance(A,B):
    x,y,a=A;u,v,b=B
    c,s=cs(a);e,f=cs(b);X=x-u;Y=y-v
    P=[abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e)]
    R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    return max(a.l for a in P)-R.h,max(a.h for a in P)-R.l

def physical(rows,w):
    n=len(rows)
    A=[tuple(map(rat,t))for t in rows]
    gap=10*K
    for i,t in enumerate(A):
        for j in range(i):gap=min(gap,distance(t,A[j])[0])
    wall=min((pt(w)/2-H(a)-abs(t)).l for x,y,a in A for t in [x,y])
    assert min(gap,wall)>0,(gap,wall)
    v=audit(rows)
    assert all(r['side'] and r['why']=='ok' and F(r['side'])<F(w) for r in v.values())
    return dict(n=n,pairs=n*(n-1)//2,wall_min=wall,gap_min=gap,v20=v)

import resource,time



n=211
with open('submissions/submission_13.csv') as f:
    source=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
assert len(source)==n
rows=[tuple(map(rat,t)) for t in source]
p=[r[:2]for r in rows]

def center(k):
 return (I(min((q[k]-H(q[2])).l for q in rows))+I(max((q[k]+H(q[2])).h for q in rows)))/2
x0,y0=center(0),center(1)
P=[(x-x0,y-y0,a)for x,y,a in rows]
Q=[(x+pt('7.5'),y+pt('7.5'),a)for x,y,a in P]
A=[11,12,136,174,178,104,106,108,187]
B=[140,141,172,175,163,105,107,185,162]
import subprocess,tempfile

M=10**6
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K
    return x
def floor(z):return z.l*M//K
def normal(t):
    c,s=cs(t)
    return rnd(c),rnd(s)

def table(Q,paid,guard,turn):
    n=64
    ids=[j for j in range(len(Q))if j not in paid]
    angles=[pi2*k/n for k in range(-n//2,n//2)]
    radfree=pi2/(2*n)
    assert sm(radfree,'.012272')
    def r(a,d):
        z=abs(a)
        if z.h>pi2.l//2:z=abs(pi2-z)
        assert z.h<=pi2.h//2+100
        return pt('.5')+H(I(max(0,(z-d).l)))
    dr=rat(F(turn,M))
    out=[f'{n} {len(ids)}']
    for a in angles:
        out.append('%d %d %d'%(*normal(a),floor(H(a))-13000))
    out.append(' '.join(str(floor(r(pi2*k/n,2*radfree))-48) for k in range(n//2+1)))
    for j in ids:
        x,y,t=Q[j]
        assert sm(abs(t),'.8') and sm(max((abs(x),abs(y)),key=lambda z:z.h),'17')
        out.append('%d %d %d %d %d %d'%(rnd(x),rnd(y),*normal(t),guard,turn))
        out.append(' '.join('%d %d'%(floor(r(t-a,dr+radfree))-48,floor(r(t-a,dr+radfree))-48) for a in angles))
    return '\n'.join(out)+'\n'



Z=Q[:]
for i in range(4):Z[7+i]=Q[7+i][0],Q[138][1]-2+i,pt(0)
J=Z[:]
J[11]=Q[4][0]+1,Q[138][1]+2,pt(0)
J[187]=Q[103][0]-1,Q[103][1],pt(0)
def parse(s):
    v=s.split()
    assert len(v)%2==0
    return dict((k,int(t))for k,t in zip(v[::2],v[1::2]))
def result(exe,raw):
    return subprocess.run([exe],input=raw,check=True,text=True,capture_output=True,timeout=60).stdout.splitlines()
def hall(exe):
    w='20000 10000 10000 5\n'
    w+=''.join('%d %d %d %d\n'%(rnd(x),rnd(y),*normal(a))for x,y,a in Q)
    w+='20000 1 '+table(Q,[],10000,10000)
    lines=result(exe,w); assert len(lines)==7,lines[-10:]
    data=[parse(r)for r in lines]
    assert data[0]['cell']==490000 and [d['k']for d in data[2:]]==[1,2,3,4,5]
    assert not any(d['unresolved3']for d in data[2:])
    return dict(details=data,guard=10000,minimum_departures=6,
                connected_masks=sum(d['all']for d in data[2:]),
                saturated_extensions=sum(d['extensions']for d in data[2:]))
def frontier(exe):
    ans={}
    for name,pins0,step,d,upper,cap in [
        ('free',[],35000,10000,14500000,18),
        ('S',[11],35000,5000,14500000,16),
        ('T',[187],35000,5000,14500000,17),
        ('ST',[11,187],35000,5000,14500000,15),
        ('ST_rungs_lower',[11,187,104,105],45000,1600,10500000,8)]:
        released=[i for i in A+B if i not in pins0]
        msg=f'{step} 19 '+table(J,released,d,d)+f'500000 {upper}\n'
        r=parse(result(exe,msg)[0]);assert r['cap']==cap
        ans[name]=dict(**r,degree=len(released),pitch=step,guard=d,upper_y=upper,
                       free=released,fixed_additional=pins0)
    return ans
def control():
    cases={}
    for name,p in [('source',Q),('reset',Z)]:
        def fmt(x):return repr(float(F((x-pt('7.5')).l,K))*1.0000002)
        r=[(fmt(x),fmt(y),a) for (x,y,t),(_,_,a) in zip(p,source)]
        ctl=physical(r,'15')
        ctl['pose_hash']=hashlib.sha256(json.dumps(r,separators=(',',':')).encode()).hexdigest()
        cases[name]=ctl
    with open(here.parent/str(dual).removeprefix('dotty_1/')) as f:
        r=[tuple(t[k]for k in ('x','y','angle'))for t in csv.DictReader(f)]
    assert len(r)==209
    # Change origin exactly by -7.5, don't modify the relative coordinates.
    def shift(v):
        import decimal
        return str(decimal.Decimal(v)-decimal.Decimal('7.5'))
    rr=[(shift(x),shift(y),t)for x,y,t in r]
    ctl=physical(rr,'15')
    live=list(enumerate(i for i in range(n)if i not in A+B))
    live+=[(193,11),(208,187),(203,104),(202,105)]
    Y=[tuple(map(rat,t))for t in r]
    # Compare against an origin anchored by bottom-left donor bounds and workbox,
    # including the exact 0.0005035 shift from 15 to 14.998993.
    err=max(abs(y-q+(pt('.0005035') if k<2 else 0)).h for j,i in live
            for k,(y,q) in enumerate(zip(Y[j],J[i])))
    assert err<pt('.000005').l
    yleft=[Y[j][1]for j in range(len(r))if not any(j==l for l,i in live)]
    assert len(live)==197 and len(yleft)==12
    low=sum(sm(v,'10.5')for v in yleft);high=sum(big(v,'10.5')for v in yleft)
    assert (low,high)==(8,4)
    ctl.update(lower=low,upper=high,held_error=err,held=len(live))
    cases['saturated_ST_rungs']=ctl
    return cases
def main():
    rp=dict(pins=pins,unit=K,microunits=M,seed=0,stochastic=False,
            body=211,goal=212,side=15,rank1=A,rank2=B,
            footprints=[(rnd(x),rnd(y))for x,y,t in Q],
            centered_shift=[[q.l,q.h]for q in (x0,y0)])
    with tempfile.TemporaryDirectory()as d:
        for name in ['hall','dp']:
            subprocess.run(['g++','-std=c++17','-O3','-march=native',str(here/(name+'.cpp')),
                            '-o',str(Path(d)/name)],check=True)
        rp['all_host']=hall(Path(d)/'hall');print(rp['all_host'],flush=True)
        rp['rank']=frontier(Path(d)/'dp');print(rp['rank'],flush=True)
    rp['checks']=control()
    path=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    path.write_text(json.dumps(rp,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    stats=[resource.getrusage(k)for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    print(sha(path),'CPU',sum(s.ru_utime+s.ru_stime for s in stats),'peak process KiB',max(s.ru_maxrss for s in stats))
if __name__=='__main__':main()

