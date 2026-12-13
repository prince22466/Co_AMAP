"""n265: independent birth gate. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib,resource,time

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_birthbound265/cert.json':'d5ced18da33c0092f43e84c176dd141c6c47758d002e8804c6ff16e7ac5f507e',
    'dotty_1/astra63_birthbound265/verify.cpp':'99e405664fe11d1c8af67dd678b43bb2a94c8536b7f1f0ef7cd56055d32fbfd7',
    'dotty_1/astra63_birth265/raised/assembly_263_16.77700.csv':'93c3b7f7591d6f5ed1fa4659cbedff7886b439cb4532180dfcd6330c81bf1fa9',
    'dotty_1/astra63_birth265/small/assembly_262_16.77700.csv':'f9c3e54f341da5a3d5467717daccc8d91f175295f60ea00be6aed869f843a44c',
    'dotty_1/astra63_birth265/source/assembly_264_16.77218.csv':'87cffc6ac196b33d64832b30f021ec769c2db57487499672c17c7312c1d17985',
    'dotty_1/astra63_birth265/steep/assembly_262_16.77700.csv':'c6b62ce46b4dc48fd93a7d05f90b047c5408cbb03be264b1deb48de4e0a091c6',
    'dotty_1/astra63_birth265/unchanged/assembly_264_16.77700.csv':'adfd320296b0c556303091e9179b0efe4de0d6cd2de11b93f3f556fb6d8f196b',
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
    wall=min((pt(w)/2-H(a)-abs(t-pt(w)/2)).l for x,y,a in A for t in [x,y])
    assert min(gap,wall)>0,(gap,wall)
    v=audit(rows)
    assert all(r['side'] and r['why']=='ok' and F(r['side'])<F(w) for r in v.values())
    return dict(n=n,pairs=n*(n-1)//2,wall_min=wall,gap_min=gap,v20=v)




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


with open('submissions/submission_13.csv')as f:
    source=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)if r['n']=='264']
assert len(source)==264
C=pt('16.776993')
L=pt('16.772168302260265')
offset=(C-L)/2
def fold(t):
    assert not sm(t,0) and sm(t,pi2)
    return t-pi2 if big(t,pi2/2) else t
Q=[(rat(x)+offset,rat(y)+offset,fold(rat(t))) for x,y,t in source]
replaced=[114,105,104,109,110,115,116]
new=[(Q[111][0]-8+i,Q[114 if i else 175][1],pt(0)) for i in range(8)]
free=[175,97,5,16,23,15,31,166,77,82]
baseline=[q for i,q in enumerate(Q)if i not in replaced+free]
assert len(baseline)==247

small=tuple(map(pt,['5.245811','8.551637','-.059333']))
steep=tuple(map(pt,['5.108342','8.568477','-.443749']))
def press(width,K0=1024):
    dw=pt(width)
    def low(oa,dx,free):
        oa=oa+I(-dw.h,dw.h)
        x=abs(oa-free)
        assert sm(x,'1')
        nearest=I(max(0,min(x.l,(pi2-x).l)))
        R=pt('.5')+H(nearest)
        best=10*K
        for a,b in (cs(oa),cs(free)):
            for u,v in [(a,b),(-a,-b),(-b,a),(b,-a)]:
                if v.h<=0:continue
                q=R-u*dx
                assert big(q,0)
                best=min(best,(q/I(v.h)).l)
        assert best!=10*K
        return I(best)
    best=10*K
    for i in range(-K0//2,K0//2):
        F=I((pi2*i/K0).l,(pi2*(i+1)/K0).h)
        for x in [pt('4.70'),pt('5.30')]:
            dx=x-small[0]+I(-dw.h,dw.h)
            ex=Q[32][0]-x+I(-dw.h,dw.h)
            delta=low(small[2],dx,F)+low(Q[32][2],ex,F)-(Q[32][1]-small[1]+2*dw)
            best=min(best,delta.l)
    return best


def price():
    # Coordinates are anchored at the lower-left of the test box.
    cert=json.loads((here/'cert.json').read_text())
    P={tuple(p)for p in cert['points']}
    D=cert['private'];assert len(P)==258 and D==[5,9,26,47,79,102]
    d=pt('.9999');k=pt('.0001')
    T=[d*(j//3)+pt(['.78','.889','.998'][j%3])for j in range(48)]
    assert big(T[0],0) and sm(T[2],d) and big(T[-3],pt('16.777')-d) and sm(T[-1],'16.777')
    assert all(big(b,a) for a,b in zip(T,T[1:]))
    assert all((b-a).h==d.l for a,b in zip(T,T[3:]))
    assert sm(d*(1+k),1)
    blocks=[]
    for i in range(46):
        for j in range(46):
            blocks.append(sum((i+x,j+y)in P for x in range(3)for y in range(3)))
    assert min(blocks)>=1
    registry={}
    for i,(qx,qy,t) in enumerate(Q):
        if sm(abs(t),k):continue
        assert big(abs(t),'.002')
        c,s=cs(t);x=qx-offset;y=qy-offset
        hits=[]
        for a,b in sorted(P):
            u=T[a]-x;v=T[b]-y
            radius=I(max(abs(c*u+s*v).h,abs(c*v-s*u).h))
            if sm((radius+pt('.03')*(abs(c)+abs(s)))*pt('1.01'),'.5'):hits.append((a,b))
        assert i in D or hits
        registry[i]=hits
    assert len(registry)==78 and set(D)<=set(registry)
    # A guest can avoid *all* candidate marks (even unpriced ones).
    # Its actual source conflicts show why this is not a physical birth test.
    h=pt('1.38895')
    guest=(h,h,pi2/2)
    assert big(2*I(min(abs(t-h).l for t in T)),H(pi2/2))
    hits=[i for i,q in enumerate(Q) if distance(q,guest)[1]<0]
    assert hits
    return dict(blocks=len(blocks),points=len(P),private=D,guaranteed=registry,
                decoy_hits=hits,inclass_cap=len(P)+len(D))

def checks(exe):
    def run(raw,l,r,z,t):
        assert 0<z<=55000 and 500000<=l<r<=16277000 and t>=0
        q=subprocess.run([exe],input=f'{z} {t} '+raw+f'{l} {r}\n',
                         text=True,capture_output=True,check=True)
        a=q.stdout.split()
        ans={k:int(v)for k,v in zip(a[::2],a[1::2])}
        if t:assert not ans['unresolved']
        return dict(x0=l,x1=r,pitch=z,excluded=t,**ans)
    def audit_host(G,d,L,R):
        raw=table(G,[],d,d)
        res=[run(raw,*p)for p in L]
        return dict(retained=len(G),guard=d,checks=res,cap=R)
    h=baseline+new[1:]
    out={}
    out['free17']=audit_host(baseline,10000,[(500000,7400000,50000,10),
        (7400000,8300000,20000,0),(8300000,16277000,45000,8)],264)
    b=out['free17']['checks'][1]
    assert (b['hi']-b['lo'])**2+(b['top']-b['bot'])**2<M**2
    out['old7']=audit_host(baseline+[Q[j] for j in replaced],5000,
        [(500000,8000000,50000,8),(8000000,16277000,30000,4)],264)
    out['new7']=audit_host(h,5000,[(500000,8000000,50000,8),(8000000,16277000,15000,3)],263)
    out['new7_plus']=audit_host(h,20000,[(500000,8000000,50000,8),(8000000,16277000,15000,4)],264)
    # Both hinge cases also inherit the TIGHT new7 right cap of two.
    out['steep']=audit_host(h+[steep],5000,[(500000,8000000,40000,6)],262)
    out['small']=audit_host(h+[small],4000,
        [(500000,4700000,40000,6),(4700000,8000000,20000,0)],262)
    b=out['small']['checks'][1]
    assert 4700000<=b['lo']<=b['hi']<=5300000
    assert big(pt(F(b['bot'],M)),small[1]+pt('.004'))
    assert sm(pt(F(b['top'],M)),Q[32][1]-pt('.004'))
    margin=press('.004')
    assert margin>0
    out['small']['throat_deficit']=margin
    return out

def calibration():
    out={}
    for name in ['source','unchanged','raised','small','steep']:
        path=next(p for p in pins if 'astra63_birth265/'+name+'/' in p)
        with open(locate(path))as f:
            rows=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)]
        H=[tuple(map(rat,t))for t in rows]
        assert all(sm(abs(q[2]),'.8') for q in H)
        stat=physical(rows,'16.777')
        if name=='source':G=[(x-offset,y-offset,a)for x,y,a in Q]
        elif name=='unchanged':G=baseline+[Q[i]for i in replaced]
        else:G=baseline+[dict(small=small,steep=steep,raised=new[0])[name]]+new[1:]
        err=max(abs(a-b).h for p,q in zip(H,G) for a,b in zip(p,q))
        assert err<10**19 and len(H)>=len(G),(name,err/K)
        stat.update(max_anchor_error=err,anchors=len(G))
        if name!='source':
            assert all(sm(x,'8')or big(x,'8') for x,y,a in H[len(G):])
            left=sum(sm(x,'8') for x,y,a in H[len(G):])
            stat['return']=[left,len(H)-len(G)-left]
            assert stat['return']==dict(unchanged=[7,3],raised=[6,2],small=[5,2],steep=[5,2])[name]
            assert all(sm(x,'7.4')or big(x,'7.4')for x,y,a in H[247:])
            assert all(sm(x,'8.3')or big(x,'8.3')for x,y,a in H[247:])
            left=sum(sm(x,'7.4')for x,y,a in H[247:])
            right=sum(big(x,'8.3')for x,y,a in H[247:])
            stat['free17_returns']=[left,len(H)-247-left-right,right]
            if name=='unchanged':assert stat['free17_returns']==[9,1,7]
        out[name]=stat
        print(name,len(H),stat['v20']['decimal']['side'],stat.get('free17_returns'),flush=True)
    return out

def main():
    report=dict(pins=pins,seed=0,stochastic=False,scale=K,shelf_removed=replaced,bank_debt=free)
    report['price']=price()
    print('Price cap',report['price']['inclass_cap'],'decoy collisions',report['price']['decoy_hits'])
    with tempfile.TemporaryDirectory(dir=here)as d:
        e=Path(d)/'verify'
        subprocess.run(['g++','-std=c++17','-O3','-fsanitize=signed-integer-overflow','-fno-sanitize-recover=all',
                        str(here/'verify.cpp'),'-o',e],check=True)
        report['chambers']=checks(e)
        print(report['chambers'],flush=True)
    report['calibration']=calibration()
    p=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    p.write_text(json.dumps(report,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n')
    c=resource.getrusage(-1)
    print(sha(p),'CPU seconds',time.process_time()+c.ru_utime+c.ru_stime,
          'peak KiB',max(resource.getrusage(0).ru_maxrss,c.ru_maxrss))

if __name__=='__main__':main()

