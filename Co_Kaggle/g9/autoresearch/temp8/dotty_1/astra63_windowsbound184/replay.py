"""S13 n183 -> n184 southwest terminal packing. Shared east-price certificate."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def locate(f):
    name=str(f)
    return Path('submissions')/name if name=='submission_13.csv' else (here.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(f))
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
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

import resource



n=183
with locate('submission_13.csv').open() as f:
    source=[tuple(r[h] for h in ('x','y','angle')) for r in csv.DictReader(f) if r['n']==str(n)]
assert len(source)==n
rows=[tuple(map(rat,t)) for t in source]
p=[r[:2]for r in rows]

def center(k):
    a=[q[k]-H(q[2]) for q in rows]; b=[q[k]+H(q[2]) for q in rows]
    return (I(min(t.l for t in a),min(t.h for t in a))+
            I(max(t.l for t in b),max(t.h for t in b)))/2
x0,y0=center(0),center(1)
P=[(x-x0,y-y0,a)for x,y,a in rows]
Q=[(x+pt(7),y+pt(7),a)for x,y,a in P]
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



G=[7,8,9,10,11,111,112,113,114,118,141]

from decimal import Decimal
pair=[tuple(map(pt,t)) for t in [('2.586','4.35','0'),('3.821','4.925','-.3232640825322325')]]
source_nom=[(x-pt('.0000535'),y-pt('.0000535'),a)for x,y,a in Q]
S=[source_nom[i]for i in range(183) if i not in G]
def pad(q):
 r=pt('1.0000002'); u=pt('.000001')
 return [(x*r+u,y*r+u,t) for x,y,t in q]
def string(z):
 v=Decimal((z.h+z.l)//2)/K
 return str(v.quantize(Decimal('1e-17')))

linked=[tuple(map(pt,t)) for t in [('2.5001564106918375','4.74985','0'),('3.534433705421909','4.20015','0')]]
corners=[tuple(map(pt,t))for t in [('2.5001564106918375','3.7498500000000003','0'),('3.854235044314703','5.366803162240162','.3232640825322325')]]
roles=[7,9,11,112,118,141]

def experiment(name,terminals,restored,extra=()):
    assert len(set(restored))==len(restored) and set(restored)<=set(G)
    specs=S+terminals+[source_nom[i]for i in restored]+list(extra)
    audit_rows=[(string(x-7),string(y-7),string(t))for x,y,t in pad(specs)]
    # Displayed local rows are centered at zero. Restore the (7,7)
    # offset before comparing these decimal coordinates to our chart.
    a=[(rat(x)+7,rat(y)+7,rat(t))for x,y,t in audit_rows]
    ref=[Q[i]for i in range(183) if i not in G]+terminals
    err=max(abs(x-y).h for p,u in zip(ref,a)for x,y in zip(p,u))
    assert err<pt('.00006').l
    r=physical(audit_rows,'14')
    assert all(F(v['side'])<F('13.9999')for v in r['v20'].values())
    r.update(guard_error=err,restored_roles=restored,arm=name,
             terminals=[[string(t)for t in s]for s in terminals],
             extra=[[string(t)for t in s]for s in extra],
             audit_rows=hashlib.sha256(json.dumps(audit_rows,separators=(',',':')).encode()).hexdigest())
    print(name,r['n'],r['v20']['decimal']['side'],flush=True)
    return r
def positive():
    # Matched literal controls. Last two seats of stagger are the explicit
    # new contact events reported by aperture's independent construction.
    a=[
       experiment('source',[],G),
       experiment('pair_only',pair,[]),
       experiment('west',pair[:1],[7,9,11,112,113,114,118,141]),
       experiment('east',pair[1:],[7,8,9,10,11,112,118,141]),
       experiment('paid_both',pair,roles),
       experiment('stagger',linked,roles,corners)]
    # Swapping the two physically admissible half-choices generates
    # an actual clash in the middle, even before either rank bills.
    dp=distance(*pad([pair[0],linked[1]]))
    assert dp[1]<pt('-.0515').l
    # Independently useful old low and high posts collide with W/E.
    losses=[]
    for j,k in [(10,0),(114,1)]:
        v=distance(*pad([source_nom[j],pair[k]]))
        assert v[1]<0
        losses.append([j,k,v])
    return dict(arms=a,clash_decoy=dp,terminal_losses=losses)
def lmax(a,b):
    return I(max(a.l,b.l),max(a.h,b.h))
def stops():
    checks=[]
    for j,left,right in [(4,'.5','1.4'),(117,'1.4','2.46')]:
        x,y,a=Q[j]
        dx=lmax(abs(x-pt(left)),abs(x-pt(right)))+pt('.005')
        dy=lmax(abs(y-pt('4.35')),abs(y-pt('4.75')))+pt('.005')
        sq=dx*dx+dy*dy;assert sm(sq,1)
        checks.append(sq.h)
    assert 540**2+400**2<1000**2 and 759**2+650**2<1000**2
    return checks
def main():
    report=dict(pins=pins,unit=K,step_unit=M,seed=0,stochastic=False,
                W=14,n=183,goal=184,guard='.005',released=G,proof=stops(),
                controls=positive(),checks={})
    with tempfile.TemporaryDirectory()as d:
        exe=Path(d)/'win'
        subprocess.run(['g++','-O3','-std=c++17',str(here/'win.cpp'),'-o',str(exe)],check=True)
        tables=[table(q,G,5000,5000) for q in (Q,Q+pair)]
        def check(name,k,w,limits,ports=(),stairs=(0,0,0),pin=False):
            # k is the excluded count in the indicated region, apart from
            # any two compulsory ports. Each port adds one exact role.
            v,u=limits
            assert 500<=v<u<=13500
            force=int(bool(ports))
            assert not force or (len(ports)==8 and not pin)
            h,j,sign=stairs
            assert not sign or ((h-v)*1000%w==(j-v)*1000%w==2500000%w==0)
            spec=[v*1000,u*1000,3000000,h*1000,j*1000,sign,force]+[x*1000 for x in ports]
            text=f'{w} {k+2*force} '+tables[int(pin)]+' '.join(map(str,spec))+'\n'
            p=subprocess.run([exe],input=text,check=True,timeout=35,capture_output=True,text=True)
            data=p.stdout.split()
            assert len(data)==20,(name,data)
            ret={x:int(v)for x,v in zip(data[::2],data[1::2])}
            print(name,ret,flush=True)
            assert ret['unresolved']==0
            if force:assert ret['gw0']<ret['gw1']<ret['gw2']
            report['checks'][name]=dict(held=174 if pin else 172,excluded=k,pitch=w,
                    domain_milli=limits,stair_milli=stairs,ports_milli=ports,counts=ret)
        # Reproduce the prior staircase proof in this same replay.
        world=(500,13500); south=(500,4000); low=(500,4200); high=(5000,13500); corridor=(4200,5000)
        check('lower',6,50000,world,stairs=(4350,4200,-1))
        check('upper',7,50000,world,stairs=(4750,4200,1))
        check('east_obligation',7,50000,world,stairs=(4200,5000,1))
        check('corridor',3,25000,corridor)
        check('south_obligation',8,50000,(4000,13500))
        # Nonlocal coupling. In BOTH cases require one W and the SAME E.
        Wk=(2460,3000,4350,4750)
        for a,b in [(4200,4560),(4560,4600),(4600,4620)]:
            check(f'south_{a}_{b}',5,25000,south,Wk+(3219,13500,a,b))
        for a,b in [(4580,4600),(4600,5000)]:
            check(f'north_{a}_{b}',5,25000,high,Wk+(3219,13500,a,b))
        # Independent 174 guard: no new entrant in the corridor.
        check('pin_south',4,17500,low,pin=True)
        check('pin_north',4,25000,high,pin=True)
        # This pair stays inside [4.2,5], so both broad and pinned cases
        # use the same corridor count as before. Both spins unrestricted.
        B=(2511,2661,4275,4425,3746,3896,4850,5000)
        check('wide_south',5,25000,low,B)
        check('wide_north',5,50000,high,B)
        # Inverted E may slip under 4.2. Prohibit one *further* center
        # in the corridor, not either of the paid two.
        L=(2460,2540,4710,4790,3495,3575,4160,4240)
        check('inverted_south',5,50000,low,L)
        check('inverted_north',5,50000,high,L)
        check('inverted_corridor',1,50000,corridor,L)
    file=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    file.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    stats=[resource.getrusage(k)for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    print(sha(file),'CPU',sum(s.ru_stime+s.ru_utime for s in stats),'MaxRSS KiB',max(s.ru_maxrss for s in stats))
if __name__=='__main__':main()

