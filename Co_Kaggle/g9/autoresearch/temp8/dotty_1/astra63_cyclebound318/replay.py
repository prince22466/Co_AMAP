"""n318: local occupancy and cycle closure proof. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib
from math import isqrt
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from interval318 import K,cs,rat,pt,F,H,sm,I
from theorem import check,S
assert __debug__
def locate(f):
    if str(f).startswith('dotty_1/'):return here.parent/str(f).removeprefix('dotty_1/')
    return Path(f)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'dotty_1/astra63_cycle318/closed/assembly_286_17.99200.csv':'ac94974e32e031310de7a2cc31ae04acc6e3d8ca1702bfa84ecbc9f1c2bd1249',
    'dotty_1/astra63_cycle318/broken/assembly_277_17.99200.csv':'89244d1f9ebad37d2beedb9a925694b112adea4405e3719f7eef2c25d256970a',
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


gate='17.992'
def physical(rows):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
    assert all(sm(abs(a),'.8')for x,y,a in data)
    W=pt(gate);wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        h=H(a)
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for e in data[:i]: gap=min(gap,distance((x,y,a),e)[0])
    assert min(wall,gap)>K//10**7,(wall,gap)
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F(gate)for v in routes.values())
    signs=[sum(F(a)<0 for x,y,a in rows),sum(F(a)>0 for x,y,a in rows)]
    return dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,negative_positive=signs,upright=n-sum(signs))





def rot(x,y,k):
    for _ in range(k):x,y=-y,x
    return x,y

def nominal(rows,E):
    # Recover exact 1/32 coordinates in the oblique frame and exact world
    # coordinates of the flush ranks. Rounding only proposes a witness:
    # below we verify it independently with rational and interval tests.
    z=isqrt(82*K*K);R=I(z,z+1)
    C=F('17.991992')
    half=rat(C/2)
    ring=[rot(F(j)-F('7.5')-E,F(S[j]-17,2),k)for k in range(4)for j in range(16)]
    ledge=[rot(x,(1-C)/2,k)for k in range(4)for x in [F(-6)]+[F(j)-F('4.25')for j in range(8)]]
    grain=[];drift=0
    for j,row in enumerate(rows):
        x,y,a=map(rat,row)
        X=(x-pt('.000001'))/pt('1.0000002')-half
        Y=(y-pt('.000001'))/pt('1.0000002')-half
        if j>=len(rows)-36:
            assert a.l==a.h==0
            P,Q=map(rat,ledge[j-len(rows)])
        else:
            c,s=cs(a)
            assert sm(abs(c-9/R),'.000000000001') and sm(abs(s+1/R),'.000000000001')
            u,v=(9*X-Y)/R,(X+9*Y)/R
            u,v=(F(round(F(t.l+t.h,2*K)*32),32)for t in (u,v))
            if j<64:assert (u,v)==ring[j]
            else:assert max(abs(u),abs(v))<=F('7.5')
            grain.append((u,v))
            P,Q=rat(9*u+v)/R,rat(9*v-u)/R
        assert sm(abs(P-X),'.000000000001') and sm(abs(Q-Y),'.000000000001')
        drift=max(drift,abs(x-half-P).h,abs(y-half-Q).h)
    assert drift<K//200000
    for i,(u,v)in enumerate(grain):
        need=max(abs(9*u+v),abs(9*v-u))+5
        assert need*need<=82*(C/2)**2
        for a,b in grain[:i]:assert max(abs(u-a),abs(v-b))>=1
    for i,(x,y)in enumerate(ledge):
        assert max(abs(x),abs(y))<=(C-1)/2
        for a,b in ledge[:i]:assert max(abs(x-a),abs(y-b))>=1
        for u,v in grain:
            planes=[abs(rat(x)*R-rat(9*u+v)),abs(rat(y)*R-rat(9*v-u)),
                abs(rat(9*x-y)-rat(u)*R),abs(rat(x+9*y)-rat(v)*R)]
            assert max(t.l for t in planes)>=(5+R/2).h
    return dict(oblique=len(grain),ring=len(ring),interior=len(grain)-64,
                exterior=len(ledge),max_padded_coordinate_error=drift,scale=K,nominal_side=str(float(C)))

result=dict(pins=pins,gate=gate,theorem=check())
for name,E in [('closed',F(0)),('broken',F(1,32))]:
    f=next(k for k in pins if '/'+name+'/' in k)
    with locate(f).open()as csvfile:
        rows=[tuple(p[h]for h in ('x','y','angle'))for p in csv.DictReader(csvfile)]
    assert len(rows)==(286 if name=='closed'else 277)
    result[name]=dict(physical=physical(rows),exact_nominal=nominal(rows,E))
    print(name,result[name],flush=True)
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

