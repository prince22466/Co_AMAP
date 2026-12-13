"""n53 split rail. Rigorous chart and physical checks. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from rail import K,cs,rat,pt,F,H,sm,I,big,pi2,certificate
from decimal import Decimal
assert __debug__
def locate(f):
    if f=='submission_13.csv':return next(p for p in (Path(f),Path('submissions')/f) if p.is_file())
    if str(f).startswith('dotty_1/'):return here.parent/str(f).removeprefix('dotty_1/')
    return Path(f)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
    'dotty_1/astra63_rail53/intact/assembly_52_7.81788.csv':'332c5af753c87541fa8bd71faa00ecbeb2a810239465493672fd3465c9458e04',
    'dotty_1/astra63_rail53/linked/assembly_50_7.81788.csv':'7688ef2111df96563b8429dda9ed235d5ce97f0daf9f40c9182ad2cc32f53eaf',
    'dotty_1/astra63_rail53/crossover/assembly_51_7.81909.csv':'747da9889237e863e454740bada7b2f438df886ae126888845f793453ce692f3',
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


gate='7.817875655532302'
def physical(rows,width):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
    assert all(sm(abs(a),'1.1')for x,y,a in data)
    W=pt(width);wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        h=H(a)
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for e in data[:i]: gap=min(gap,distance((x,y,a),e)[0])
    assert min(wall,gap)>K//10**7,(wall,gap)
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F(width)for v in routes.values())
    signs=[sum(F(a)<0 for x,y,a in rows),sum(F(a)>0 for x,y,a in rows)]
    return dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,negative_positive=signs,upright=n-sum(signs))






def reference(name):
    with locate(next(f for f in pins if '/'+name+'/' in f)).open()as f:
        return [tuple(row[k]for k in ('x','y','angle'))for row in csv.DictReader(f)]

def rails(mode):
    rows=reference('intact')
    with locate('submission_13.csv').open()as f:
        Q=[tuple(rat(t[h])for h in ('x','y','angle'))for t in csv.DictReader(f)if t['n']=='52']
    assert len(Q)==len(rows)==52
    assert all(a.l==a.h==0 for x,y,a in Q[:44])
    assert all(sm(abs(a-pi2/2),'1e-14')for x,y,a in Q[44:])
    assert all(F(a)==0 for x,y,a in rows[8:])
    # Rebuild both triangular banks from the opposite donor corners.
    # Shift the entire lower and upper blocks in opposite directions.
    if mode=='stagger':
        C=Decimal('7.81787')
        def pad(x):return str(Decimal('.000001')+Decimal('1.0000002')*x)
        P=Decimal('.5')
        tail=[(C-P-i,P+j)for i in range(6)for j in range(6-i)]
        tail += [(C-x,C-y)for x,y in tail]+[(P,P),(C-P,C-P)]
        rows=rows[:8]+[(pad(x),pad(y),'0')for x,y in tail]
        for i in range(8):
            x,y,a=rows[i]
            s=-1 if i<4 else 1
            rows[i]=str(Decimal(x)+s*Decimal('.055')),str(Decimal(y)-s*Decimal('.015')),a
    data=physical(rows,gate)
    e=cs(pi2/2)[0]
    for i in range(8):
        s=-1 if i<4 else 1
        d=pt('.055')*s if mode=='stagger' else pt(0)
        f=pt('-.015')*s if mode=='stagger' else pt(0)
        Z=e*(pt('3.5')-(i%4))*s
        x,y,a=rows[i]
        j=51-i if i<4 else 40+i
        assert sm(abs(Q[j][0]-Z),'1e-13') and sm(abs(Q[j][1]-Z),'1e-13')
        assert sm(abs(rat(x)-pt('7.81787')/2-Z-d),'.000004')
        assert sm(abs(rat(y)-pt('7.81787')/2-Z-f),'.000004')
        assert sm(abs(rat(a)-pi2/2),'.000004')
    if mode=='stagger':data['new_rows']=rows
    return data

def bridge(name):
    rows=reference(name)
    matched=name=='linked'
    assert len(rows)==(50 if matched else 51)
    assert sum(F(a)!=0 for x,y,a in rows[9:])==int(matched)
    angle=rat(rows[0][2]);c,s=cs(angle)
    assert big(angle,pi2/2)and sm(angle,pi2/2+pt('.315'))
    data=physical(rows,gate if matched else '7.823')
    # Place the actual wall box centrally in the larger 7.823 test box.
    center=rat(data['v20']['decimal']['side'])/2+pt('.000001')
    for x,y,a in rows:
        assert sm(abs(rat(x)-center)+H(rat(a)),'3.9115')
        assert sm(abs(rat(y)-center)+H(rat(a)),'3.9115')
    error=0
    for i,(x,y,a)in enumerate(rows[:9]):
        sign=-1 if i<4 else (1 if i<8 else 0)
        shift=pt('.4')+(i%4)
        X=center+sign*(s+c*shift)
        Y=center+sign*(-c+s*shift)
        error=max(error,abs(rat(x)-X).h,abs(rat(y)-Y).h,abs(rat(a)-angle).h)
    assert error<pt('.005').l
    data['lambda']='.4';data['max_error']=error
    return data
res=dict(pins=pins,gate=gate,certificate=certificate(),physical={
    'intact':rails('intact'),'stagger':rails('stagger'),
    'linked':bridge('linked'),'crossover':bridge('crossover')})
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(res,sort_keys=True,indent=2)+'\n')
print(sha(out))
