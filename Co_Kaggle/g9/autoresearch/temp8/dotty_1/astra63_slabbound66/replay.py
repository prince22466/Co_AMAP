"""n66: two-slab nominal controls, individual drift and capacity. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib
from math import isqrt
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from theorem import K,cs,rat,pt,F,H,sm,I,block,certificate,angleframe,pi2
assert __debug__
def locate(f):
    if str(f).startswith('dotty_1/'):return here.parent/str(f).removeprefix('dotty_1/')
    return Path(f)
def sha(f):return hashlib.sha256(locate(f).read_bytes()).hexdigest()
pins={
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'dotty_1/astra63_slabs66/straight_axial/assembly_65_8.65185.csv':'0d59846e0ebc9f26e391b2205c85eacd0053a794adb2280597750bc657ef9b00',
    'dotty_1/astra63_slabs66/linked_axial/assembly_64_8.65185.csv':'ea1dfb5a23750bdd489ee4bb2e397c59745835c7bef7811306cfb3db01a4029e',
    'dotty_1/astra63_slabs66/intact_axial/assembly_65_8.65185.csv':'1abd6e03d27e2cacb60e778c7825e1e442d18dc41e3352b8331302f297d5be91',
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


gate='8.651854249492387'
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





def reference(name):
    for j,(u,v,t)in enumerate(block(name)):
        c,s=cs(t)
        for i in range(3-j):
            for k in range(5):
                a=pt(i-1)+pt('.5')*j;b=pt(k-2)
                x,y,_,_=angleframe(u+c*a-s*b,v+s*a+c*b,t)
                yield x,y,pi2/2-t

def control(name):
    path=next(k for k in pins if '/'+name+'_axial/' in k)
    with locate(path).open()as f:
        rows=[tuple(p[h]for h in ('x','y','angle'))for p in csv.DictReader(f)]
    assert len(rows)==(64 if name=='linked'else 65)
    refs=list(reference(name));assert len(refs)==25
    error=max(abs(rat(x)-y).h for p,q in zip(rows,refs)for x,y in zip(p,q))
    assert error<K//200000
    assert all(F(a)==0 for x,y,a in rows[25:])
    out=physical(rows)
    out['slab_max_error']=error
    return out

result=dict(pins=pins,gate=gate,relaxed='8.651855',proof=certificate(),
            intact=control('intact'),straight=control('straight'),linked=control('linked'),
            translated_upright_cap=40,centered_40_plus_any_extra=False,linked_39_plus_any_extra=False)
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
print(sha(out))

