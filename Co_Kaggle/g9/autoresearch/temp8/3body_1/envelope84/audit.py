"""Static independent mask and physical replay; does not import the DP."""
from pathlib import Path
import math,sys,hashlib,csv,io,json,inspect,ast
from collections import Counter
import numpy as np
import pandas as pd
import transfer_patch as adapters

sha=lambda b:hashlib.sha256(b).hexdigest()
F=np.longdouble
ROOT=F(2)**F(.5)
TRIG=[(1,1,0),(21,20,29),(55,48,73),(4,3,5),(15,8,17),(12,5,13)]

def less(z):
    # Sign of a + b sqrt(2), by integer arithmetic.
    a,b=z
    if a==0 or a*b>=0:return a<0 or b<0
    return (a<0)==(a*a>2*b*b)
def add(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def mul(a,b):return a[0]*b[0]+2*a[1]*b[1],a[1]*b[0]+a[0]*b[1]
def scale(a,k):return a[0]*k,a[1]*k
def val(a,h):return (F(a[0])+F(a[1])*ROOT)/h
def between(x,limit):return less(sub(x,limit)) and less(sub(scale(x,-1),limit))

def trace(record,arm):
    """All coordinates use integers: tilted centers denominator Den*H.
    Upright phase positions and row centers have denominator Den.
    Compare every selected tilted tile with all upright sites, including
    those deleted by a prior row; do not approximate separating axes."""
    L,a,t,wide=record['spec']
    den=record['den']
    u,v,H=TRIG[a]
    if H:c=(u,0);s=(v,0)
    else:c=s=(0,1);H=2
    assert add(mul(c,c),mul(s,s))==(H*H,0)
    delta=(0,den//2) if wide else (den*676999//1000000,0)
    W=add((9*den,0),delta)
    phi=tuple(record['t'])
    if t<4:assert scale(phi,4)==(den*t,0)
    else:assert scale(phi,2*H)==sub((3*den*H,0),mul(add((den,0),delta),add(c,s)))
    wall=sub(scale(W,H),scale(add(c,s),den))
    limit=scale(add((H,0),add(c,s)),den)
    axes=(((H,0),(0,0)),((0,0),(H,0)),(c,s),(s,scale(c,-1)))
    ups=[]
    for i in range(1,10):
        for j in range(1,10):
            def coord(i,j):
                return add(((i-5)*2*den,0),scale(delta,1 if i>min(max(j,L),9-L) else -1))
            ups.append((scale(coord(i,j),H),scale(coord(j,i),H)))
    # All fields below use twice the center values, clearing factors 1/2.
    p=record[arm]
    hit=lost=tilted=0; poses=[]
    assert len({r[0] for r in p['runs']})==len(p['runs'])
    for j,z,r,mask in p['runs']:
        assert -7<=j<=7 and 1<=z<=14
        m=0
        for offset in range(z):
            U=add(tuple(r),(den*offset,0))
            V=add(phi,(den*j,0))
            X=scale(add(mul(c,U),mul(s,V)),2);Y=scale(sub(mul(s,U),mul(c,V)),2)
            for x in (X,Y):
                assert not less(sub(wall,x)) and not less(add(wall,x))
            poses.append([val(X,2*den*H),val(Y,2*den*H),np.arctan2(val(s,H),val(c,H))])
            for k,(a1,a2) in enumerate(ups):
                dx,dy=sub(X,a1),sub(Y,a2)
                if all(between(add(mul(ax,dx),mul(ay,dy)),scale(limit,H)) for ax,ay in axes):
                    m|=1<<k
        assert m==int(mask),(record['spec'],arm,j,m,mask)
        hit|=m;lost+=m.bit_count();tilted+=z
    assert hit.bit_count()==p['deleted'] and tilted==p['tilted']
    assert 81+tilted-lost==p['charged_per_row']
    upright=[[val(x,2*den*H),val(y,2*den*H),0] for k,(x,y) in enumerate(ups) if not (hit>>k)&1]
    result=np.array(upright+poses,dtype=F)
    assert len(result)==p['count']
    return result,val(W,den)

def polygons(p):
    # Direct projection of the four physical vertices of each square.
    c=np.cos(p[:,2]);s=np.sin(p[:,2])
    u=np.stack([c,s],axis=1);v=np.stack([-s,c],axis=1)
    xy=p[:,None,:2]+np.stack([u+v,u-v,v-u,-u-v],axis=1)/2
    i,j=np.triu_indices(len(p),1)
    tests=[]
    for axis in (u[i],v[i],u[j],v[j]):
        x=(xy[i]*axis[:,None,:]).sum(2)
        y=(xy[j]*axis[:,None,:]).sum(2)
        tests.append(np.maximum(x.min(axis=1)-y.max(axis=1),y.min(axis=1)-x.max(axis=1)))
    return float(np.max(tests,axis=0).min()),float(2*np.max(abs(xy)))

def csvdata(b,route):
    if route=='decimal':rows=list(csv.DictReader(io.StringIO(b.decode())))
    else:
        z=pd.read_csv(io.BytesIO(b),float_precision=None if route=='default' else route)
        rows=z.astype(str).to_dict('records')
    n=len(rows)
    assert all(int(r['n'])==n and int(r['square_id'])==k and int(r['id'])==n*(n-1)//2+k
               for k,r in enumerate(rows))
    return np.array([[r[k] for k in ['x','y','angle']] for r in rows],dtype=F)

def audit(out):
    metric=sha(Path(inspect.getsourcefile(adapters.evaluate_single_puzzle)).read_bytes())
    assert metric=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    r=json.loads((out/'result.json').read_text())
    assert r['board']=='1453a4277f46b07c95045126eb7a8643964d3b78'
    charts=r['charts'];assert len(charts)==121
    assert charts[0]['spec']==[1,0,0,True] and charts[1]['spec']==[3,0,4,False]
    assert set(tuple(c['spec']) for c in charts[1:])=={(l,a,t,False) for l in range(1,5) for a in range(6) for t in range(5)}
    prefix=(Path(__file__).parent/'initial.log').read_text().splitlines()[2:]
    assert len(prefix)==11
    for i,row in enumerate(prefix):
        a,b=row.split('] ');parts=b.split()
        C=charts[i]
        assert int(a.split(' [')[0])==i and ast.literal_eval(a[a.index('['):]+']')==C['spec']
        assert list(map(int,parts[:3]))==[C['shared']['count'],C['separate']['count'],C['work']]
    assert r['prior_prefix_transitions']==sum(c['work'] for c in charts[:11])==1453008
    assert sum(c['work'] for c in charts)+1453008==r['paired_transitions']<=50000000
    total=0;layouts={};min_gap=1.;checks=0
    for i,c in enumerate(charts):
        assert c['done'] and c['work']*(1+int(i<11))<=2000000
        assert c['work']==sum(z['states_before']*z['choices'] for z in c['layers'])
        assert len(c['layers'])==15 and [x['j'] for x in c['layers']]==list(range(-7,8))
        assert c['layers'][0]['states_before']==c['layers'][-1]['states_after']==1
        assert max(x['states_after'] for x in c['layers'])<=10000
        assert c['shared']['count']>=c['separate']['count']
        assert c['separate']['charged_per_row']>=c['shared']['charged_per_row']
        for arm in ['shared','separate']:
            z,W=trace(c,arm);layouts[i,arm]=z
            gap,side=polygons(z);min_gap=min(min_gap,gap)
            assert gap>=-1e-12 and side<=W+1e-12
            total+=len(c[arm]['runs']); checks+=81*c[arm]['tilted']
    records={**r['controls'],**r['winners']};parsed={}
    for name,row in records.items():
        b=(out/row['file']).read_bytes()
        assert sha(b)==row['sha256']
        n=row['nominal']['count']
        routes=adapters.verify(b,n)
        assert routes==row['v20']
        expected=None
        if name in ('shared','separate'):
            assert n==max(c[name]['count'] for c in charts[1:])
            expected=layouts[row['index'],name]
        elif name.startswith('calibration'):
            expected=layouts[int(name[-1]),'shared']
        parsed[name]={}
        for route,info in routes.items():
            z=csvdata(b,route);gap,side=polygons(z)
            if expected is not None:
                exact=expected.copy();exact[:,:2]*=F('1.00000003')
                assert np.max(abs(exact-z))<2e-13
            assert info['reason']=='ok' and gap>1e-9 and abs(side-F(info['side']))<1e-12
            if name not in ('calibration0','wide84'):assert F(info['side'])<=F('9.677')
            parsed[name][route]=dict(side=info['side'],minimum_clearance=gap)
    hist=Counter((c['shared']['count'],c['separate']['count']) for c in charts[1:])
    return dict(metric=metric,charts=len(charts),paths=len(layouts),selected_run_masks=total,
                exact_tilt_vs_upright_checks=checks,minimum_unhardened_gap=min_gap,
                production_histogram={str(k):v for k,v in sorted(hist.items())},
                transitions=r['paired_transitions'],parsers=parsed)
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
