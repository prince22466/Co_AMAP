"""Static replay, no LP calls. Infeasibility statuses are logged, not proved."""
from pathlib import Path
import csv, io, json, gzip, hashlib, sys, math
from decimal import Decimal as D
import numpy as np
import pandas as pd
from mpmath import mp
from transfer_patch import verify

sha=lambda b:hashlib.sha256(b).hexdigest()
mp.dps=55
G=1.e-7;eps=G-2.e-9
def routes(bb):
    yield 'decimal',list(csv.DictReader(io.StringIO(bb.decode())))
    for tag in ('round_trip','default'):
        yield tag,pd.read_csv(io.BytesIO(bb),float_precision=None if tag=='default' else tag).astype(str).to_dict('records')

def certified(o,e,t,b):
    bb=(o/e['name']).read_bytes()
    assert sha(bb)==e['sha']
    v=verify(bb,12)
    assert all(r['reason']=='ok'and r['side']==e['routes'][k]['side'] for k,r in v.items())
    assert max(map(lambda x:D(x['side']),v.values()))==D(e['worst'])<=D(str(b))
    report={}
    for tag,rows in routes(bb):
        assert len(rows)==12 and [int(r['square_id'])for r in rows]==list(range(12))
        assert all(int(r['n'])==12 and int(r['id'])==66+i for i,r in enumerate(rows))
        pts=[];unit=[];gaps=[[],[]]
        for j,r in enumerate(rows):
            i=j//4
            z=mp.mpc(r['x'],r['y']);a=mp.mpf(r['angle'])
            v0=mp.mpc(*e['reps'][2*i:2*i+2])*mp.j**(j%4)
            assert abs(z-v0)<mp.mpf('1e-14') and abs(a-2*mp.atan(t[i]))<mp.mpf('1e-14')
            r0=mp.exp(mp.j*a);unit.append(r0)
            pts.append([z+r0*mp.mpc(x,y)/2 for x in (-1,1) for y in (-1,1)])
        for i in range(12):
            for j in range(i):
                g=-mp.inf
                for k in (i,j):
                    z=unit[k].conjugate()
                    for f in (mp.re,mp.im):
                        A=[f(u*z) for u in pts[i]];B=[f(u*z) for u in pts[j]]
                        g=max(g,min(A)-max(B),min(B)-max(A))
                gaps[int(i//4!=j//4)].append(g)
        corners=sum(pts,[])
        width=max(max(map(f,corners))-min(map(f,corners))for f in (mp.re,mp.im))
        wall=mp.mpf(str(b))/2-max(abs(f(v))for v in corners for f in (mp.re,mp.im))
        assert list(map(len,gaps))==[18,48]
        assert min(min(gaps[0]),min(gaps[1]),wall)>=eps-1e-13
        assert abs(mp.mpf(v[tag]['side'])-width)<1e-12
        report[tag]=dict(self_min=mp.nstr(min(gaps[0]),17),cross_min=mp.nstr(min(gaps[1]),17),
             wall=mp.nstr(wall,17),width=mp.nstr(width,17))
    return report

def faces(t,centers):
    # Independent orientation construction, from rational half-angle tangents.
    units=[complex(1-x*x,2*x)/(1+x*x) for x in t]
    p=[complex(x,y) for x,y in zip(centers[::2],centers[1::2])]
    h=[.5*(abs(z.real)+abs(z.imag))for z in units]
    gaps=[];self_worst=[]
    for z,a in zip(p,units):
        w=z*a.conjugate()
        gaps.append([w.real+w.imag-1,w.real-w.imag-1,-w.real+w.imag-1,-w.real-w.imag-1])
        self_worst.append(min(max(abs(((z-z*1j**k)*a.conjugate()).real),abs(((z-z*1j**k)*a.conjugate()).imag))-1 for k in (1,2,3)))
    assert np.max(abs(np.max(gaps,axis=1)-self_worst))<1e-12
    vertices=[[z*(x+y*1j)/2 for x in (-1,1)for y in (-1,1)]for z in units]
    for i,j in ((0,1),(0,2),(1,2)):
        normals=[units[i],units[i]*1j]
        if t[i]!=t[j]:normals+=[units[j],units[j]*1j]
        normals+=[-z for z in normals]
        # All eight original owner directions, then identify equal signed normals.
        mark=lambda z:(round(z.real,12),round(z.imag,12))
        both={mark(q*units[r])for r in (i,j)for q in (1,1j,-1,-1j)}
        assert len(both)==len(normals) and set(map(mark,normals))==both
        for k in range(4):
            q=p[j]*1j**k
            g=[]
            for n in normals:
                proj=n.conjugate()
                lower=min(((p[i]+d)*proj).real for d in vertices[i])
                upper=max(((q+d)*proj).real for d in vertices[j])
                g.append(lower-upper)
            gaps.append(g)
    return gaps,h

def replay(o,r,t,b,cap,worst):
    buf=(o/r['evidence']).read_bytes()
    assert sha(buf)==r['sha'] and max(abs(np.array(r['half_tangents'])-t))<1e-15
    d=json.loads(gzip.decompress(buf))
    assert abs(r['box']-b)<1e-14 and r['cap']==cap and r['worst']==worst
    assert len(d['trace'])==r['lp']<=cap and r['unresolved']==len(d['unresolved'])==0
    stack=[[]];dead=0;split=0;ok=0;closest=10.;shallow=0;depth=0
    for v in d['trace']:
        node=stack.pop()
        depth=max(depth,len(node))
        if v==2:dead+=1;continue
        terminal=isinstance(v,dict)
        if terminal:
            assert v['status']=='ok'and v['p']==r['end']['reps']
            p=v['p']
        else:p=v[0]
        allg,h=faces(t,p)
        assert np.min(p)>=-2e-9 and np.min(b/2-np.repeat(h,2)-p)>=eps-1e-12
        if r['fixed'] is not None:assert np.max(abs(np.array(r['fixed']).ravel()-p[2:]))<2e-9
        g=np.array(sum(allg,[]))
        if node:assert min(g[node])>=eps-1e-12
        best=np.array(list(map(max,allg)))
        if terminal:
            assert min(best)>=eps-1e-12
            ok+=1;continue
        i,order=v[1:];split+=1
        if -min(best)<closest:
            closest=float(-min(best));shallow=int((best<-1e-8).sum())
        assert best[i]<eps+1e-12
        if worst:assert best[i]<=min(best)+1e-12
        else:assert min(best[:i],default=1)>=eps-1e-12
        off=sum(map(len,allg[:i]))
        assert sorted(order)==list(range(off,off+len(allg[i])))
        assert not set(order)&set(node)and np.max(np.diff(g[order]))<=1e-12
        stack.extend(node+[a]for a in reversed(order))
    assert stack==d['queued']and len(stack)==r['pending']
    assert dead==r['infeasible']and split==r['splits'] and dead+split+ok==r['lp']
    assert 1+sum(len(v[2])for v in d['trace']if isinstance(v,list))==r['lp']+r['pending']
    if b<4:
        assert r['outcome']=='node_limit'and r['lp']==512 and len(stack)>0 and ok==0
    else:assert ok==1 and r['outcome']=='hit'
    return dict(name=r['name'],nodes=r['lp'],recorded_infeasible=dead,splits=split,
          pending=len(stack),max_depth=depth,best_failed_peak=round(closest,12),violated_groups_at_peak=shallow)

def main(o):
    d=json.loads((o/'result.json').read_text())
    assert sha(Path(__file__).with_name('PLAN.md').read_bytes())==d['plan']
    out={};t=[1/80,0.,0.];b=2+2*(6559/6401)+.0001
    assert d['fixed']['fixed']==np.array(d['analytic']['reps'][2:]).reshape(2,2).tolist()
    assert d['cold']['fixed']is None
    reps=np.array([(6399-160)/12802,6559/12802,.5,.5+6559/6401,.5+6559/6401,.5])*(1+2e-6)
    assert np.max(abs(np.array(d['analytic']['reps'])-reps))<1e-15
    out['analytic']=certified(o,d['analytic'],t,b)
    for k,c in [('fixed',64),('cold',4096)]:
        out[k]=dict(trace=replay(o,d[k],t,b,c,True),checks=certified(o,d[k]['end'],t,b))
    cases=[]
    for f in [80,10,5,3]:
        u=1/f;cases.extend([[0,0,u],[0,u,-u],[0,u,u]])
    cases+=[[.0125,-.1,.2],[.1,-.2,1/3],[.05,.1,.2],[.2,-1/3,math.sqrt(2)-1]]
    assert len(d['pairs'])==len(cases)==16 and d['lp']==16396 and d['cpu']<90
    for j in (0,1):
        trace=[]
        for pair,t in zip(d['pairs'],cases):
            assert len(pair)==2 and pair[j]['fixed']is None
            trace.append(replay(o,pair[j],t,3.992,512,j==0))
        out['arm%d'%j]=trace
        totals={k:sum(r[k]for r in trace)for k in ('nodes','splits','recorded_infeasible','pending')}
        print(j,totals,'closest stored split:',min(trace,key=lambda x:x['best_failed_peak']))
    s=json.dumps(out,indent=2)+'\n';f=o/'audit.json'
    if f.exists():assert f.read_text()==s
    else:f.write_text(s)
    print('verified 3 controls × 3 routes, 32 capped production traces; no LP status proof')
if __name__=='__main__':main(Path(sys.argv[1]))
