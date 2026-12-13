"""Read-only replay of physical states. No optimizer or candidate creation."""
from pathlib import Path
import math, json, hashlib, csv, io, sys, inspect
import numpy as np
import pandas as pd
import transfer_patch as adapters

sha=lambda b:hashlib.sha256(b).hexdigest()
F=np.longdouble
W=F('8.779999'); G=F('1.00000003')
pi=4*np.arctan(F(1));d=np.sqrt(F('.5'))

def polygon(p,side=W):
    # Independent corner projection: no angular support or branch gradients.
    v=np.asarray(p,dtype=F); c=np.cos(v[:,2]);s=np.sin(v[:,2])
    u=np.stack([c,s],axis=1);w=np.stack([-s,c],axis=1)
    corners=v[:,None,:2]+np.stack([u+w,-u+w,-u-w,u-w],axis=1)/2
    i,j=np.triu_indices(len(p),1)
    tests=[]
    for axis in (u[i],w[i],u[j],w[j]):
        a=(corners[i]*axis[:,None,:]).sum(2)
        b=(corners[j]*axis[:,None,:]).sum(2)
        tests.append(np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)))
    gaps=np.max(tests,axis=0)
    x=corners.min(axis=1);y=corners.max(axis=1)
    wall=np.c_[x,W-y]+(side-W)/2
    # Lower walls lie at W/2−side/2; upper at W/2+side/2.
    err=-np.minimum(0,np.r_[gaps,wall.ravel()])
    return dict(min_gap=float(gaps.min()),min_wall=float(wall.min()),
                conflicts=int((gaps< -1e-8).sum()),outside=int((wall< -1e-8).sum()),
                sq=float(err@err),top2=np.sort(err)[::-1][:2].astype(float).tolist())

def check(p,saved,side=W):
    info=polygon(p,side)
    for k in ('min_gap','min_wall','sq','conflicts','outside'):
        assert abs(info[k]-saved[k])<1e-12,(k,info[k],saved[k])
    assert np.max(abs(np.array(info['top2'])-[r['error'] for r in saved['worst']]))<1e-12
    return info

def read_csv(b,route):
    if route=='decimal':
        rows=list(csv.DictReader(io.StringIO(b.decode())))
    else:
        z=pd.read_csv(io.BytesIO(b),float_precision=None if route=='default' else route)
        rows=z.astype(str).to_dict('records')
    assert all(int(r['n'])==67 and int(r['square_id'])==k and int(r['id'])==2211+k
               for k,r in enumerate(rows))
    return np.array([[r[k] for k in ['x','y','angle']] for r in rows],dtype=F)

def review(out):
    def code_hash(fn):return sha(Path(inspect.getsourcefile(fn)).read_bytes())
    metric=code_hash(adapters.evaluate_single_puzzle)
    assert metric=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    trans=code_hash(adapters.verify)
    assert trans=='939f3ed73dcd08a8fbb05aac672b3e797af3b8488eb524c80eebedff71c4c760'
    result=json.loads((out/'result.json').read_text())
    assert result['board']=='5e2de5bbf41b6b2c801cd5b5f7e06f2458ca054e'
    assert result['preflight']==json.loads((out/'preflight.json').read_text())
    states=np.load(out/'states.npz')
    init=states['straight_raw_init']
    fixed=init[:57]
    for key in states:
        p=states[key]
        assert p.shape==(68,3) and np.isfinite(p).all()
        assert p[:57].tobytes()==fixed.tobytes()
        assert (p[57:,:2]>=.5-1e-14).all() and (p[57:,:2]<=float(W)-.5+1e-14).all()
        assert (p[57:67,2]>=0).all() and (p[57:67,2]<=np.pi/2).all() and abs(p[67,2])<=np.pi/4
    # Check type and geometry of the common 57, independent of stored action data.
    assert sorted((round(abs(float(x-W/2)),9),round(abs(float(y-W/2)),9))
      for x,y,t in fixed[:32])==sorted((round(float(W/2-i-.5),9),round(float(W/2-j-.5),9))
      for k in [3,3,4,4] for i in range(k) for j in range(k-i))
    assert np.all(fixed[:32,2]==0)
    for x,y,t in fixed[:32]:
        east=x>W/2
        assert min(x,W-x)+min(y,W-y)<=(3 if east else 4)+1e-12
    assert np.max(abs(fixed[32:,2]-np.pi/4))<1e-13
    def st(z):
        x,y=np.asarray(z[:2],dtype=F)
        return np.array([(x+y-5)*d,(x+W-y-5)*d])
    assert {tuple(np.round(st(x),11)) for x in fixed[32:]}=={(i+.5,j+.5) for i in range(5) for j in range(5)}
    report=dict(metric=metric,adapter=trans,states=len(states),frozen57_exact_binary_equal=True,
                raw_states_pairs_each=68*67//2,raw_states_wall_faces_each=4*68,controls={},events={},endpoints={})
    for arm,a in result['preflight'].items():
        raw=states[arm+'_raw_init']; dis=states[arm+'_distributed_init']
        check(raw[:-1],a['base'])
        check(raw,a['raw']);check(dis,a['distributed'])
        v=a['parser']; b=(out/v['file']).read_bytes()
        assert sha(b)==v['sha256']
        replay=adapters.verify(b,67)
        assert replay==v['v20']
        original=raw[:-1].astype(F)
        original[:,:2]=W/2+G*(original[:,:2]-W/2)
        stats={}
        for route,row in replay.items():
            parsed=read_csv(b,route)
            error=float(np.max(abs(original-parsed)))
            assert error<1e-13
            p=check(parsed,v['guard'],F('8.780'))
            assert p['min_gap']>1e-9 and p['min_wall']>1e-9
            assert row['reason']=='ok' and F(row['side'])<=F('8.780')
            stats[route]=dict(width=row['side'],delta_vs_guard=error,min_gap=p['min_gap'],min_wall=p['min_wall'])
        report['controls'][arm]=dict(sha256=sha(b),routes=stats)
        # Reconstruct the switch directly from the saved poses and the physical bank corner.
        handoff=[]
        for idx in [61,66]:
            m=st(dis[idx]); cap=st(dis[67]); tip=st((W-1,3))
            if idx==66:m=m[::-1];cap=cap[::-1]
            theta=(dis[idx,2]-pi/4)*(1 if idx==61 else -1)
            c=np.cos(theta);s=np.sin(theta)
            u=np.array([c,-s]);v=np.array([s,c])
            margins=[float((cap-m)@u-.5-d*c),float((tip-m)@v-.5),
                     float(cap[0]-m[0]-d-(s+c)/2),float(tip[1]-m[1]-(s+c)/2)]
            assert max(abs(margins[0]),abs(margins[1]))<1e-13
            assert abs(float((cap-m-[d,0])@v))<.5 and abs(float((tip-m)@u))<.5
            if arm=='turned': assert margins[2]<-.02 and margins[3]<-.01
            else: assert max(abs(x) for x in margins)<1e-13
            handoff.append(margins)
        report['events'][arm]=handoff
    for a in result['trials']:
        key=a['tag']
        for k,r in [('init','start'),('loss','loss'),('minimax','minimax'),('end','end')]:
            info=check(states[key+'_'+k],a[r])
        assert a['evals']<=240 and len(a['steps'])<=20 and a['hard_status']==2
        assert info['conflicts']>0 and info['outside']>0
        z=states[key+'_end'][57:67,2]*180/np.pi-45
        report['endpoints'][key]=dict(**info,rotation_abs_deg=[float(min(abs(z))),float(max(abs(z)))],
                                       accepted_trust_steps=sum(r['accepted'] for r in a['steps']))
    assert len(report['endpoints'])==4 and result['n68_accepted']==0
    return report

if __name__=='__main__':print(json.dumps(review(Path(sys.argv[1])),indent=2))
