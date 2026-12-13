"""Reevaluate the saved legal starts and nonlegal diagnostic states. No fitting."""
from roll import *

def read_q(raw):
    return np.array([[float(r[j]) for j in ('x','y','angle')]
                  for r in csv.DictReader(io.StringIO(raw.decode()))])

def audit(src,o):
    init=(o/'inventory.json').read_bytes()
    inv=json.loads(init);r=json.loads((o/'result.json').read_text())
    assert inv['gate'] and sha(init)==r['inventory_sha'] and not r['gate'] and 'finish' not in r
    for n in (148,149):
        assert sha(group(src,n))==inv['d%d'%n]['source_sha']
    sources=[inv['d148']['guard'],inv['d149']['guard']]
    for s in sources+inv['seeds']:
        raw=(o/s['file']).read_bytes()
        assert sha(raw)==s['sha256']
        v=verify(raw,s['count'])
        assert all(t['reason']=='ok' and t['side']==s['v20'][k]['side'] for k,t in v.items())
    # Check all pair distances by a second expression. For equal physical squares
    # every separating normal has combined support (1+|cos d|+|sin d|)/2.
    for seed,arm in zip(inv['seeds'],r['pairs']):
        p=ctr(read_q((o/seed['file']).read_bytes()))
        assert arm['seed']==seed['file'][4:6]
        data=np.load(o/('screen'+arm['seed']+'.npz'))
        for label in ('no_roll','roll'):
            q=data[label];z=arm[label]
            assert q.shape==(738,3) and np.isfinite(q).all()
            assert [a['roll_deg'] for a in z['stages']]==([0]*4 if label=='no_roll' else list(ANGLE))
            assert all(sum(a['eval'])<=300 for a in z['stages'])
            ii,jj=np.triu_indices(738,1)
            a=q[ii,2];b=q[jj,2]
            x,y=(q[ii,:2]-q[jj,:2]).T
            rad=(1+abs(np.cos(a-b))+abs(np.sin(a-b)))/2
            proj=np.maximum.reduce([abs(x*np.cos(t)+y*np.sin(t)) for t in (a,b)]+
                                   [abs(y*np.cos(t)-x*np.sin(t)) for t in (a,b)])
            pen=rad-proj
            wall=np.max(abs(q[:,:2])+half(q[:,2,None])-T/2)
            receipt=z['stages'][-1]['free']
            assert abs(float(max(pen))-receipt['pen'])<1e-10
            assert abs(wall-receipt['wall'])<1e-10 and (pen>1e-8).sum()==receipt['clashes']
            assert max(pen)>0 and wall>0
            if label=='roll':
                assert max(pen)>.003
                for s in inv['inventory'][seed['swap']]['flanks']:
                    ids=s['tips'];d=np.rad2deg(q[ids,2]-p[ids,2])
                    assert max(d*s['sign']*(1-2*seed['mask']))<10
    print('Checks passed: 2 guarded sources, 4 legal seeds, 8 overlapping screens, no final fit.')
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
