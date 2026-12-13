"""Optional discovery continuation. Run find.py first, then this with output path."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from find import *
import resource
src=Path(__file__).resolve().parent
proof=json.load(open(src/'proof.json'))
cert=json.loads(payload(src/'cert.json'))
starts=[set(p['roles']) for p in proof['packets']]
P=set((i,j)for i,j in itertools.combinations(range(299),2) if all(i in p or j in p for p in starts))
assert len(P)==857
c=Chart(.12,.0005)
faces={tuple(u):i for i,u in enumerate(cert['rows'])}
def ref(z):
    if z not in faces:faces[z]=len(faces)
    return faces[z]
def trial(ij,pairs):
 if any(i in p for i in ij for p in pairs):return None
 U=set(x for p in pairs for x in p)
 leaves=[]
 for z in itertools.product(*(sorted(c.lookup[p],key=lambda t:-t[1])for p in pairs)):
    force=tuple(v[2]for v in z);s=c.LP(ij,force)
    if s[0]<.0000005:return None
    b,u,K,V,res,sel=s
    weights={int(j):round(-w*R)for j,w in zip(sel,res.ineqlin.marginals)if w<-1e-8}
    rows=[(ref(roundrow(c.rows[j])),v)for j,v in sorted(weights.items())]
    U.update(int(i) for j in weights for i in c.rows[j][:2]if i<299)
    leaves.append(dict(ids=rows,faces=[roundrow(c.rows[j])[-2:]for j in force]))
 return U,dict(pairs=pairs,branches=leaves)
def control(ij,pairs):
    active=[p for p in pairs if all(k not in p for k in ij)]
    for z in itertools.product(*(sorted(c.lookup[p],key=lambda t:-t[1])for p in active)):
        forced=tuple(v[2]for v in z)
        s=c.LP(ij,forced)
        if s[0]>=-1e-7:continue
        ev=np.clip(np.rint(s[4].x[:-1]*R).astype('int64'),-round(c.delta*R),round(c.delta*R))
        return dict(drop=ij,selected=[roundrow(c.rows[k])for k in forced],e=ev.tolist())
    return None
def greedy(Q,choices):
    feasible=set(Q)
    shots=[];dead=set()
    while feasible:
        w=min(feasible)
        for t in choices:
            sol=trial(w,t)
            if sol:
                U,D=sol
                misses={q for q in Q if q[0]not in U and q[1]not in U}
                assert w in misses
                shots.append((D,misses));feasible-=misses
                break
        else:dead.add(w);feasible.remove(w)
    E=set(Q)-dead;use=[]
    while E:
        D,h=max(shots,key=lambda x:len(x[1]&E))
        assert len(h&E)
        E-=h;use.append(D)
    return use,sorted(dead)
if __name__=='__main__':
    X,D=greedy(P,[(p,)for p in pa])
    print('first',len(X),len(D),D,process_time())
    ctl=[control(q,pa)for q in D];assert all(ctl)
    Y,Arest=greedy(D,[((235,260),),((164,174),),((164,174),(262,280))])
    print('second',len(Y),len(Arest),process_time())
    assert not Arest
    extra=list(faces)[len(cert['rows']):]
    print('extra',len(extra),'cpu',process_time(),'peak',resource.getrusage(0).ru_maxrss)
    Path(sys.argv[1]).write_text(json.dumps(dict(table=extra,stages=[X,Y],primal=ctl),separators=(',',':'))+'\n')

