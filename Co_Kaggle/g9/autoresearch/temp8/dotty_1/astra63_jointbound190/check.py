"""Run from temp8; no optimization, no donor layout or external poses."""
import os
for s in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[s]='1'
from link import *
from replay import cs,pt,sm,big,distance,rat,physical,K,sha,pins
import tempfile
assert __debug__
pin={
    'astra63_offbound190/replay.py':'953d9e63d0338aff8de4f7848b4b08d10b94b1e999963ddf95a2fc421739c1e6',
    'astra63_offbound190/seed.json':'74b010f2fe77ec1939839b38bc270a95adb336ab2ddcbd8be42e2c6bd12b0e49',
    'astra63_offbound190/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'astra63_jointbound190/joint.json':'84485131e9fa6d3dd49ac4d8a968bbd7fb265f08c077752f26d9a012ddafc140',
    'astra63_jointbound190/debits.json':'359a1939398d90d1b8f5f78e8f72dbbb10a35ad17c26f6621afa5a7a1940a020',
    'astra63_jointbound190/todo.json':'b73a4195fa2270dfaa79f5943b33b1558df5fe3eaba0d7bacb931b3b52585e46',
    'astra63_jointbound190/closures.json':'19dc434ff37db21b813d5eb1f08740d088b7b2409a0ead97e1fae6cf48cd85d5'}
assert all(sha(src.parent/k)==v for k,v in pin.items())

def ori(i,k):
    x,y=image(image((1,2),i%8),k)
    return 8*(i//8)+next(a for a in range(8)if image((1,2),a)==(x,y))

def audit(M,U,E,tab,prog,closing=()):
    s,B=prep(M,U,E,tab,True,closing)
    assert len(set(map(tuple,B)))==len(B)
    reply=subprocess.run([prog],input=s,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    stats=[list(map(int,l.split()))for l in reply.stdout.splitlines()]
    H=stats[:4]
    assert H==[[0,2172617,796215191,1064],[1,822293,1000000002,68],[2,8,1000000016,0],[3,9661,0,0]]
    checks=stats[4:20];patch=stats[20:20+len(closing)];edges=stats[20+len(closing):]
    bad=[set(map(int,l.split()[2:]))for l in reply.stderr.splitlines()]
    assert len(bad)==sum(x[1]for x in checks)
    V=set(tuple(sorted(ori(q,k)for q in group))for group in bad for k in range(8))
    J=sorted(L for L in V if all(t not in V for m in range(2,len(L))for t in itertools.combinations(L,m)))
    canon=sorted(set(min(tuple(sorted(ori(q,k)for q in V))for k in range(8))for V in J))
    assert all(any(set(T)<=set(Y)for T in J)for Y in V)
    if closing:assert canon==[tuple(z)for z,_ in closing]
    return dict(rows=H,walk=checks,bad_walk=len(bad),bad_d4=len(V),primitive=len(J),primitive_orbits=len(canon),
         primitive_sizes=dict(collections.Counter(map(len,canon))),interaction_pairs=len(edges),branches=patch)

def control(E):
    from verifier import span
    C=13.991990
    q=[]
    for a,b in itertools.product([-1,1],repeat=2):
        for i,j in itertools.product(range(7),repeat=2):
            if i+j>7 or(a>0 and i==6)or(b>0 and j==6):continue
            q.append((a*(C/2-.5-i),b*(C/2-.5-j),0.))
    assert len(q)==128
    q.extend(((i+j)/math.sqrt(2),(i-j)/math.sqrt(2),math.pi/4)for i,j in itertools.product(range(-3,4),repeat=2))
    def write(A):
        return [(repr(x*1.0000002),repr(y*1.0000002),repr(t))for x,y,t in A]
    def pose(p):return tuple(rat(repr(v))for v in p)
    slots=[];x,y=-46,-36
    for _ in range(4):
        slots.append((x/10,y/10,-.32));x,y=-y,x
    held=[(x,y,0.)for x,y,_ in slots]
    dropped=[i for i,p in enumerate(q)if any(distance(pose(p),pose(r))[0]<0 for r in slots+held)]
    paid=[p for j,p in enumerate(q)if j not in dropped]
    charges=[];carriers=[]
    c,s=cs(span('-.321','-.319'))
    for X,Y,t in slots:
        Zi=[]
        for i in range(-69,70):
            for j in range(-69,70):
                if (i+j)%2:continue
                dx=pt(i)/10-pt(str(X))+span('-.0005','.0005')
                dy=pt(j)/10-pt(str(Y))+span('-.0005','.0005')
                u,v=abs(c*dx+s*dy),abs(c*dy-s*dx)
                if big(u,'.5')or big(v,'.5'):continue
                assert sm(u,'.5') and sm(v,'.5')
                Zi.append((i,j))
        carriers.append(E.index(canon(Zi)))
        charges.append(sum(int(G[0][i+69,j+69])for i,j in Zi))
    assert carriers==[124]*4 and charges==[809640127]*4
    return dict(nominal=C,original=physical(write(q),'13.992'),dropped_union=dropped,
                off_menu=physical(write(paid+slots),'13.992'),on_menu=physical(write(paid+held),'13.992'),
                quartet=slots,nominal_masks=carriers,charges=charges,price_slack=int(G[0].sum())-186*N-sum(charges))

def main():
    M,U,E=prepare()
    assert len(P)==1224 and len(M)==265 and len(U)==103
    assert len(E)==142
    B=int(G[0].sum());target=(B-186*N)//4+1
    assert B==189374393009 and target==843598253
    ctrl=control(E);print('control',ctrl['off_menu']['n'],flush=True)
    data=lambda k:json.loads((src/(k+'.json')).read_text())
    tab=data('debits');C=data('todo');closures=data('closures')
    closing=[(z,closures[str(i)]) for i,z in enumerate(C)]
    assert len(closing)==17
    with tempfile.TemporaryDirectory() as d:
        prog=Path(d)/'graph'
        subprocess.run(['g++','-std=c++17','-O3',str(src/'graph.cpp'),'-o',prog],check=True)
        a=audit(M,U,E,tab,prog)
        tab.update(data('joint'))
        b=audit(M,U,E,tab,prog,closing)
    info=dict(calibration=ctrl,total=B,threshold=target,masks=[len(P),len(M),len(U),len(E)],
              source=pin,metric=pins,directed_scale=K,independent=a,joint=b,primitive=C,
              slack=min(row[0]for row in b['branches']),final_contradiction=186*N+4*target-B)
    dest=Path(sys.argv[1])if len(sys.argv)>1 else src/'proof.json'
    dest.write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')
    print(sha(dest),info['slack'],a['primitive_orbits'],b['primitive_orbits'])
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('cpu',time.process_time()+r.ru_utime+r.ru_stime,'maxrss_KiB',resource.getrusage(0).ru_maxrss,r.ru_maxrss)
if __name__=='__main__':main()
