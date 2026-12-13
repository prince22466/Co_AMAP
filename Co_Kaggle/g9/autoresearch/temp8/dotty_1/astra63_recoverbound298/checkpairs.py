"""Run from temp8 after replay.py; verifies the rest of the two-seat challenge."""
from replay import *
src=Path(__file__).resolve().parent
proof=json.load(open(src/'proof.json'))
cert=json.loads(payload(src/'cert.json'))
AUX=src/'extras.json'
assert sha(AUX)=='ea234d720bd5b242e6567d98e33849b7348f2d8e36e70d7e8ee0aebdda481974'
assert sha(src/'cert.json')=='05255c9928a19889fdfcdfe2ecd69bb9f3344bd974cc328b3cbe631db4d23689'
extra=json.loads(payload(AUX))
T=cert['rows']+extra['table']
pa=[(45,82),(257,261),(89,156),(136,174),(262,280)]
def selector(p,x,y):
    k,=[k for k,(g,h,t)in options(*p).items()if sm(abs(g-pt(x)/R)+abs(h-pt(y)/R),'.000000001')]
    return k
def leaf2(pairs,d):
    assert len(pairs)==len(d['faces'])
    select={p:selector(p,x,y)for p,(x,y)in zip(pairs,d['faces'])}
    U=set(i for p in pairs for i in p)
    walls=cash=0;net=[[0,0]for _ in range(299)]
    for id_,w in d['ids']:
        assert 0<=id_<len(T)
        i,j,x,y=T[id_]
        f=select.get((i,j),-1)
        if id_>=len(cert['rows']):assert f!=-1
        assert type(w)is int and 0<w<=2*R
        cash+=w*row(i,j,x,y,f)
        net[j][0]+=w*x;net[j][1]+=w*y
        U.add(j)
        if i<299:
            U.add(i);net[i][0]-=w*x;net[i][1]-=w*y
        else:walls+=w
    max_motion=(δ.h*sum(abs(x)+abs(y)for x,y in net)+R-1)//R
    gap=cash-max_motion
    assert gap>0,(pairs,select,gap)
    total=sum(w for _,w in d['ids'])
    assert walls>0
    return tuple(select.values()),U,digits(C.l+2*gap//walls),digits(gap//total)
def test_block(i,p):
    pairs=list(map(tuple,p['pairs']))
    assert len(pairs)==len(set(pairs))
    if i==0:assert len(pairs)==1 and pairs[0]in pa
    b=[leaf2(pairs,d)for d in p['branches']]
    assert {t[0]for t in b}==set(itertools.product(*(options(*x)for x in pairs)))
    X=set.union(*(t[1]for t in b))
    return X,dict(pairs=pairs,leaves=len(b),roles=len(X),floor_pm=min(t[2]for t in b),margin_pm=min(t[3]for t in b))
def primal(t):
    z=t['e'];assert len(z)==598 and max(map(abs,z))*K<=δ.l*R
    a,b=t['drop']
    def row_slack(i,j,x,y,f=-1):
        p,q=z[2*j:2*j+2]
        if i<299:p-=z[2*i];q-=z[2*i+1]
        return (x*p+y*q)*K//(R*R)-row(i,j,x,y,f)
    margins=[row_slack(*p) for p in cert['rows']if a not in p[:2] and b not in p[:2]]
    select={(i,j):(selector((i,j),x,y),x,y)for i,j,x,y in t['selected']}
    assert set(select)==set(ij for ij in pa if not set(ij)&{a,b})
    margins.extend(row_slack(i,j,x,y,k)for (i,j),(k,x,y)in select.items())
    margins.extend(row_slack(*p,select[tuple(p[:2])][0])for p in cert['rows']if tuple(p[:2])in select)
    assert min(margins)>0,(a,b,min(margins))
    # For every other pair we need not, and often cannot, realize
    # a real face choice. Record one strict contradiction per primal.
    bad=[]
    for i,j in sorted(set(tuple(r[:2])for r in cert['rows']if r[0]<299 and not set(r[:2])&{a,b})):
        X=pt(z[2*j]-z[2*i])/R;Y=pt(z[2*j+1]-z[2*i+1])/R
        slack=max((q*X+p*Y-h).h for q,p,h in options(i,j).values())
        if slack<0:bad.append((-slack,i,j))
    assert bad
    gap,i,j=max(bad)
    return dict(drop=[a,b],active=[(*p,w[0])for p,w in select.items()],relax_margin_pm=digits(min(margins)),
                failed_real_faces=len(bad),worst=[i,j,digits(gap)])
def run():
    primary=replay(cert)
    S=[set(p['roles'])for p in primary['packets']]
    pending={(i,j)for i,j in itertools.combinations(range(299),2) if all(i in p or j in p for p in S)}
    assert len(pending)==857
    out=[]
    for i,stage in enumerate(extra['stages']):
        rec=[]
        for p in stage:
            u,r=test_block(i,p)
            hit={q for q in pending if not set(q)&u}
            r['hits']=len(hit)
            if i==1:r['closed']=sorted(hit)
            pending-=hit
            rec.append(r);S.append(u)
        out.append(dict(packets=rec,remaining=sorted(pending)))
        if not i:
            assert len(pending)==9 and pending==set(tuple(p['drop']) for p in extra['primal'])
            relax=[primal(t)for t in extra['primal']]
    assert not pending
    minimum=min(q['floor_pm']for z in out for q in z['packets'])
    # Enumerate structurally surviving minimum triples. No fitter.
    surviving=[]
    for i in range(299):
        sub=[p for p in S if i not in p]
        for j in range(i+1,299):
            u=set.intersection(*(p for p in sub if j not in p))
            surviving.extend((i,j,k)for k in u if k>j)
    freq=collections.Counter(k for t in surviving for k in t)
    return dict(extra=sha(AUX),primary=sha(src/'cert.json'),stages=out,controls=relax,
           minimum_extra_pm=minimum,minimum_overall_pm=min(minimum,*[b['width_floor_pm'] for t in primary['packets'] for b in t['branches']]),
           triple_relaxed=len(surviving),triple_most_common=freq.most_common(12),triple_with_127=freq[127])
if __name__=='__main__':
    data=run()
    out=Path(sys.argv[1])if len(sys.argv)>1 else src/'pairproof.json'
    out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(sha(out),'cpu',time.process_time(),'maxrss_KiB',resource.getrusage(0).ru_maxrss)
    print(data['minimum_overall_pm'],data['triple_relaxed'],data['triple_most_common'],data['triple_with_127'])

