"""Static postmortem: full-row primal checks and exact lifted cuts, no solver."""
import json,gzip,sys
from reduce901 import *
from transfer_patch import verify

def load(fn):return json.loads((out/fn).read_bytes())
def digest(o):return sha(json.dumps([list(e) for e in sorted(o.items())]).encode())
def original_cut(m,a,rec):
    # Exact calculation directly on original rows; does not use m.cut,
    # dual stationarity, the reduced LP objective or its numerical status.
    lam=dict(rec['weights'])
    coeff=Counter();loads=Counter();rhs=0
    for row,(k,co,b,n)in enumerate(m.rows(a)):
        if row not in lam:continue
        w=lam[row]
        assert w>0 and isinstance(w,int)
        for t,c in co:coeff[t]+=c*w
        rhs+=(b+m.R*n)*w
        if k>=0:loads[k]+=w
    assert min(lam)>=0 and max(lam)<=row
    demand=-rhs-sum(abs(v)*m.bound[k]for k,v in coeff.items())
    den=m.K*sum(lam.values())
    assert demand==int(rec['D_star']) and demand/den==rec['bound'] and demand/den<rec['sigma']+1e-8
    assert sorted(k for k in a if loads[k])==sorted(rec['new_labels'])
    assert len(loads)==rec['checks']
    # Keep C in integers with the original RHS denominator.
    caps={}
    for k,W in loads.items():
        menu=m.menu[k]
        if len(menu)<2:continue
        i,j=m.ij[k]
        u=menu[a.get(k,0)]['n'];cs=[]
        for z in menu:
            v=z['n'];p,q=v[0]-u[0],v[1]-u[1]
            dist2=2*(p*p+q*q)
            ceil=math.isqrt(dist2)
            if ceil**2<dist2:ceil+=1
            shift=sum(c*(x-y) for c,x,y in zip((p,q),m.pts[i],m.pts[j]))*(m.K//(U*m.X))
            v_int=ceil*(m.K//U)+2*int(m.d*(m.K//U))*(abs(p)+abs(q))+shift
            cs.append(W*max(0,v_int))
        caps[k]=cs
    assert digest(caps)==rec['capacity_digest']
    return demand,caps,loads

def audit(m,r):
    a=dict(r['assignment']);kind=r['kind']
    z=Reduction(m,a,kind,r['unreduced'])
    assert z.brief()==r['structure'] and r['status']==0
    no=r['lp'];assert no not in seen;seen.add(no)
    x=vec(no)
    assert x.shape==(3*m.n+1,) and np.all(np.isfinite(x))
    assert x[-1]==r['sigma'] and all(x[t]==0 for t in z.fold)
    err=max(0.,float((z.A0@x-z.b0).max()))
    errors.append(err)
    assert err<=1e-8
    if kind!='unbounded':
        assert max(abs(x[j])-t/m.rhs_scale for j,t in enumerate(m.bound))<=1e-8
    if kind=='relaxed':
        w,d=z.lift(dict(r['raw_weights']))
        assert w==dict(r['weights']) and d==r['lift_den']
        return original_cut(m,a,r)

def survivors(choices,c):
    # A singleton must pay every existing certificate by itself. A shifted
    # certificate can receive nonzero payment on return to the original.
    D,caps,_=c
    zero=sum(v[0]for v in caps.values())
    return {(k,h)for k,h in choices if zero+(caps[k][h]-caps[k][0]if k in caps else 0)>=D}
def sr(choices):
    return dict(assignments=len(choices),unique_pairs=len({p for p,h in choices}))
def paid(c,a):
    D,caps,_=c
    return sum(v[a.get(k,0)]for k,v in caps.items())>=D

def controls(pre):
    fixture=pre['fixtures'];mx=0.;ans={}
    m=pair_toy()
    for kind in ('diagnostic','unbounded','relaxed','sufficient'):
        expected=(F('.01')-polar(kind)*4*F(R,S))/3
        sigma=[]
        for rec in fixture[kind]:
            c=audit(m,rec);sigma.append(rec['sigma'])
            if kind=='relaxed':assert c[0]>0
        assert max(abs(v-float(expected))for v in sigma)<=1e-8
        mx=max(mx,abs(sigma[0]-sigma[1]))
        ans[kind]=sigma
    for name in ('A','B'):
        z=json.loads((PREVIOUS/'out'/(name+'.json')).read_bytes())
        m=Model(name)
        rows=[z['root']]+[h['relaxed']for s in z['arms'].values()for h in s['history']]
        assert len(fixture[name])==len(set(str(q['assignment'])for q in rows))
        for ent in fixture[name]:
            q=ent['probe'];old=next(v for v in rows if v['lp']==ent['original_lp'])
            assert old['assignment']==q['assignment'] and old['sigma']==ent['original_sigma']
            c=audit(m,q)
            if old['sigma']>0:assert c[0]>0
            mx=max(mx,abs(old['sigma']-q['sigma']))
    assert mx<1e-8
    return dict(full_reduced=ans,max_sigma_difference=mx,prereq_lp=len(seen))

def choices_control(m,w):
    def price(k,h):return max(0,-m.menu[k][h]['gap']/m.K)
    rank=sorted(m.eligible,key=lambda k:(-w[k],min(price(k,h)for h in range(1,len(m.menu[k]))),k))
    out=[]
    for q in range(1,min(m.q,len(rank))+1):
        for kind in ('native','pivot'):
            a={k:min(range(1,len(m.menu[k])),key=lambda h:(m.menu[k][h]['kind']!=kind,price(k,h),h))for k in rank[:q]}
            if a not in out:out.append(a)
    return out,rank

if __name__=='__main__':
    src=Path(sys.argv[1]);out=Path(sys.argv[2])
    if (out/'vectors.npz').exists():
        bank=np.load(out/'vectors.npz',allow_pickle=False)
        def vec(k):return bank['lp_%02d'%k]
        real=json.loads(gzip.decompress((out/'real.json.gz').read_bytes()))
    else:
        def vec(k):return np.load(out/('lp_%02d.npy'%k),allow_pickle=False)
        real=load('real.json')
    pre=load('prerequisites.json')
    events=[json.loads(s)for s in (out/'events.jsonl').read_text().splitlines()]
    assert pre['board']==real['board']==BOARD2
    assert pre['plan']==sha(Path(__file__).with_name('PLAN.md').read_bytes())
    prior()
    assert pre['previous_manifest']==MANIFEST
    seen=set();errors=[]
    report={'controls':controls(pre)}
    b=source(src);assert pre['group']==sha(b) and pre['routes']==verify(b,901)
    m=Model('real',b)
    assert m.describe()==real['model']
    assert len(real['probes'])==2
    for v in real['probes']:audit(m,v)
    R0=real['root'];cut=audit(m,R0)
    assert cut[0]>0
    menu={(k,h)for k in m.eligible for h in range(1,len(m.menu[k]))}
    rc=survivors(menu,cut)
    plan,ranks=choices_control(m,cut[2])
    assert ranks[:m.q]==real['root_priority']
    report['root']=dict(bound=R0['bound'],original=R0['structure']['original'],reduced=R0['structure']['reduced'],
        lifted_loads=R0['checks'],bounded_sigma=real['probes'][0]['sigma'],unbounded_sigma=real['probes'][1]['sigma'],
        all_alternatives=sr(menu),after_root=sr(rc))
    all_cuts=[cut];treat=[cut];visited=set();tot=0
    for arm in ('treatment','control'):
        s=real['arms'][arm];hist=s['history']
        assert len(hist)==23 and s['survivors']==0
        sums=[];A=set();ordered=[]
        for k,r in enumerate(hist):
            rr=r['relaxed'];a=dict(rr['assignment']);f=tuple(sorted(a.items()))
            assert f not in A and 1<=len(f)<=m.q and all(e in menu for e in f)
            A.add(f);visited.add(f)
            c=audit(m,rr);assert c[0]>0
            if arm=='treatment':
                assert all(paid(earlier,a)for earlier in treat)
                assert r['master']['status']==0 and r['master']['exact_pay']
                assert r['master']['milp']==k+1 and r['master']['nodes']<=512
                treat.append(c);rc=survivors(rc,c)
            else:assert a==plan[k]
            all_cuts.append(c)
            sums.append(rr['bound']);tot+=1
            ordered.append(dict(lp=rr['lp'],changes=len(a),replacement_loads=len(rr['new_labels']),bound=rr['bound']))
        outc=dict(tested=len(A),unique_pairs=len({p for f in A for p,h in f}),
            reload_count=sum(bool(z['replacement_loads'])for z in ordered),
            size_histogram=dict(Counter(len(f)for f in A)),bound_interval=[min(sums),max(sums)])
        if arm=='treatment':outc['after_treatment_and_root']=sr(rc)
        report[arm]=outc
    for c in all_cuts:rc=survivors(rc,c)
    singles={f[0]for f in visited if len(f)==1}
    assert not rc.intersection(singles)
    report['all']=dict(comparisons=tot,tested_unique=len(visited),exact_certificates=len(all_cuts),
        tested_single_assignments=len(singles),untested_single_assignments=len(menu)-len(singles),
        eliminated_untested_single_assignments=len(menu)-len(singles)-len(rc),remaining_singletons=sr(rc))
    assert seen==set(range(1,65)) and real['counts']==dict(lp=64,milp=24)
    assert events[-1]['cpu']<135 and events[-1]['counts']==real['counts']
    stop=real['arms']['treatment']['master_stop']
    assert stop['status']==1 and stop['milp']==24 and 'Time limit reached' in stop['message']
    report['stop']=dict(last_master=stop['message'],counts=real['counts'],max_full_residual=max(errors),
                        cpu=events[-1]['cpu'],n901_endpoints=0)
    print(json.dumps(report,indent=2,sort_keys=True))
