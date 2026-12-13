"""Run from temp8: python -B dotty_1/astra63_triplebound298/check.py /tmp/check298.json"""
from common import *
import occupancy
root=Path(__file__).resolve().parent
proofpath=root/'cert.json'
assert sha(proofpath)=='740b892306b0e68d2a2a1e4cab1078c05d7d0116fa3fe2d3f6377ee1aee1f93e'
data=json.loads(payload(proofpath))
import checkpairs as oldchecks
oldchecks.T.extend(data['table'])
def witness(p,drop,path=()):
    if 'ids' in p:
        pairs=tuple(q for q,r in path)
        assert len(set(pairs))==len(pairs)
        choices,U,pm,margin=leaf2(pairs,dict(ids=p['ids'],faces=[r for q,r in path]))
        assert not set(drop)&U
        assert pm>17778000000000
        return [dict(size=len(U),width=pm,cost=len(p['ids']),pivots=tuple((*q,k)for q,k in zip(pairs,choices)))],U
    pair=tuple(p['pair'])
    choices=[selector(pair,*r)for r,t in p['arms']]
    assert sorted(choices)==sorted(options(*pair))
    leaves=[];u=set()
    for r,t in p['arms']:
        ans,U=witness(t,drop,path+((pair,r),))
        leaves.extend(ans);u.update(U)
    return leaves,u
def controls():
    def center(x):return (x.l+x.h)/(2*K)
    pts=[(center(x),center(y),center(a))for x,y,a in Q]
    def ct(dy):
        return [(repr(x*1.0000002),repr((y+(dy if i==296 else 0))*1.0000002),repr(a))for i,(x,y,a)in enumerate(pts)if i!=63]
    a=ct(.15);b=ct(.30)
    assert len(a)==len(b)==298
    for i in [*range(63),*range(64,299)]:
        X,Y,t=map(rat,b[i-(i>63)])
        if i==296:assert big(Y-Q[i][1],'.29999')
        else:
            assert sm(abs(X-Q[i][0]),'.000002') and sm(abs(Y-Q[i][1]),'.000002') and sm(abs(t-Q[i][2]),'.000001')
    # Negative pair: make the two versions of #296 the only new payments;
    # neither conflicts with the same 296-host obtained after dropping #126 or #127.
    gap=distance(tuple(map(rat,a[295])),tuple(map(rat,b[295])))[1]
    assert gap<rat('-.8499').l
    return dict(return15=physical(a,'17.793642'),return30=physical(b,'17.793642'),double_owner_sat_upper=gap)
def joint(TT,stage):
    table={}
    votes=[]
    def visit(t,path=()):
      if 'ids' not in t:
        pair=tuple(t['pair'])
        faces=sorted(options(*pair));assert len(faces)==2
        k=table.setdefault(pair,len(table))
        for r,child in t['arms']:visit(child,path+((k,faces.index(selector(pair,*r))),))
        return
      rows={tuple(oldchecks.T[j][:2])for j,w in t['ids']}
      used={table[p] for p in rows if p in table}
      touched=set().union(*(set(p)for p in rows))
      votes.append((set(p for p in touched if p<299),[(k,b)for k,b in path if k in used]))
    if stage!='prior':
        for t in data['packets']:visit(t)
    def pre(pairs,faces,rows):
        touched={i for p in rows for i in p if i<299}
        v=[]
        for p,(x,y) in zip(pairs,faces):
            pair=tuple(p)
            if pair not in rows:continue
            k=table.setdefault(pair,len(table))
            alternatives=sorted(options(*pair));assert len(alternatives)==2
            v.append((k,alternatives.index(selector(pair,x,y))))
        votes.append((touched,v))
    for p in (cert['packets'] if stage!='new' else []):
        for d in p['branches']:
            pre([p['pair']],[d['face']],{tuple(q[:2])for q in d['rows']})
    for previous in (extra['stages'] if stage!='new' else []):
        for p in previous:
            for d in p['branches']:
                pre(p['pairs'],d['faces'],{tuple(oldchecks.T[j][:2])for j,w in d['ids']})
    assert len(table)<=10
    masks=[sum(1<<j for j in range(1<<len(table))if (j>>k)&1)for k in range(len(table))]
    all_=(1<<(1<<len(table)))-1
    raw=[]
    for U,v in votes:
        m=all_
        for k,b in v:m &= masks[k] if b else ~masks[k]
        raw.append((m,U))
    assert len(table)<=10
    charges=sorted(set((m,tuple(sorted(U)))for m,U in raw),key=lambda p:-p[0].bit_count())
    blocked=[]
    for triple in TT:
      mask=0;z=set(triple)
      for m,U in charges:
        if m&~mask and z.isdisjoint(U):mask|=m
        if mask==all_:break
      if mask==all_:blocked.append(triple)
    other54={1,2,9,11,12,14,15,16,17,19,21,24,26,29,30,35,42,44,53,60,62,71,73,75,87,88,90,91,97,98,99,105,107,109,124,132,133,141,142,157,167,168,177,179,199,201,202,229,230,254,256,258,275,277}
    independent={t for t in TT if other54.isdisjoint(t)}
    assert len(independent)==18311
    joined=independent|set(blocked)
    left=sorted(set(TT)-joined)
    digest=hashlib.sha256(json.dumps(left,separators=(',',':')).encode()).hexdigest()
    comp=dict(other=len(independent),additional=len(joined)-len(independent),joint=len(joined),remaining=len(left),remaining_sha=digest)
    return dict(if_other54=comp,covered_sha=hashlib.sha256(json.dumps(blocked,separators=(',',':')).encode()).hexdigest(),pivots=[list(t)for t in table],binary=len(masks),leaves=len(votes),distinct=len(charges),count=len(blocked)),set(blocked)
def run3():
    # Calibrate prior 35,004 and all 44,551 pair negatives before using incidence vectors.
    original=run()
    assert original['triple_relaxed']==35004 and original['minimum_overall_pm']>17777600000000
    assert json.loads(json.dumps(replay(cert)['packets']))==proof['packets']
    B,U=selected()
    assert len(B)==len(data['packets'])
    outcomes=[];covered=set()
    for drop,P in zip(B,data['packets']):
        leaves,S=witness(P,drop)
        incidental={t for t in U if S.isdisjoint(t)}
        assert drop in incidental
        covered|=incidental
        outcomes.append(dict(drop=drop,leaves=leaves,bypass=sorted(S),subset=len(incidental),lowest=min(x['width']for x in leaves)))
    occ=[occupancy.inspect(t)for t in B]
    tested=sum(s['steps'][0][-2]for t in occ for s in t['part']if s['steps'])
    assert tested>0
    mix={}
    for s in ('prior','new','all'):
        mix[s],z=joint(U,s)
        if s=='new':assert covered<=z
        if s=='all':assert covered<=z
    return dict(face_join=mix,cert=sha(proofpath),narrow=outcomes,total_covered=len(covered),prior_min=original['minimum_overall_pm'],
       scope={'host_xy':'.12','host_spin':'.0005','host_goal':'17.7780','free_xy':'.135','free_spin':'.015','free_max':'17.793642'},
       relaxed_incidence=35004,relaxed_uncovered=len(U)-len(covered),coverage=occ,pair_blocks=tested,
       physical=controls(),pins=pins)
if __name__=="__main__":
    D=run3()
    out=Path(sys.argv[1])if len(sys.argv)>1 else root/'proof.json'
    out.write_text(json.dumps(D,sort_keys=True,indent=2)+'\n')
    print(sha(out),'cpu',time.process_time(),'maxrss_KiB',resource.getrusage(0).ru_maxrss)
    print('covered',D['total_covered'],'blocks',D['pair_blocks'])
    print(D['face_join'])
    for j in [0,15]:
        w=D['narrow'][j:j+15]
        print('arm',j,'leaves',sum(len(t['leaves'])for t in w),'min',min(t['lowest']for t in w))

