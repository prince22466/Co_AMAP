"""One exact-cover feasibility question: permit just the registered two ID 88 phases."""
import csv, io, json, hashlib, sys, itertools, time, warnings
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
from mpmath import mp
from scipy.spatial import cKDTree
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from transfer_patch import serialize, verify, group

mp.dps=65
TOL=mp.mpf('1e-8')
INC=mp.mpf('23.525338814630194')
FORCE=(353,355)     # 4*88 + bit-mask; subtract x or x+y
COVER_SHA='57ab3615bc834cf5268062625d797f81b712e0933a629c3f7b199ded50e4d952'

def digest(b):return hashlib.sha256(b).hexdigest()

def pose_data(rows):
    a=[(mp.mpf(r['x']),mp.mpf(r['y']),mp.mpf(r['angle'])) for r in rows]
    co=[mp.cos(t) for x,y,t in a]
    si=[mp.sin(t) for x,y,t in a]
    h=[(abs(c)+abs(s))/2 for c,s in zip(co,si)]
    lo=[min(r[k]-v for r,v in zip(a,h)) for k in (0,1)]
    width=max(max(r[k]+v for r,v in zip(a,h))-lo[k] for k in (0,1))
    return [(x-lo[0],y-lo[1],t) for x,y,t in a],co,si,h,width

def penetration(a,b,co,si,i,j):
    x=a[0]-b[0];y=a[1]-b[1]
    h=(1+abs(co[i]*co[j]+si[i]*si[j])+abs(si[i]*co[j]-co[i]*si[j]))/2
    v=max(max(abs(x*co[u]+y*si[u]),abs(y*co[u]-x*si[u])) for u in (i,j))
    return h-v

def make_graph(raw,meta):
    data=sorted(csv.DictReader(io.StringIO(raw.decode())),key=lambda r:int(r['square_id']))
    assert [int(r['square_id']) for r in data]==list(range(577))
    rows,co,si,h,w=pose_data(data);T=w-1
    v={};excluded=[]
    for i,(x,y,a) in enumerate(rows):
        for s in range(4):
            q=x-s%2,y-s//2,a
            wall=max(h[i]-min(q[:2]),max(q[:2])+h[i]-T)
            if wall<=TOL:v[4*i+s]=q
            else:excluded.append(wall)
    assert len(v)==2114 and min(excluded)>TOL
    ids=sorted(v)
    # Radius exceeds the sum sqrt(2) of the circumradii; all same-identity
    # options are also within sqrt(2). Retest all nearby pairs at 65 digits.
    tree=cKDTree(np.array([v[i][:2] for i in ids],float))
    adj={a:set() for a in v};weak=mp.inf;num=0
    for ka,kb in sorted(tree.query_pairs(1.415)):
        a,b=ids[ka],ids[kb]
        pen=penetration(v[a],v[b],co,si,a//4,b//4)
        if (a,b)==FORCE:
            assert pen<=TOL
            meta['pair_penetration']=str(pen)
            continue
        if a//4==b//4 or pen>TOL:
            adj[a].add(b);adj[b].add(a);num+=1
            if a//4!=b//4:weak=min(weak,pen)
    assert 'pair_penetration' in meta and num>0
    meta.update(options=len(v),conflicts=num,min_cited_inter_id=str(weak),
                side=str(T),min_rejected_wall=str(min(excluded)))
    return v,adj

def cover_check(proof,adj,meta):
    # For |S|=530, total incidence >= 7*530, and the total clique
    # budget including the one exception is 3703+7. Equality is necessary.
    weights=Counter();clauses=[];inc=defaultdict(list)
    paid=bonus=0
    for j,(w,*c) in enumerate(proof['cliques']):
        assert type(w)==int and w>0 and len(c)==len(set(c))
        paid+=w
        capacity=1+int(set(FORCE)<=set(c))
        bonus+=w*(capacity-1)
        for a,b in itertools.combinations(sorted(c),2):
            assert b in adj[a] or (a,b)==FORCE
        for a in c:
            weights[a]+=w
            inc[a].append(j)
        clauses.append((tuple(c),capacity))
    assert paid==3703 and bonus==7 and set(weights)==set(adj) and min(weights.values())==7
    assert proof['denominator']==7 and paid+bonus==530*7
    meta.update(weight=paid,bonus=bonus,coverage_histogram=dict(Counter(weights.values())),
                required_cliques=len(clauses),two_capacity=sum(v==2 for c,v in clauses))
    return weights,clauses,inc

def propagate(adj,weights,clauses,inc):
    # Trace format: (placement, 0/1 required state, reason, reason index).
    # All generated units follow solely from forced phases, overweight,
    # graph conflicts and saturated clique cardinalities.
    queue=deque([(a,1,'forced',88) for a in FORCE])
    queue.extend((a,0,'excess',weights[a]) for a in sorted(adj) if weights[a]>7)
    f={};trace=[]
    while queue:
        a,state,kind,reason=queue.popleft()
        if a in f and f[a]==state:continue
        trace.append((a,state,kind,reason))
        if a in f:return f,trace,('opposite',a)
        f[a]=state
        if state:queue.extend((u,0,'edge',a) for u in sorted(adj[a]))
        for ci in inc[a]:
            c,target=clauses[ci]
            have=sum(f.get(u,0) for u in c)
            free=[u for u in c if u not in f]
            need=target-have
            if need<0 or need>len(free):return f,trace,('clique',ci)
            if need in (0,len(free)):
                queue.extend((u,int(need>0),'cover',ci) for u in free)
    return f,trace,None

def audit_trace(trace,end,adj,weights,clauses):
    # Independent forward check; no new search. Also reduce the trace to all
    # assignments actually used by a contradiction.
    seen={};why={};uses={};root=set()
    for j,(a,x,kind,idx) in enumerate(trace):
        prev=[]
        if kind=='forced':assert a in FORCE and x==1
        elif kind=='excess':assert weights[a]>7 and x==0
        elif kind=='edge':
            assert x==0 and seen[idx]==1 and idx in adj[a]
            prev=[why[idx]]
        elif kind=='cover':
            c,k=clauses[idx];assert a in c
            occupied=[v for v in c if v!=a and seen.get(v)==1]
            vacant=[v for v in c if v!=a and seen.get(v)==0]
            if x:
                assert len(vacant)>=len(c)-k
                prev=[why[v] for v in vacant[:len(c)-k]]
            else:
                assert len(occupied)>=k
                prev=[why[v] for v in occupied[:k]]
        else:raise AssertionError(kind)
        uses[j]=prev
        if a in seen:
            assert x!=seen[a] and end==('opposite',a) and j==len(trace)-1
            root={j,why[a]}
        else:seen[a]=x;why[a]=j
    if end and end[0]=='clique':
        c,k=clauses[end[1]]
        occ=[v for v in c if seen.get(v)==1]
        free=[v for v in c if seen.get(v)==0]
        assert len(occ)>k or len(free)>len(c)-k
        root={why[v] for v in (occ[:k+1] if len(occ)>k else free[:len(c)-k+1])}
    if not end:
        assert all(not seen.get(a,0) or not seen.get(b,0) for a in adj for b in adj[a])
        return []
    assert root
    for j in reversed(range(len(trace))):
        if j in root:root.update(uses[j])
    return [trace[j] for j in sorted(root)]

def decide_remainder(f,adj,clauses,meta):
    # At most one numerical feasibility call; no second model if unresolved.
    unknown=sorted(set(adj)-set(f));index={v:k for k,v in enumerate(unknown)}
    if not unknown:return 'feasible',sorted(k for k in f if f[k])
    lower=[];upper=[];rr=[];cc=[]
    def add(c,lo,hi):
        i=len(upper);lower.append(lo);upper.append(hi)
        for v in c:rr.append(i);cc.append(index[v])
    add(unknown,530-sum(f.values()),530-sum(f.values()))
    for c,k in clauses:
        left=k-sum(f.get(a,0) for a in c)
        u=[a for a in c if a not in f]
        if u:add(u,left,left)
        else:assert left==0
    for a in unknown:
        for b in adj[a]:
            if b in f:assert f[b]==0
            elif b>a:add([a,b],-np.inf,1)
    size=len(unknown)
    A=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(lower),size)).tocsc()
    secs=min(19.,23-time.process_time())
    if secs<=0:return 'timeout',[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r=milp(np.zeros(size),integrality=np.ones(size),bounds=Bounds(0,1),
            constraints=LinearConstraint(A,lower,upper),options={'threads':1,'time_limit':secs})
    meta['numerical']=dict(nvars=size,rows=len(lower),message=r.message)
    if r.x is not None:
        z=sorted([k for k in f if f[k]]+[k for k in unknown if r.x[index[k]]>.5])
        return 'feasible',z
    return ('numerical-infeasible' if r.status==2 else 'timeout'),[]

def validate(z,poses,adj,clauses,o,meta):
    assert len(z)==len(set(z))==530 and set(FORCE)<=set(z)
    assert all(not(adj[a]&set(z)) for a in z)
    assert all(sum(a in z for a in c)==k for c,k in clauses)
    assert len({k//4 for k in z})==529
    a=np.asarray([poses[i] for i in z],float)
    a[:,:2]*=1+3e-8
    raw=serialize(a)
    rows=list(csv.DictReader(io.StringIO(raw.decode())))
    q,co,si,h,W=pose_data(rows)
    # Exhaustive after serialization. Distant pairs are separated by their
    # closed circumdisks; remaining pairs use both squares' normals.
    min_gap=mp.inf
    for i,j in itertools.combinations(range(530),2):
        dx=q[i][0]-q[j][0];dy=q[i][1]-q[j][1]
        if dx*dx+dy*dy>mp.mpf('2.01'):continue
        min_gap=min(min_gap,-penetration(q[i],q[j],co,si,i,j))
    score=verify(raw,530)
    valid=min_gap>0 and W<INC and all(v['reason']=='ok' and mp.mpf(v['side'])<INC for v in score.values())
    meta['endpoint']=dict(valid=bool(valid),min_gap=str(min_gap),width=str(W),v20=score,
                          sha256=digest(raw),labels=z)
    (o/'guarded.csv').write_bytes(raw)

def main(src,o):
    cert=Path(__file__).resolve().parents[1]/'carve530/out/cliques.json'
    bb=cert.read_bytes();assert digest(bb)==COVER_SHA
    proof=json.loads(bb)
    raw=group(src,577);assert digest(raw)==proof['source_sha']
    meta=dict(registration='75d707e',source_sha=digest(raw),cover_sha=COVER_SHA,
              eps='1e-8',forced=FORCE,donor=577,target=530)
    poses,adj=make_graph(raw,meta)
    weights,clauses,inc=cover_check(proof,adj,meta)
    f,trace,end=propagate(adj,weights,clauses,inc)
    small=audit_trace(trace,end,adj,weights,clauses)
    (o/'trace.json').write_text(json.dumps(trace,separators=(',',':'))+'\n')
    meta.update(fixed=len(f),fixed_true=sum(f.values()),conflict=end,reduced_trace=small,
                trace_hash=digest((o/'trace.json').read_bytes()))
    if end:
        audit_trace(small,end,adj,weights,clauses)
        meta['decision']='infeasible-by-verified-propagation'
    else:
        status,z=decide_remainder(f,adj,clauses,meta)
        meta['decision']=status
        if status=='feasible':validate(z,poses,adj,clauses,o,meta)
    meta['cpu']=time.process_time()
    (o/'result.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['decision'],meta['fixed'],'fixed',len(small),'assignments in contradiction',meta['cpu'],'CPU s')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
