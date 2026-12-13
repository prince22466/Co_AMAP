"""Static, standard-library-only synthetic replacement test. See FROZEN.md."""
from collections import Counter
from fractions import Fraction as F
import hashlib, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FREEZE = "8f0fc4950500571ab0c5b9d9a70eb13e0b7f24c1fc1911a4cceb239eb745a156"
M = [F(0), F(3,4), F(-3,4), F(4,3), F(-4,3)]
U = [F(0), F(1,4), F(-1,4), F(1,2), F(-1,2)]
NX = [F(1), F(4,5), F(4,5), F(3,5), F(3,5)]
INF = math.inf

def layout(family):
    # Return number of nodes, then (tail,head,is_marked) in edge ID order.
    if family == "fitcheck":
        N = 8
        edges = [(0,i,0) for i in range(1,4)]
        edges += [(i,i+3,1) for i in range(1,4)]
        edges += [(i,7,0) for i in range(4,7)]
    elif family == "braid":
        N = 20
        edges = [(0,i,0) for i in range(1,5)]
        edges += [(i,i+k,0) for i in [1,2,3,4,10,11,12,13] for k in (4,5)]
        edges += [(i,j,1) for i in range(5,10) for j in range(10,14)]
        edges += [(i,19,0) for i in range(14,19)]
    else:
        assert family == "ladder"
        N = 26
        L = lambda j,i: 1 + 3*j + (i-j)%3
        left = [(0,L(0,i),0) for i in range(3)]
        left += [(L(j,i),L(j+1,i),0) for j in range(3) for i in range(3)]
        left += [(L(j,j),L(j,j+1),0) for j in range(4)]
        edges = left + [(25-b,25-a,0) for a,b,_ in left]
        edges += [(L(3,i),25-L(3,k),1) for i in range(3) for k in range(3)]
    assert len({(i,j) for i,j,_ in edges}) == len(edges)
    return N, sorted(edges)

def sample(family,index):
    N, edges = layout(family)
    def draw(label,i,size):
        key = f"nextpath1/{family}/{index}/{label}/{i}".encode()
        return int.from_bytes(hashlib.sha256(key).digest(),"big") % size
    rows = []
    for k,(i,j,mark) in enumerate(edges):
        g = 1+draw("g",k,32) if mark or draw("zero",k,4) else 0
        rows.append((i,j,mark,g,draw("m",k,5)))
    u = [F(0) if family=="fitcheck" or i in (0,N-1) else U[draw("u",i,5)] for i in range(N)]
    return rows,u

def common(rows,N):
    links, marks = [], []
    for k, (i,j,mark,g,r) in enumerate(rows):
        assert 0<=i<j<N and g>=0 and (not mark or g>0)
        nx,ny = NX[r], NX[r]*M[r]
        assert nx*nx+ny*ny==1 and nx>0
        slack = nx*g   # ticks along normal
        horizontal = slack/nx
        assert horizontal.denominator==1
        links.append((i,j,int(horizontal)))
        if mark: marks.append(k)
    assert links == sorted(links)
    return N,links,marks

def choose(obs,treatment):
    # No oracle directions, reference answers or post-fit inputs.
    N,links,marks = obs
    left = [0]+[INF]*(N-1)
    right = [INF]*(N-1)+[0]
    for i,j,g in links:
        left[j] = min(left[j],left[i]+g)
    for i,j,g in reversed(links):
        right[i] = min(right[i],right[j]+g)
    best = (INF,INF,None)
    tied = 0
    for k in marks:
        i,j,g = links[k]
        c = left[i]+g+right[j]
        if c==INF: continue
        key = (c,g,k) if treatment else (g,c,k)
        if key[0]<best[0]: tied=1
        elif key[0]==best[0]: tied+=1
        best = min(best,key)
    return best[2],tied

def oracle(rows,u):
    # Enumerate literal complete paths, not the projected metric.
    out = [[] for _ in u]
    for k,(i,j,mark,g,r) in enumerate(rows):
        m = M[r]
        a,b = 1+m*u[i],1+m*u[j]
        assert a>0 and b>0
        out[i].append((j,a,b,g,k if mark else None))
    leaves=[]
    def walk(i,delta,marks):
        if i==len(u)-1:
            assert marks
            leaves.append((delta,marks))
        for j,a,b,g,k in out[i]:
            walk(j,(a*delta+g)/b,marks if k is None else marks+(k,))
    walk(0,F(0),())
    if not leaves: return None,[None],0,0
    limit = min(row[0] for row in leaves)
    tied = [q for d,q in leaves if d==limit]
    return limit,sorted({k for q in tied for k in q}),len(leaves),len(tied)

def fixtures():
    # rows=(u,v,marked,g,slope ID); identifiers are sorted row positions.
    blank = [F(0)]*4
    def fork(x,y,z,w,ms=(0,0,0,0)):
        return [(0,1,1,x,ms[0]),(0,2,1,y,ms[1]),(1,3,0,z,ms[2]),(2,3,0,w,ms[3])]
    cases=[
        ("disconnected",[(0,1,1,1,0),(2,3,0,1,0)],blank,None,[None],None,None),
        ("dangling",[(0,1,1,1,0),(0,2,1,3,0),(2,3,0,0,0)],blank,3,[1],1,1),
        ("tie",fork(4,1,0,3),blank,4,[0,1],1,1),
        ("serial",[(0,1,1,2,0),(1,2,1,1,0)],blank[:3],3,[0,1],1,1),
        ("global",fork(1,4,9,0),blank,4,[1],1,0),
        ("drift",fork(2,3,0,0,(4,0,3,0)),[F(0),F(1,2),F(0),F(0)],3,[1],0,0)]
    result={}
    for name,rows,u,d,expected,t,b in cases:
        observed = common(rows,len(u))
        limit,winners,paths,_ = oracle(rows,u)
        tx,ctrl = (choose(observed,a)[0] for a in (True,False))
        assert (limit,winners,tx,ctrl)==(d,expected,t,b),name
        result[name]=[str(limit),winners,tx,ctrl,paths]
    return result

def pvalue(t,b):
    # Two-sided exact binomial discordance reference under exchangeability.
    return min(F(1), F(2*sum(math.comb(t+b,j) for j in range(min(t,b)+1)), 1<<(t+b)))

def test(family,count,clock):
    counts = Counter()
    seen = []
    for index in range(count):
        rows,u = sample(family,index)
        obs = common(rows,len(u))
        answers = {}
        for arm in ([True,False] if index%2==0 else [False,True]):
            begin=time.process_time_ns()
            for _ in range(64):
                val = choose(obs,arm)
            clock["treatment" if arm else "nearest"] += time.process_time_ns()-begin
            answers[arm] = val
        tx,tie_t = answers[True]
        base,tie_b = answers[False]
        limit,actual,paths,ntie = oracle(rows,u)
        assert paths == {"fitcheck":3,"braid":64,"ladder":169}[family]
        counts["treatment_primary_tie"] += tie_t>1
        counts["nearest_primary_tie"] += tie_b>1
        counts["oracle_row_tie"] += len(actual)>1
        counts["oracle_path_tie"] += ntie>1
        ok,ref = tx in actual,base in actual
        cell = ("both" if ref else "treatment_only") if ok else ("nearest_only" if ref else "neither")
        counts[cell]+=1
        seen.append([index,tx,base,actual,str(limit),tie_t,tie_b,ntie])
    for key in ["both","treatment_only","nearest_only","neither"]: counts[key]+=0
    t,b,shared = counts["treatment_only"],counts["nearest_only"],counts["both"]
    p = pvalue(t,b)
    passed = shared+t==count if family=="fitcheck" else (
        100*(shared+t)>=60*count and 100*(t-b)>=15*count and p<F(1,100))
    return dict(n=count,nodes=len(u),edges=len(rows),marks=len(obs[2]),paths_per_case=paths,
                **counts,treatment_hits=shared+t,nearest_hits=shared+b,
                difference_pp=100*(t-b)/count,paired_p=float(p),passed=passed),seen

def main():
    assert hashlib.sha256((ROOT/"FROZEN.md").read_bytes()).hexdigest()==FREEZE
    began=time.process_time_ns()
    clock=Counter()
    report={"freeze":FREEZE,"fixtures":fixtures()}
    cases={}
    for name,n in (("fitcheck",64),("braid",256),("ladder",256)):
        report[name],cases[name]=test(name,n,clock)
    report["gate"]=all(report[k]["passed"] for k in cases)
    report["cases_sha256"]=hashlib.sha256(json.dumps(cases,separators=(",",":"),sort_keys=True).encode()).hexdigest()
    print(json.dumps(report,indent=2,sort_keys=True))
    print(json.dumps(dict(process_ns=time.process_time_ns()-began,decisions_per_arm=64*576,
                          decision_ns_by_arm=dict(clock)),sort_keys=True),file=sys.stderr)

if __name__=="__main__": main()
