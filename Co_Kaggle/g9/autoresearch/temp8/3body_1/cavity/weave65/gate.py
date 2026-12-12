"""Generate the n65 two-factor gate and integer certificates. No prior poses."""
import csv, io, json, math, sys, time, warnings
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix, vstack, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle

N = 65
I = list(range(-32,33))
D = 10**8
ROOT = math.isqrt(65*D*D)+1
# All LP coordinates are scaled up by sqrt(65), RHS stored as units of 1/D.
SHIFT = (ROOT+1)//2
SIDE = (905454*ROOT+99999)//100000
AXES = (((8,1),(-1,8)), ((7,-4),(4,7)))
VARS = 132  # 65 centers, plus a freely translated box center


def balance(i):
    return (i+32)%65-32


def blocks():
    roots = set(range(1,65)) - set(range(5,65,5))
    result = []
    while roots:
        a = min(roots)
        orbit = {a*b*c%65 for b in (1,14) for c in (1,-8,-1,8)}
        assert orbit<=roots
        result.append(sorted(balance(i) for i in orbit))
        roots -= orbit
    assert sorted(map(len,result))==[4]+[8]*6
    return result


def sites(word):
    flip = {x for j,b in enumerate(blocks()) if word>>j&1 for x in b}
    result = []
    for x in I:
        bit = int(x in flip if x%5 else len(flip)>26)
        y = balance((18 if bit else -8)*x)
        result.append((x,y,bit))
    assert sorted(y for x,y,g in result)==I
    assert {(-y,x,g) for x,y,g in result}==set(result)
    return result


def pairs(points):
    for i,j in combinations(range(N),2):
        x,y,a=points[i]; X,Y,b=points[j]
        def proj(axis):
            return axis[0]*(x-X)+axis[1]*(y-Y)
        axis=max(AXES[a]+AXES[b], key=lambda v:abs(proj(v)))
        val=proj(axis)
        p,q=axis if val>0 else (-axis[0],-axis[1])
        rhs=65 if a==b else 78
        assert val and val%13==0
        yield i,j,p,q,rhs,abs(val)-rhs


def prescreen(mask):
    points=sites(mask)
    edges=[]; hist=Counter()
    for i,j,p,q,b,gap in pairs(points):
        hist[gap]+=1
        if gap<0:
            assert points[i][2]!=points[j][2]
            edges.append((i,j) if points[i][2]==0 else (j,i))
    assert sum(hist.values())==2080
    # Konig witness: conflict matching upper bound, plus vertex-cover deletion.
    g=np.zeros((N,N),dtype=np.int8)
    for i,j in edges:g[i,j]=1
    match=maximum_bipartite_matching(csr_matrix(g),perm_type='column')
    matching=[[i,int(j)] for i,j in enumerate(match) if j>=0]
    left={i for i in range(N) if points[i][2]==0}
    seen=left-{i for i,j in matching}
    while True:
        right_seen={j for i,j in edges if i in seen}
        new=seen|{i for i,j in matching if j in right_seen}
        if new==seen:break
        seen=new
    cover=sorted((left-seen)|right_seen)
    assert len(cover)==len(matching) and all(i in cover or j in cover for i,j in edges)
    return dict(word=mask,conflicts=len(edges),max_penetration_fifths=max(0,-min(hist)//13),
                deficit_counts=[hist[-13*j] for j in range(1,5)],
                matching=matching,cover=cover,native_max=N-len(cover))


def rows(points):
    """Inequalities A.z >= b (b integer divided by D)."""
    for i,j,p,q,rhs,gap in pairs(points):
        yield ((2*i,p),(2*i+1,q),(2*j,-p),(2*j+1,-q)),rhs*D
    for i,(x,y,bit) in enumerate(points):
        h=(SIDE-(11 if bit else 9)*D+1)//2
        for axis,v in enumerate((x,y)):
            for s in (-1,1):
                yield ((2*i+axis,s),), s*v*D-SHIFT
                yield ((2*i+axis,s),(130+axis,-s)), -h


def certificate(points):
    rr=[];cc=[];vv=[];rhs=[]
    for r,(coefs,b) in enumerate(rows(points)):
        rhs.append(b)
        for k,a in coefs:rr.append(r);cc.append(k);vv.append(a)
    A=coo_matrix((vv,(rr,cc)),shape=(len(rhs),VARS)).tocsr()
    # Find normalized nonnegative sum of inequalities proving contradiction.
    C=vstack([A.T,csr_matrix(np.ones((1,len(rhs))))]).tocsr()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        out=linprog(-np.array(rhs,dtype=float)/D,A_eq=C,b_eq=np.r_[np.zeros(VARS),1.],
                    method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-9,
                    'dual_feasibility_tolerance':1e-9})
    if not out.success or out.fun>=-1e-8:
        return None
    w=np.rint(out.x*10**9).astype('int64')
    assert (w>=0).all()
    # Any permitted center coordinate has |z|<37. The free container center
    # has |t|<5 by using both extreme labels on that axis.
    ub=[37]*130+[5,5]
    deficit=sum(int(k)*b for k,b in zip(w,rhs))-D*sum(abs(int(z))*u for z,u in zip(A.T@w,ub))
    assert deficit>0
    return dict(terms=[[int(i),int(w[i])] for i in np.flatnonzero(w)],
                strict_excess=deficit)


def control(mask,dest):
    pts=sites(mask)
    assert min(gap for *_,gap in pairs(pts))==0
    scale=(1+1e-7)/math.sqrt(N)
    data='square_id,x,y,angle\n'+''.join(
        f'{i},{x*scale:.17g},{y*scale:.17g},{math.atan2(AXES[g][0][1],AXES[g][0][0]):.17g}\n'
        for i,(x,y,g) in enumerate(pts))
    name=('B' if mask else 'A')+'.csv'
    (dest/name).write_text(data)
    scores={}
    for route in ['raw','round_trip','default']:
        q=data if route=='raw' else pd.read_csv(io.StringIO(data),
                 float_precision='round_trip' if route=='round_trip' else None).to_csv(index=False)
        _,_,side,reason=evaluate_single_puzzle(N,list(csv.DictReader(io.StringIO(q))))
        assert reason=='ok',reason
        scores[route]=side
    return dict(file=name,sides=scores)


def run(dest):
    start=time.process_time()
    dest.mkdir(exist_ok=True,parents=True)
    controls=[control(mask,dest) for mask in (0,127)]
    records=[prescreen(m) for m in range(1,127)]
    print('nominal prescreen',Counter(r['native_max'] for r in records),flush=True)
    open_masks=[]
    for row in records:
        m=row['word']
        row['obstruction']=certificate(sites(m))
        if row['obstruction'] is None:open_masks.append(m)
        assert time.process_time()-start<115
    report=dict(controls=controls,blocks=blocks(),open_masks=open_masks,rows=records)
    (dest/'proofs.json').write_text(json.dumps(report,separators=(',',':'))+'\n')
    print('controls',controls,'open',open_masks,'CPU',time.process_time()-start)


if __name__=='__main__':run(Path(sys.argv[1]))
