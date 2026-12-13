"""Generate optional witnessed proof; run from temp8."""
from common import *
import numpy as np
from find import Chart,L,roundrow
import warnings
warnings.filterwarnings('ignore')
c=Chart(.12,.0005)
W=17.778
c.G=np.array([r[-2]+(.5*(W-L)if r[0]>=299 else 0)for r in c.rows])
prior=[(259,261),(22,38),(235,260),(45,82),(257,261),(262,280),(164,174),(201,212),(214,216),(175,217),(232,273)]
orig=[(45,82),(257,261),(89,156),(136,174),(262,280),(235,260),(164,174)]
ids={tuple(u):i for i,u in enumerate(T)}
def ref(z):
    if z not in ids:ids[z]=len(ids)
    return ids[z]
def test(ij):
 stats=[]
 def branch(force=(),pairs=()):
    s=c.LP(ij,force)
    if s[0]>2e-7:
        b,u,M,v,res,sel=s
        d={int(j):round(-w*R)for j,w in zip(sel,res.ineqlin.marginals)if w<-1e-8}
        subset=[(i,p)for i,p in zip(force,pairs)if i in d or any(tuple(c.rows[m][:2])==p for m in d)]
        retained=[p for i,p in subset]
        rows=[(ref(roundrow(c.rows[j])),v)for j,v in sorted(d.items())]
        stats.append((s[0],len(rows)))
        return retained,{'ids':rows}
    v=[p for d,p in s[3]if not set(p)&set(ij) and p not in pairs]
    assert v and len(pairs)<13,(ij,len(pairs))
    p=next((q for q in prior if q in v),v[0])
    dep=set();arms=[]
    for q,g,k in c.lookup[p]:
        rem,tree=branch(force+(k,),pairs+(p,))
        if p not in rem:return rem,tree
        dep.update(rem)
        arms.append((roundrow(c.rows[k])[-2:],tree))
    dep.remove(p)
    return dep,dict(pair=list(map(int,p)),arms=arms)
 _,packet=branch()
 return packet,len(stats),min(stats)
def oldtest(ij):
 def rec(force=(),pairs=()):
    s=c.LP(ij,force)
    if s[0]>=5e-7:return True
    v=[p for d,p in s[3] if set(ij).isdisjoint(p) and p in orig and p not in pairs]
    if not v:return False
    p=v[0]
    return all(rec(force+(k,),pairs+(p,))for _,_,k in c.lookup[p])
 return rec()
if __name__=="__main__":
    B,_=selected()
    # Discovery only. Exact replay, not LP status, decides all outcomes.
    packets=[]
    for ij in B:
        p,n,s=test(ij)
        packets.append(p)
        print(ij,n,s,round(time.process_time(),2),flush=True)
    data=dict(table=list(ids)[len(T):],packets=packets)
    Path(sys.argv[1]).write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(time.process_time(),resource.getrusage(0).ru_maxrss)

