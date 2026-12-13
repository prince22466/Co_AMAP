"""One fixed reflected trajectory (6,1), W=8.550. No external files or layouts."""
import argparse,csv,gzip,hashlib,itertools,json,math,sys,time
from pathlib import Path
from fractions import Fraction as F
N=90;D=math.lcm(4*29,8*7*90,90);ALL=(1<<90)-1
W=F(171,20);PER_ARM_CPU=100;PER_ARM_NODES=50_000
def need(k,m):
    if not k:raise ValueError(m)
def ids(x):
    while x:
        b=x&-x;yield b.bit_length()-1;x^=b
def z(raw):
    t=raw%D;need(t!=0 and 2*t!=D,'cusp')
    return 2*min(t,D-t),1 if 2*t<D else -1
def sites(i,j):
    u=(4*i+1)*(D//116);v=(8*j+1)*(D//5040)
    out=[]
    for k in range(N):
        a=k*(D//90)+v
        x,ex=z(u+6*a);y,ey=z(a);out.append((x,y,ex*ey))
    need(len({p[1] for p in out})==90,'duplicate')
    return out
def relation(u,v,arm):
    dx=u[0]-v[0];dy=u[1]-v[1];a=u[2] if arm=='orbit' else 1;b=v[2] if arm=='orbit' else 1
    d=max(abs(6*dx+a*dy),abs(-a*dx+6*dy))
    if a!=b:d=max(d,abs(6*dx+b*dy),abs(-b*dx+6*dy))
    t=37 if a==b else 42
    # (W sqrt(37)-7)*d/D ? t, squared with both RHS sides nonnegative.
    s=(171*d)**2*37-(20*(t*D+7*d))**2;need(s!=0,'unexpected equality')
    return s
def graph(P,arm):
    adj=[0]*N
    for a,b in itertools.combinations(range(N),2):
        if relation(P[a],P[b],arm)<0:adj[a]|=1<<b;adj[b]|=1<<a
    return adj
def matching(g):
    free=ALL;out=[]
    while free:
        v=min(ids(free),key=lambda j:((g[j]&free).bit_count(),j));nb=g[v]&free;free^=1<<v
        if nb:
            w=min(ids(nb),key=lambda j:((g[j]&free).bit_count(),j));out.append([v,w]);free^=1<<w
    return out
def independent(g,mask,kind):
    a=mask;r=[]
    while a:
        if kind==0:v=min(ids(a),key=lambda j:((a&g[j]).bit_count(),j))
        elif kind==1:v=min(ids(a),key=lambda j:((a&g[j]).bit_count(),-j))
        else:v=next(ids(a))
        r.append(v);a&=~((1<<v)|g[v])
    return sorted(r)
def cliques(g,mask):
    # Disjoint clique cover in the actual conflict graph (not a positive feasibility claim).
    out=[];a=mask
    while a:
        fit=a;group=[]
        while fit:
            v=max(ids(fit),key=lambda j:((g[j]&fit).bit_count(),-(g[j]&a).bit_count(),-j))
            group.append(v);a^=1<<v;fit&=g[v]
        out.append(group)
    return out
def color(g,mask):
    order=sorted(ids(mask),key=lambda i:((g[i]&mask).bit_count(),i));C=[]
    for v in order:
        for i,k in enumerate(C):
            if k&~g[v]==0:C[i]|=1<<v;break
        else:C.append(1<<v)
    return [list(ids(k)) for k in C]
def solve(g,target,clock,nodes):
    # An uncompleted subtree is explicitly unknown, never a proof.
    def dfs(mask,chosen):
        if nodes[0]>=PER_ARM_NODES or time.process_time()-clock>PER_ARM_CPU:return 'open',None
        nodes[0]+=1
        if len(chosen)>=target:return 'yes',sorted(chosen)
        if mask.bit_count()<target-len(chosen):return 'no',None
        q=cliques(g,mask)
        if len(q)<target-len(chosen):return 'no',None
        v=max(ids(mask),key=lambda j:((g[j]&mask).bit_count(),-j))
        a,r=dfs(mask&~((1<<v)|g[v]),chosen+[v])
        if a!='no':return a,r
        return dfs(mask&~(1<<v),chosen)
    return dfs(ALL,[])
def valid(P,g,m,c,idx):
    need(len(set(sum(m,[])))==2*len(m)and all((g[a]>>b)&1 for a,b in m),'bad matching')
    need(sorted(sum(c,[]))==list(range(N))and all((g[a]>>b)&1 for group in c for a,b in itertools.combinations(group,2)),'bad clique cover')
    need(len(set(idx))==len(idx)and all(not((g[a]>>b)&1)for a,b in itertools.combinations(idx,2)),'overlapping independent labels')
def jsonbytes(obj):return (json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()
def run(arm):
    t0=time.process_time();nodes=[0];regs=[];best=(0,-D,None,None)
    for i,j in itertools.product(range(29),range(7)):
        if time.process_time()-t0>=PER_ARM_CPU:break
        P=sites(i,j);g=graph(P,arm);m=matching(g);count_edges=sum(v.bit_count()for v in g)//2
        # The matching already suffices for many registers; compute inexpensive tighter
        # covers for diagnostic ceilings. Never invoke target branching if cap<65.
        c=min((cliques(g,ALL),color(g,ALL)),key=len)
        hi=min(len(c),N-len(m));idx=max((independent(g,ALL,k)for k in range(3)),key=len);solved={}
        for target in (65,66):
            if len(idx)>=target or hi<target:continue
            state,w=solve(g,target,t0,nodes);solved[str(target)]=state
            if state=='yes':idx=w
            elif state=='no':hi=min(hi,target-1)
            else:break
        valid(P,g,m,c,idx)
        span=max(max(P[k][z]for k in idx)-min(P[k][z]for k in idx) for z in (0,1))
        if (len(idx),-span)>best[:2]:best=(len(idx),-span,[i,j],idx)
        regs.append(dict(register=[i,j],matching=m,clique_cover=c,lower_labels=idx,lower=len(idx),upper=hi,conflict_edges=count_edges,threshold_solver=solved))
    return regs,best,nodes[0],time.process_time()-t0
def witness(arm,best):
    i,j=best[2];P=sites(i,j);b=float(W)-7/math.sqrt(37);h=7/(2*math.sqrt(37));t=math.atan2(1,6)
    return 'square_id,x,y,angle\n'+''.join(f'{k},{h+b*P[v][0]/D:.17g},{h+b*P[v][1]/D:.17g},{(P[v][2] if arm=="orbit"else 1)*t:.17g}\n'for k,v in enumerate(best[3]))
def control():
    P=sites(0,0)
    # First same-negative leg adjacent pair accepted by orbital orientation, rejected
    # by applying the fixed +theta orientations to exactly those same two centers.
    candidates=[(k,k+1)for k in range(N-1)if P[k][2]==P[k+1][2]==-1 and relation(P[k],P[k+1],'orbit')>0>relation(P[k],P[k+1],'fixed')]
    need(candidates,'no planned mechanism control');a,b=candidates[0]
    pos=[k for k in range(N-1)if P[k][2]==P[k+1][2]==1 and relation(P[k],P[k+1],'orbit')>0 and relation(P[k],P[k+1],'fixed')>0]
    need(pos,'positive-leg control')
    rr=lambda x,y,arm:str(relation(P[x],P[y],arm))
    return dict(register=[0,0],negative_leg_labels=[a,b],orbit_integer_sign=rr(a,b,'orbit'),fixed_integer_sign=rr(a,b,'fixed'),
                positive_leg_labels=[pos[0],pos[0]+1],positive_leg_shared_sign=rr(pos[0],pos[0]+1,'orbit'))
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True);sumr={'W':'8.550','denominator':D,'labels':90,'slope':[6,1],'registers':[29,7],
      'offsets':'u=(i+1/4)/29; t=(j+1/8)/(7*90)+k/90; unfolded=(u+6t,t); fold both modulo one','fixture':control(),
      'nominal_cycle_length':'(171/10) sqrt(37)-14','hop_interval_analytic':[1.0001693,1.0001694],'per_arm_cpu_cap':100,'max_DFS_nodes_per_arm':PER_ARM_NODES};timings={}
    for arm in ('orbit','fixed'):
        r,b,n,sec=run(arm);data=jsonbytes(r);(dest/(arm+'.json.gz')).write_bytes(gzip.compress(data,mtime=0));w=witness(arm,b);(dest/(arm+'.csv')).write_text(w)
        sumr[arm]=dict(registers=len(r),best_lower=b[0],best_upper=max(v['upper']for v in r),best_witness_register=b[2],
            matching_size_range=[min(len(v['matching'])for v in r),max(len(v['matching'])for v in r)],
            registers_matching_proves_lt66=sum(len(v['matching'])>=25 for v in r),
            registers_with_upper_below65=sum(v['upper']<65 for v in r),DFS_nodes=n,
            register_data_sha256=hashlib.sha256(data).hexdigest(),witness_sha256=hashlib.sha256(w.encode()).hexdigest());timings[arm]=sec
    sumr['gate']= 'closed-no-register-at-66' if all(sumr[a]['registers']==203 and sumr[a]['best_upper']<66 for a in ('orbit','fixed')) else 'inspect'
    (dest/'orbit_receipt.json').write_text(json.dumps(sumr,indent=2)+'\n');print(json.dumps(sumr,indent=2));print('CPU',timings,file=sys.stderr)
