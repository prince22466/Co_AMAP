"""Two-exception preflight n295. From temp8/ run with -B and assertions enabled."""
import sys,json,hashlib,subprocess,tempfile,io,itertools
from contextlib import redirect_stdout
from pathlib import Path
assert __debug__
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
from autoresearch.temp8.dotty_1.astra63_inversebound295 import replay as old
from geometry295 import *
from decimal import Decimal as Dec,localcontext
from collections import Counter

from collections import defaultdict

def control(labels,ids):
    with localcontext()as ctx:
        ctx.prec=52
        rows=[]
        rev={i:d for d,i in labels.items()}
        for i,(x,y,a) in enumerate(old.base):
            x=Dec(x)*Dec('1.00030')
            y=Dec(y)*Dec('1.00030')
            a=Dec(a)
            if i==0 and 0 in ids:a+=Dec('.00042')
            if 174 in ids:
                if i<174 and y>8:y+=Dec('.0045')
                if i==174:y+=Dec('.0013')
            if i<174:
                if i in ids:assert Dec('.0002')<abs(a)<Dec('.001')
                else: assert abs(a)<=Dec('.0002')
            else:
                assert old.sm(abs(old.rat(a)-old.pi2/2),'.004')
                X,Y=D[rev[i]]
                if i not in ids:assert max(abs(x*M-X),abs(y*M-Y))<29999
                else: assert all(max(abs(x*M-u),abs(y*M-v))>30001 for u,v in D)
            rows.append((str(x),str(y),str(a)))
    return old.physical(rows,'17.693042929357346')

def charged():
 cert=json.loads((old.here/'dual.json').read_text())
 stats=dual(cert)
 assert stats['numerator']==1175536000904 and stats['denominator']==4000000000 and stats['terms']==1904
 for i in range(V):
    if i<K:
        x,y=D[i];print(x,x,y,y,weights[i])
    else:
        ii,jj=divmod(i-K,L)
        print(*breaks[ii:ii+2],*breaks[jj:jj+2],weights[i])
 for i,j,d,w in cert['cliques']:
    nodes=clique(i,j,d)
    for m in images:print(w,len(nodes),*[m[k]for k in nodes])
 assert len(old.saturated())==6
 for p,q in old.phases():
    pts=[(x,y)for x in old.levels(p)for y in old.levels(q)]
    h=[sum(abs(x-a)+abs(y-b)<R for x,y in pts) for a,b in D]
    assert max(h)<=2
    print(sum(max(0,h[j]-1)for j in holes))
    for a,b in pts:print(a,b)

banks=[(x,y,6 if x==y else 11)for x in [1,-1]for y in [1,-1]]
def own(x,y):
 return [(i,(C-x*s)//Z,(C-y*t)//Z)for i,(s,t,n)in enumerate(banks)if (C-x*s)//Z+(C-y*t)//Z<n]
def spill():
 breaks=sorted({s*(C-i*Z)for s in [-1,1]for i in range(12)})
 segs=[(x,x) for x in breaks]+list(zip(breaks,breaks[1:]))
 check=[]
 def cert(x,y,a):
    rg=[d for d in a if max(0,D[d][0]-x[1]-Z//2,x[0]-D[d][0]-Z//2)+max(0,D[d][1]-y[1]-Z//2,y[0]-D[d][1]-Z//2)<R]
    if len(rg)<2:return False
    ck=[d for d in rg if max(0,D[d][0]-x[0]-Z//2,x[1]-D[d][0]-Z//2)+max(0,D[d][1]-y[0]-Z//2,y[1]-D[d][1]-Z//2)<R]
    if len(ck)>=2:
        touch=lambda i,j:2*abs(UV[i][0]-UV[j][0])+abs(UV[i][1]-UV[j][1])==2
        if any(touch(i,j)for i,j in itertools.combinations(ck,2))and(len(ck)>3 or max(x[1]-x[0],y[1]-y[0])<500000):
            check.append((x,y,tuple(sorted(ck))));return True
    if max(x[1]-x[0],y[1]-y[0])<100:return False
    if x[1]-x[0]>y[1]-y[0]:
        m=sum(x)//2
        return cert((x[0],m),y,rg) and cert((m,x[1]),y,rg)
    m=sum(y)//2
    return cert(x,(y[0],m),rg) and cert(x,(m,y[1]),rg)
 unresolved=0
 for a,b in itertools.product(segs,repeat=2):
    if not own(sum(a)//2,sum(b)//2):
        if not cert(a,b,core.copy()):
            print(a,b);unresolved+=1
 assert not unresolved;return check
def groups(check):
 from collections import defaultdict
 out=defaultdict(list)
 for x,y,g in check:
  if len(g)==2:out[g].append((x,y))
 for k,v in out.items():
  c=tuple((min(q[j][0]for q in v),max(q[j][1] for q in v))for j in [0,1])
  yield k,c,len(v)




def feasible(k,A):
 def cmp(x,y):return max(max(t[1]-u[0],u[1]-t[0]) for t,u in zip(x,y))>=Z
 can=[v for v in A[k]if any(cmp(v,u)for u in A[k])]
 bins=defaultdict(list)
 for x,y in can:
  found=False
  for r,(s,t,n) in enumerate(banks):
    a=(C-max(s*x[0],s*x[1]))//Z;b=(C-max(t*y[0],t*y[1]))//Z
    c=(C-min(s*x[0],s*x[1]))//Z;d=(C-min(t*y[0],t*y[1]))//Z
    if a+b==n and (a,b)==(c,d):
      bins[r,a,b].append((x,y));found=True;break
  if not found:bins['X'].append((x,y))
 return {r:tuple((min(q[j][0]for q in v),max(q[j][1] for q in v))for j in [0,1]) for r,v in bins.items()}



def run(name,buf):
    with tempfile.TemporaryDirectory()as tmp:
        exe=Path(tmp)/name
        subprocess.run(['g++','-std=c++17','-O3',str(here/(name+'.cpp')),'-o',str(exe)],check=True)
        return subprocess.run([str(exe)],input=buf,text=True,stdout=subprocess.PIPE,check=True).stdout
def sharings():
    s=io.StringIO()
    with redirect_stdout(s):charged()
    results=run('charge',s.getvalue())
    rows=[list(map(int,l.split()))for l in results.splitlines()]
    stats=dict(zip(['boxes','short','universal_union','conditional_intact_extra_marker','extra_marker_universal','mandatory_missing','remaining_clean','survive','double_charge_restored'],rows[0]))
    m,short,dual_cost,intact,deficit,forced,clean,rem,shared=rows[0]
    assert m==96*96 and sum(rows[1])==m
    assert m*(m-1)//2==short+dual_cost+deficit+forced+rem
    assert 0<clean<rem and shared>0
    stats['per_box_weight_histogram_bins_0.025']=rows[1]
    return stats
def test(labels):
    t=spill()
    assert len(t)==12347
    pairs=sorted(groups(t))
    assert len(pairs)==42
    size=max(b-a for k,c,n in pairs for a,b in c)
    assert size<Z
    assert all(any(all(abs(UV[j][q])==7 for j in k)for q in range(2))for k,c,n in pairs)
    sets=defaultdict(list)
    for x,y,k in t:
        if len(k)==2:
            for d in core-set(k):sets[tuple(sorted((*k,d)))].append((x,y))
        if len(k)==3:sets[k].append((x,y))
    keep=sorted(k for k,v in sets.items() if any(max(b for a,b in u)-min(a for a,b in u)>=Z for u in zip(*v)))
    assert len(keep)==30
    q=io.StringIO()
    idx=sorted(core)
    with redirect_stdout(q):
        for i in idx:print(*D[i])
        for k,c,n in pairs:print(*[idx.index(i)for i in k],*c[0],*c[1])
        for k in keep:
            cells=feasible(k,sets)
            assert len(cells)==2 and 'X' not in cells
            print(*[idx.index(i)for i in k],*[a for s in sorted(cells)for t in cells[s]for a in t])
    answer=run('bound',q.getvalue())
    rows=[list(map(int,s.split()))for s in answer.splitlines()]
    assert len(rows)==366 and all(j[0]==i and len(j)==10 and j[-1]==0 for i,j in enumerate(rows))
    sums=[]
    for a,b in [(0,174),(174,294),(294,336),(336,366)]:
        sub=rows[a:b]
        sums.append(dict(cases=b-a,boxes=sum(j[4]for j in sub),single_leaves=sum(j[5]for j in sub),max_leaves=max(j[5] for j in sub),long_pairs=sum(j[6]for j in sub),pair_nodes=sum(j[7]for j in sub),max_depth=max(j[8]for j in sub)))
    return dict(banks=banks,spill_nodes=len(t),spill_cardinality=sorted(Counter(len(v)for x,y,v in t).items()),max_spill_span=size,triples_with_sector=len(sets),
                pairs=[[labels[j]for j in k]for k,c,n in pairs],triples=[[labels[j]for j in k]for k in keep],
                input_sha=hashlib.sha256(q.getvalue().encode()).hexdigest(),output_sha=hashlib.sha256(answer.encode()).hexdigest(),stages=sums)
if __name__=='__main__':
    labels=old.inscribed()
    cert=old.here/'dual.json'
    stats=dual(json.loads(cert.read_text()))
    pos=[dict(off=list(ids),test=control(labels,ids))for ids in [(0,),(174,),(0,174)]]
    result=dict(pins=old.pins,dual=stats,dual_sha=old.sha(cert),positive=pos,interval_scale=old.K,integer_scale=M,stats=sharings(),paired=test(labels))
    f=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
    f.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(old.sha(f))
    print(result['stats']);print(result['paired']['stages'])
