"""Lossless reductions on each chosen affine model, not an angle search."""
from model import *
from pathlib import Path
from collections import defaultdict, Counter

BOARD2='196b5241d1b76e0f1676dbd034d1f68c87f33382'
PREVIOUS=Path(__file__).resolve().parent.parent/'weighted901'
MANIFEST='cc873b10c17ec36336c1dfdd4c706607fb9e59aef36a97e04cc8c1c289b85eea'
def prior():
    ck=PREVIOUS/'checksums.txt'
    assert sha(ck.read_bytes())==MANIFEST
    for line in ck.read_text().splitlines():
        h,f=line.split();assert sha((PREVIOUS/f).read_bytes())==h

def pair_toy():
    from transfer_patch import serialize
    m=Model('real',serialize(np.array([[-.5,0.,0.],[.5,0.,0.]])))
    # Model('real') allocates source units on a fixed denominator K;
    # shift only wall RHSs by the difference in the half-width.
    old=m.w;m.w=F('1.99');m.label='pair'
    change=(m.w-old)*m.K/2
    assert change.denominator==1
    m.walls=[(p,co,b+int(change),n)for p,co,b,n in m.walls]
    return m

def polar(kind):
    return dict(diagnostic=0,unbounded=0,relaxed=1,sufficient=-1)[kind]

def matrix(raw,K,live):
    col_index={k:j for j,k in enumerate(live)}
    L=[];C=[];a=[];b=[];k=len(live)
    for idx,(co,rhs)in enumerate(raw):
        for j,c in co:
            if c:L.append(idx);C.append(col_index[j]);a.append(c/S)
        L.append(idx);C.append(k);a.append(-1.);b.append(rhs/K)
    return coo_matrix((a,(L,C)),shape=(len(b),k+1)).tocsr(),np.array(b)

def balanced(pool,fold,rows):
    """Return exact positive corner weights with zero collapsed slopes."""
    if len(pool)==1:
        assert all(not a or j not in fold for j,a in rows[pool[0]][0])
        return [(pool[0],F(1))]
    bykey={}
    for idx in pool:
        v=tuple((j,c)for j,c in rows[idx][0]if j in fold)
        bykey[v]=idx
    if not next(iter(bykey)):
        return [(pool[0],F(1))]
    axes=sorted(set(j for x in bykey for j,_ in x));states=[]
    for j in axes:
        val=[dict(x)[j]for x in bykey]
        l,r=min(val),max(val);assert l<=0<=r
        states.append([(0,F(1))] if not l or not r else [(l,F(r,r-l)),(r,F(-l,r-l))])
    result=[]
    for vals in itertools.product(*states):
        key=tuple((j,o[0])for j,o in zip(axes,vals))
        result.append((bykey[key],math.prod(v[1]for v in vals)))
    assert sum(v for i,v in result)==1
    return result

class Reduction:
    def __init__(self,m,a,kind,full=False):
        self.m=m;self.kind=kind;self.full=full
        offsets=polar(kind)*m.R
        groups=defaultdict(list);self.rows=[];bounds=[]
        for p,co,b,n in m.rows(a):
            k=len(self.rows)
            pos=tuple((j,c) for j,c in co if j%3!=2 and c)
            groups[pos].append(k)
            b+=n*offsets
            g=sum(abs(c)*m.bound[j]for j,c in co)
            bounds.append((-g-b,g-b))
            self.rows.append((co,b))
        self.old_live=list(range(3*m.n))
        self.A0,self.b0=matrix(self.rows,m.K,self.old_live)
        self.L=None;self.pinned=None
        if full:
            self.red=self.rows;self.fold=set()
            self.mapping=[[(k,F(1))]for k in range(len(self.rows))]
            self.live=self.old_live
            self.A,self.b=self.A0,self.b0
            self.ngroups=len(groups)
            return
        if kind!='unbounded':
            self.L,self.pinned=max((z[0],i)for i,z in enumerate(bounds))
            groups={key:ids for key,ids in groups.items() if self.pinned in ids or max(bounds[i][1]for i in ids)>self.L}
        self.ngroups=len(groups)
        self.fold=set(range(2,3*m.n,3))
        for ids in groups.values():
            # Cartesian products: on this block the rows with minimum
            # RHS are exactly all joint maximizers at zero angle.
            low=min(self.rows[i][1]for i in ids)
            slopes=defaultdict(list)
            for i in ids:
                co,b=self.rows[i]
                if b==low:
                    for j,c in co:
                        if j%3==2:slopes[j].append(c)
            for j,vals in slopes.items():
                if min(vals)>0 or max(vals)<0:self.fold.discard(j)
        self.live=[j for j in self.old_live if j not in self.fold]
        self.red=[];self.mapping=[]
        for ids in groups.values():
            agg=defaultdict(list)
            for i in ids:
                key=tuple((j,c)for j,c in self.rows[i][0]if j not in self.fold and c)
                agg[key].append(i)
            for key,seq in agg.items():
                rhs=min(self.rows[i][1]for i in seq)
                matches=[i for i in seq if self.rows[i][1]==rhs]
                lifts=balanced(matches,self.fold,self.rows)
                self.red.append((key,rhs));self.mapping.append(lifts)
        self.A,self.b=matrix(self.red,m.K,self.live)

    def brief(self):
        return dict(original=[*self.A0.shape,int(self.A0.nnz)],reduced=[*self.A.shape,int(self.A.nnz)],
            eliminated=len(self.fold),kept_groups=self.ngroups,
            floor=None if self.L is None else str(F(self.L,self.m.K)),anchor=self.pinned,
            structure=sha(str((self.live,self.red,self.mapping)).encode()))

    def expand(self,v):
        x=np.zeros(len(self.old_live)+1)
        x[self.live]=v[:-1];x[-1]=v[-1]
        return x

    def lift(self,weights):
        w=defaultdict(F)
        for k,r in weights.items():
            assert isinstance(r,int) and r>0
            for i,q in self.mapping[k]:w[i]+=r*q
        unit=math.lcm(*(v.denominator for v in w.values()))
        z={i:int(v*unit)for i,v in w.items()}
        assert sum(z.values())==unit*sum(weights.values())
        # Test all transformed columns against original unrounded integers.
        a=Counter();b=0
        for ws,rows,scale in ((z,self.rows,1),(weights,self.red,-unit)):
            for idx,lam in ws.items():
                co,rhs=rows[idx];b+=scale*rhs*lam
                for j,v in co:a[j]+=v*scale*lam
        assert b==0 and not any(a.values())
        return z,unit
