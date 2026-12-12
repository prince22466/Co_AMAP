"""Directional-load diagnostics. Build weights using a dual LP; replay by integers only.
Rows hold a particular assigned separating normal and the S13 bearings.
The contact-independent role exclusion is in load.py, not here.
"""
from load import *
def rows():
    m=[]
    # h and coefficients use scale 2*S*S. Lower each support by 1e-18.
    for i in range(229):
        for k in (0,1):
            v=2*S*S
            for sign in (-1,1):
                m.append((i,-1,k,{i*2+k:sign*v},v if sign<0 else 0,2*S*(H[i]-10000)))
    for i,j in combinations(range(229),2):
        if sat(i,j)>2*S*S//100:continue
        X,Y=sub(P[j],P[i]);a,b=U[i];c,d=U[j]
        axes=[(a,b),(-b,a),(c,d),(-d,c)]
        def v(k):return dot(axes[k],(X,Y))
        k=max(range(4),key=lambda q:abs(v(q)))
        z=2*S if v(k)>=0 else -2*S
        u,w=[h*z for h in axes[k]]
        rhs=S*S+abs(a*c+b*d)+abs(a*d-b*c)-20000*S
        m.append((i,j,k,{i*2:-u,i*2+1:-w,j*2:u,j*2+1:w},0,rhs))
    return m
def keep(mode,i,j):
    if mode=='mixed':return True
    block=B if mode=='only26' else G
    return i not in block and j not in block
def suggest(m,mode):
    import numpy as np
    from scipy.optimize import linprog
    Q=[k for k,z in enumerate(m)if keep(mode,*z[:2])]
    M=np.zeros((459,len(Q)));h=[];b=[];scale=2*S*S
    for z,k in enumerate(Q):
        i,j,a,row,cost,rhs=m[k]
        for x,t in row.items():M[x,z]=t/scale
        M[-1,z]=cost/scale
        h.append(-rhs/scale)
        b.append((.1 if mode=='mixed' and (i,j)==(159,160) else 0,None))
    T=linprog(h,A_eq=M,b_eq=np.r_[np.zeros(458),1.],bounds=b,method='highs',options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
    return [[k,round(float(x)*10**13)]for k,x in zip(Q,T.x)if x>1.e-12]
def check(m,mode,terms):
    total=cap=0;z=Counter();links=[]
    for k,w in terms:
        assert type(w)==int and w>0
        i,j,a,row,cost,h=m[k]
        assert keep(mode,i,j)
        for t,v in row.items():z[t]+=v*w
        total+=w*h;cap+=w*cost
        links.append((i,j,a,w))
    # Bound residual coefficients using 0<=x_i,y_i<=width. The per-row RHS
    # reduction covers normal and support errors for width <=16.
    need=F(total,cap+sum(max(0,x) for x in z.values()))
    assert W<need<16
    if mode=='mixed':assert any(i==159 and j==160 and w>=10**11 for i,j,k,w in links)
    print(mode,len(links),float(need),[(i,j,w/10**13)for i,j,k,w in links if i in G and j in B])
    return dict(terms=terms,weights=links,held_lower=float(need))
if __name__=='__main__':
    dest=Path(sys.argv[1]);f=dest/'stress.json'
    m=rows();prior=None if '--write'in sys.argv else json.loads(f.read_text())
    out={mode:check(m,mode,suggest(m,mode) if prior==None else prior[mode]['terms'])for mode in ('mixed','only26','only28')}
    s=json.dumps(out,sort_keys=True,indent=2)+'\n'
    if prior==None:f.write_text(s)
    else:assert s==f.read_text()

