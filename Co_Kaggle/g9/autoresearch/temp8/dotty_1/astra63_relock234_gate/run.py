"""Prescreen using one fixed support chart, one omitted contact per LP."""
from .freeze import *
FROZEN_DIGEST='967e32cefb862b61e1fb8d62051724dd0621caff99bfe01a96be78ade81b451d'
DEMAND=15799554978 # ceil(material*1e9)
EXCEED=15804554978 # > S13, in nanounits
def rows():
    H=nrm.copy();H[FIRST]=ax[FIRST,CHOICE]
    # Matrix V x >= rhs. No positive numerical clearance imposed.
    M=np.arange(2*N).reshape(N,2);I=np.arange(K);R=np.arange(2*N)
    i=np.r_[np.repeat(I,4),K+R,K+2*N+R,K+2*N+R,np.repeat(FIX,4)]
    j=np.r_[np.c_[M[p],M[q]].flatten(),R,R,np.full(2*N,2*N),M[p[FIRST]],M[q[FIRST]]]
    v=np.r_[np.c_[-H,H].flatten(),np.ones(2*N),-np.ones(2*N),np.ones(2*N),nrm[FIRST],-nrm[FIRST]]
    rhs=np.r_[lens,np.tile(np.repeat(height,2),2),FLIP-lens[FIRST]]
    return coo_matrix((v,(i,j)),shape=(FIX+1,2*N+1)).tocsr(),rhs
def inequalities(d):
    t=A[:,:2].ravel()
    return list(zip(t-d/100,t+d/100))+[(0.,None)]
def force(weights,omit,drift):
    # All operations below use integer coefficients on normalized physical
    # centers and width. A support of the donor with rounded normal has at
    # most 2*16*5.1e-12 projection error; MARGIN/SCALE=1e-8 per row.
    assert 0<drift<=85
    demand=den=0
    residual=[[0,0]for i in range(N)]
    ids=[u for u,v in weights]
    assert ids==sorted(set(ids)) and omit not in ids
    for t,mult in weights:
        assert type(mult)is int and mult>0 and 0<=t<=FIX
        if t==FIX or t<K:
            k=FIRST if t==FIX else t
            j=CHOICE if k==FIRST and t!=FIX else owner[k]
            x,y,h=support(k,j)
            if t==FIX:x,y,h=-x,-y,SCALE//100-h
            demand+=mult*(h-MARGIN)
            for a,n in enumerate((x,y)):
                residual[p[k]][a]-=mult*n
                residual[q[k]][a]+=mult*n
        else:
            side=(t-K)//(2*N);i,a=divmod((t-K)%(2*N),2)
            residual[i][a]+=mult*SCALE*(1-2*side)
            den+=side*mult*SCALE
            demand+=mult*(wall(i)-MARGIN)
    assert den>0
    charge=0;radius=drift*SCALE//100+1
    for i,rs in enumerate(residual):
        for a,v in enumerate(rs):
            center=rounded(A[i,a])
            lo=max(0,center-radius);hi=min(16*SCALE,center+radius)
            charge+=v*(hi if v>0 else lo)
    numerator=demand*SCALE-charge
    denominator=den*SCALE
    floor=numerator*10**9//denominator
    assert floor<16*10**9
    return dict(numerator=numerator,denominator=denominator,nanofloor=floor)
def classify(weights,k):
    primary=force(weights,k,PRIMARY)
    check=force(weights,k,DIAGNOSTIC)
    return dict(primary=primary,diagnostic_85=check,
                primary_no_material=primary['nanofloor']>=DEMAND,
                primary_no_S13=primary['nanofloor']>=EXCEED,
                diagnostic_only_no_S13=check['nanofloor']>=EXCEED)
def run(out):
    out.mkdir(exist_ok=True,parents=True)
    spec=freeze()
    assert dump(out/'freeze.json',spec)==FROZEN_DIGEST
    V,rhs=rows()
    result=dict(freeze=FROZEN_DIGEST,screens=[])
    for trial in spec['menu']:
        k=trial['k'];ids=np.flatnonzero(np.arange(FIX+1)!=k)
        z=linprog(np.r_[np.zeros(2*N),1.],A_ub=-V[ids],b_ub=-rhs[ids],
                  bounds=inequalities(PRIMARY),options=OPTS)
        assert z.success
        weights=[[int(t),rounded(w)]for t,w in zip(ids,-z.ineqlin.marginals)if rounded(w)>0]
        record=classify(weights,k)
        record.update(id=k,pair=named(k),relaxation=z.fun,weights=weights,
                      motion_shadow=float(abs(z.upper.marginals).sum()+abs(z.lower.marginals).sum()))
        result['screens'].append(record)
        print(named(k),'LP',z.fun,'primary floor',record['primary']['nanofloor'],
              'diagnostic .85',record['diagnostic_85']['nanofloor'],'center shadow',record['motion_shadow'])
    print('gate',dump(out/'receipt.json',result),'CPU',process_time()-tick)
def verify(out):
    spec=freeze()
    assert sha(out/'freeze.json')==FROZEN_DIGEST and spec==json.loads((out/'freeze.json').read_text())
    res=json.loads((out/'receipt.json').read_text())
    assert res['freeze']==FROZEN_DIGEST and [s['pair']for s in res['screens']]==TARGET_PAIRS
    for v,row in zip(spec['menu'],res['screens']):
        assert row['id']==v['k']
        proof=classify(row['weights'],v['k'])
        assert all(row[k]==val for k,val in proof.items())
        print(v['pair'],'proof floor',proof['primary']['nanofloor'],'no_material',proof['primary_no_material'],'no_S13',proof['primary_no_S13'])
if __name__=='__main__':
    root=Path(sys.argv[1])if len(sys.argv)>1 and sys.argv[1]!='--verify' else Path(__file__).parent
    if '--verify'not in sys.argv:run(root)
    verify(root)

