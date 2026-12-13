from system190 import *
from scipy import optimize,sparse
import time,resource
L=139;N=10**9;g=796215191
def vec(z):
 return [139*(x+69)+y+69 for x,y in z]
def vals(M,U):
    ids=[];thresholds=[]
    x,y=np.meshgrid(np.arange(-69,-10),np.arange(-69,31),indexing='ij')
    a=x[(x+y)%2==0];b=y[(x+y)%2==0]
    for S,t in [(s,g)for s in M]+[(s,N)for s in U]:
        dx,dy=zip(*S)
        live=(a+max(dx)<=69)&(b+max(dy)<=69)&(b+min(dy)>=-69)
        if t==N:
            h=65.5 if max(dx)==9 and max(dy)-min(dy)==9 else 63.14 if len(S)==50 else 63.
            live&=(abs(a+sum(dx)/len(dx))<=h)&(abs(b+sum(dy)/len(dy))<=h)
        T=np.full((live.sum(),50),L*L,dtype=np.int16)
        T[:,:len(S)] = (a[live,None]+69)*139+(b[live,None]+69)+np.array(dx)*139+np.array(dy)
        ids.append(T);thresholds.append(np.full(len(T),t,dtype='int32'))
    for s in seeds():
        T=np.full((1,50),L*L,dtype=np.int16)
        T[0,:len(s)]=vec(s)
        ids.append(T);thresholds.append(np.full(1,N,dtype='int32'))
    D=np.vstack(ids);P=np.concatenate(thresholds)
    print('t',time.process_time(),'shape',D.shape,'mem',resource.getrusage(0).ru_maxrss)
    return D,P
def inv(D):
    # compressed row indices
    q=dots(D)
    return q
def dots(D):
    return sparse.csr_matrix((np.ones(D.size,dtype=np.int8), D.ravel().astype('int32'), np.arange(0,D.size+1,50,dtype='int32')),shape=(len(D),L*L+1)).tocsc()
def test(G,D,P,F,J,h=12):
    W=np.r_[G[0].ravel(),0]
    cand=np.array(vec(J),np.int32)
    a,b=np.array(J).mean(axis=0)
    cx,cy=int(round(a)),int(round(b))
    assert cx+h<=-11 and cy+h<=30-12
    shell=[(x,y)for x in range(max(-69,cx-h),cx+h+1)for y in range(max(-69,cy-h),cy+h+1)if (x+y)%2==0 and(x,y)not in J]
    H=np.array(vec(shell),np.int32)
    forb=np.zeros(len(D),np.uint8)
    for k in H:forb[F.indices[F.indptr[k]:F.indptr[k+1]]]=1
    for k in cand:forb[F.indices[F.indptr[k]:F.indptr[k+1]]]=0
    ii=np.nonzero(forb)[0]
    # candidate reduction
    V=D[ii];balance=np.maximum(0,W[V].sum(axis=1)-np.where(P[ii]==g,843598253,P[ii]))
    if balance.min()<0:print('low',balance.min(),P[ii[balance.argmin()]], V[balance.argmin()]); assert balance.min()>=0
    costs=W[H]/1e9
    lookup=np.full(L*L+1,-1,dtype='int32');lookup[H]=np.arange(len(H));pos=lookup[V];idx=np.nonzero(pos>=0);A=sparse.csr_matrix((np.ones(len(idx[0])),(idx[0],pos[idx])),shape=(len(ii),len(H)))
    # active constraint solve iteratively
    bet=balance/1e9
    active=np.argsort(bet)[:min(600,len(ii))]
    for r in range(52):
        opt=optimize.linprog(-np.ones(len(H)),A_ub=A[active],b_ub=bet[active],bounds=list(zip(costs*0-.4,costs)),method='highs-ds',options={'threads':1})
        assert opt.success
        z=A@opt.x-bet
        if z.max()<1e-7: break
        bad=np.flatnonzero(z>1e-8)
        fix=bad[np.argsort(-z[bad])[:600]]
        active=np.r_[active,fix]
    marg=(186*N+W[cand].sum()+3*g-W.sum())/1e9-opt.fun
    if verbose:print('idx',E.index(J),'h',h,'rows',len(ii),'variable',len(H),'steps',r,'nz',sum(abs(opt.x)>1e-7),'value',round(-opt.fun,6),'release',round(marg,6),'res',round(z.max(),6),'t',round(time.process_time(),2),flush=True)
    # A per-point reserve makes the inequality checkable in integers.
    y=np.floor(opt.x*1e9).astype('int64')-200
    assert (A@y-balance).max()<=0, (E.index(J),h,z.max())
    assert (y-W[H]).max()<=0
    return {int(i):int(j) for i,j in zip(H,y)},int(W[cand].sum()+y.sum())

verbose=False
if __name__=='__main__':
    M,U,E=prepare()
    D,P=vals(M,U);F=inv(D)
    from pathlib import Path
    dest=Path(sys.argv[1])
    tab={}
    for j in [9]+list(range(10,len(E))):
        for h in ([13,14,16]if j==9 else [6,7,8,9,10,11]):
            y,m=test(G,D,P,F,E[j],h)
            if m>843610000:break
        print(j,h,m,'time',round(time.process_time(),2),flush=True)
        if m<=843598252:raise RuntimeError('No feasible charge')
        tab[j]=y
        dest.write_text(json.dumps(tab,separators=(',',':'))+'\n')
    print('peak',resource.getrusage(0).ru_maxrss)

