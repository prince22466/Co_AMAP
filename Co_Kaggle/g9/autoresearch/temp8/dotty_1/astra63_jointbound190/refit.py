from link import image,idx
from system190 import *
import ctypes
lib=ctypes.CDLL(sys.argv[2])
def pay(E,H,V,w,balance,J,table):
    a0,b0=np.array(J).mean(axis=0)
    h=max(max(abs(x//139-69-a0),abs(x%139-69-b0))for x in H)
    S=set(J);rows=[];q=0
    for j,M in list(table.items())+[(E.index(J),{x:10000000000 for x in H})]:
        for k in range(8):
            x0,y0=image(E[j][0],k)
            if max(abs(x0-a0),abs(y0-b0))>h+42: continue
            U=[image(z,k)for z in E[j]]
            if any(z in S for z in U):continue
            for z in U:rows.append((q,idx(*z),-1000000000000))
            for p,v in M.items():
                x,y=image((p//139-69,p%139-69),k)
                if max(abs(x-a0),abs(y-b0))<=h+14:rows.append((q,idx(x,y),v))
            q+=1
    R=np.array(rows,np.int64)
    assert V.flags.c_contiguous and balance.flags.c_contiguous and H.flags.c_contiguous and w.flags.c_contiguous
    p=lambda t:ctypes.c_void_p(t.ctypes.data)
    lib.restore(len(R),p(R),len(V),p(V),p(balance),len(H),p(H),p(w))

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
    wc=W[H].copy();pay(E,H,V,wc,balance,J,table);costs=wc/1e9
    lookup=np.full(L*L+1,-1,dtype='int32');lookup[H]=np.arange(len(H));pos=lookup[V];idx=np.nonzero(pos>=0);A=sparse.csr_matrix((np.ones(len(idx[0])),(idx[0],pos[idx])),shape=(len(ii),len(H)))
    # active constraint solve iteratively
    bet=balance/1e9
    active=np.argsort(bet)[:min(600,len(ii))]
    for r in range(52):
        opt=optimize.linprog(-np.ones(len(H)),A_ub=A[active],b_ub=bet[active],bounds=list(zip(costs*0-.4,costs)),method='highs-ds',options={'threads':1})
        assert opt.success
        z=A@opt.x-bet
        if z.max()<1e-7:break
        bad=np.flatnonzero(z>1e-8)
        fix=bad[np.argsort(-z[bad])[:600]]
        active=np.r_[active,fix]
    marg=(186*N+W[cand].sum()+3*g-W.sum())/1e9-opt.fun
    if verbose:print('idx',E.index(J),'h',h,'rows',len(ii),'variable',len(H),'steps',r,'nz',sum(abs(opt.x)>1e-7),'value',round(-opt.fun,6),'release',round(marg,6),'res',round(z.max(),6),'t',round(time.process_time(),2),flush=True)
    # A per-point reserve makes the inequality checkable in integers.
    y=np.floor(opt.x*1e9).astype('int64')-200
    if (A@y-balance).max()>0:return {},-1
    assert (y-W[H]).max()<=0
    return {int(i):int(j) for i,j in zip(H,y)},int(W[cand].sum()+y.sum())

verbose=False
M,U,E=prepare()
D,P=vals(M,U);F=inv(D)
start=json.loads((Path(__file__).parent/'debits.json').read_text())
def ratio(j):
   debt=843598253-sum(int(G[0][x+69,y+69])for x,y in E[j])
   return sum(start[str(j)].values())/debt
seq=[9,17,11]+sorted(set(range(9,142))-{9,17,11},key=ratio)
dest=Path(sys.argv[1])
table={};fails=[]
for j in seq:
    for h in ([14]if j==9 else [7,8,9,10,12,14]):
        y,m=test(G,D,P,F,E[j],h)
        if m>843610000:break
    if m<=843598253:
        print('miss',j,m);fails.append(j);continue
    debt=843598253-sum(int(G[0][x+69,y+69])for x,y in E[j])
    table[j]={i:v*(debt+len(y)+1)//sum(y.values()) for i,v in y.items()}
    if j%10==0:print(j,h,m,'time',round(time.process_time(),2),flush=True)
    dest.write_text(json.dumps(table,separators=(',',':'))+'\n')
print('elapsed',time.process_time(),'misses',fails,'peak',resource.getrusage(0).ru_maxrss)

