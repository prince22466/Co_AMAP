"""Lossless construction of V82 network-flow LP: same variables/arc order,
costs, constraints and HiGHS settings. Read-only bounded topology cache."""
import numpy as np
from functools import lru_cache
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

@lru_cache(maxsize=3)
def topology(n,K,C,state):
    maxcap=min(8,C+2);width=2*n+1;nodes=K*width+1;sink=nodes-1
    ix=np.arange(n);U=np.arange(K)[:,None]*width+ix
    E=np.broadcast_to(np.arange(K)[:,None]*width+n,(K,n))
    V=U+n+1
    nxt=U+width;nxt[-1]=sink
    uu=[U,U,U,U,E,E,E,V,V]
    vv=[V,E,E,E,V,V,V,nxt,nxt]
    caps=[maxcap,1.,1.,max(0,maxcap-2),1.,1.,max(0,maxcap-2)]
    if state:
        uu.append(V);vv.append(nxt);caps += [1.,max(0,C-1),maxcap-C]
    else:caps += [C,maxcap-C]
    # Original sequential arcs: t, block, room.
    u=np.stack(uu,axis=1).ravel();v=np.stack(vv,axis=1).ravel()
    upper=np.broadcast_to(np.asarray(caps,float)[None,:,None],(K,len(caps),n)).ravel().copy()
    ids=np.arange(len(u))
    A=coo_matrix((np.r_[np.ones(len(u)),-np.ones(len(u))],(np.r_[u,v],np.r_[ids,ids])),shape=(nodes,len(u))).tocsr()
    tail=(K-1)*len(caps)*n+7*n+ix
    tail3=tail+n if state else None;tail2=tail+((2 if state else 1)*n)
    bounds=np.column_stack((np.zeros(len(u)),upper))
    return A,u,v,upper,bounds,tail,tail2,tail3,nodes,sink

def fast_solve(self,C,penalty,extra,margin=False):
    n=self.n;K=len(self.N);P=np.stack(self.P);state=self.state_weight>0
    A,u,v,upper,bounds,tail,tail2,tail3,nodes,sink=topology(n,K,C,state)
    cost=np.zeros((K,10 if state else 9,n),float)
    L=np.log(P)
    for i,sign in enumerate((-1,1)):
        p1=L[:,:,2+sign];p2=L[:,:,2+2*sign];c1=L[:,:,2]-p1+penalty;c2=p1-p2+penalty
        avg=(c1+c2)*.5;bad=c2<c1;c1=np.where(bad,avg,c1);c2=np.where(bad,avg,c2)
        cost[:,1+3*i]=c1;cost[:,2+3*i]=c2;cost[:,3+3*i]=np.maximum(c2+4,4.)
    if state:
        for t in range(K):
            st=self.Pstate[t]/max(1,self.state_count[t])*min(6.,self.state_count[t]**.5)*self.state_weight
            cost[t,7]=st;cost[t,8]=np.maximum(st,0.)
    cost[:,-1]=extra;cost=cost.ravel()
    # Malformed evidence must abstain before either solver sees an invalid objective.
    if not np.isfinite(cost).all():return None
    bal=np.zeros(nodes);bal[sink]=-self.N[-1];bal[np.arange(K)*(2*n+1)+n]=np.diff(np.r_[0,self.N])
    res=_v82_try_network(self,cost,A,bal,bounds,u,v,upper,nodes)
    if res is None:
        self._v82_last_solver='highs'
        res=linprog(cost,A_eq=A,b_eq=bal,bounds=bounds,method='highs',options={'time_limit':1.})
    if not res.success:return None
    x=res.x[tail]+res.x[tail2]+(0. if tail3 is None else res.x[tail3]);y=np.rint(x)
    if np.max(abs(x-y))>1.e-5 or int(y.sum())!=self.N[-1] or np.any(y<0):return None
    if margin:
        dual=res.eqlin.marginals;reduced=cost-dual[u]+dual[v]
        forward=res.x<upper-1.e-6;back=res.x>1.e-6
        uu=np.r_[u[forward],v[back]];vv=np.r_[v[forward],u[back]];ww=np.maximum(0.,np.r_[reduced[forward],-reduced[back]])
        keys=uu.astype(np.int64)*nodes+vv;order=np.argsort(keys);keys=keys[order];ww=ww[order];start=np.r_[0,np.flatnonzero(np.diff(keys))+1];k=keys[start];w=np.minimum.reduceat(ww,start)
        residual=coo_matrix((w,(k//nodes,k%nodes)),shape=(nodes,nodes)).tocsr()
        dist=dijkstra(residual,directed=True,indices=sink);revdist=dijkstra(residual.T.tocsr(),directed=True,indices=sink)
        gap=np.zeros(n)
        for i in range(n):
            edges=[tail[i],tail2[i]]+([]if tail3 is None else [tail3[i]])
            if y[i]==0:cmin=min([max(0.,reduced[e])+dist[u[e]] for e in edges if forward[e]]or[50.])
            else:cmin=min([max(0.,-reduced[e])+revdist[u[e]]for e in edges if back[e]]or[50.])
            gap[i]=np.clip(cmin,0.,50.)
        self.margin=gap
    return y.astype(int)
