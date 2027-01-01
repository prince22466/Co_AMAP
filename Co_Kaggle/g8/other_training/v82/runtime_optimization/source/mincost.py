"""Experimental exact-in-objective network optimizer. Not production until
closed-loop parity is established. Successive shortest augmenting paths on
integer residual capacities, with reduced costs and deterministic tie order."""
import heapq
import numpy as np
from numba import njit

@njit(cache=False,fastmath=False)
def network_ssap(u,v,capacity,cost,balance,nodes):
    M=len(u);source=nodes;target=nodes+1;V=nodes+2
    pos=0;neg=0
    for i in range(nodes):
        if balance[i]>0:pos+=1
        if balance[i]<0:neg+=1
    E=M+pos+neg
    tail=np.empty(2*E,np.int64);head=np.empty(2*E,np.int64)
    cap=np.zeros(2*E,np.int64);weight=np.zeros(2*E,np.float64)
    degree=np.zeros(V,np.int64)
    for i in range(M):
        a=2*i;tail[a]=u[i];head[a]=v[i];tail[a+1]=v[i];head[a+1]=u[i]
        cap[a]=int(capacity[i]);weight[a]=cost[i];weight[a+1]=-cost[i]
    k=M;required=0
    for i in range(nodes):
        b=int(balance[i])
        if b>0:
            a=2*k;k+=1;tail[a]=source;head[a]=i;tail[a+1]=i;head[a+1]=source;cap[a]=b;required+=b
        elif b<0:
            a=2*k;k+=1;tail[a]=i;head[a]=target;tail[a+1]=target;head[a+1]=i;cap[a]=-b
    for z in range(2*E):degree[tail[z]]+=1
    off=np.zeros(V+1,np.int64)
    for i in range(V):off[i+1]=off[i]+degree[i]
    edges=np.empty(2*E,np.int64);cursor=off[:-1].copy()
    for z in range(2*E):
        t=tail[z];edges[cursor[t]]=z;cursor[t]+=1
    # Original graph acyclic in increasing public node order, source
    # precedes all and target follows all. Virtual zero root at all nodes.
    pot=np.zeros(V,np.float64)
    for i in range(nodes):
        for j in range(off[i],off[i+1]):
            e=edges[j]
            if cap[e]>0:
                q=head[e]
                if pot[q]>pot[i]+weight[e]:pot[q]=pot[i]+weight[e]
    # Source links zero; all potentials <=0, so reduced costs nonnegative.
    sent=0;iterations=0
    while sent<required:
        dist=np.full(V,np.inf);prev=np.full(V,-1,np.int64)
        dist[source]=0.;heap=[(0.,source)]
        while heap:
            d,x=heapq.heappop(heap)
            if d!=dist[x]:continue
            if x==target:break
            for j in range(off[x],off[x+1]):
                e=edges[j]
                if cap[e]<=0:continue
                q=head[e];rc=weight[e]+pot[x]-pot[q]
                if rc < -1e-7:return False,np.zeros(M),pot[:nodes],iterations
                nd=d+max(0.,rc)
                if nd<dist[q]-1e-12:
                    dist[q]=nd;prev[q]=e;heapq.heappush(heap,(nd,q))
        if not np.isfinite(dist[target]):return False,np.zeros(M),pot[:nodes],iterations
        dt=dist[target]
        for x in range(V):pot[x]+=min(dist[x],dt)
        add=required-sent;x=target
        while x!=source:
            e=prev[x]
            if e<0:return False,np.zeros(M),pot[:nodes],iterations
            add=min(add,cap[e]);x=tail[e]
        x=target
        while x!=source:
            e=prev[x];cap[e]-=add;cap[e^1]+=add;x=tail[e]
        sent+=add;iterations+=1
        if iterations>20000:return False,np.zeros(M),pot[:nodes],iterations
    ans=cap[1:2*M:2].astype(np.float64)
    return True,ans,pot[:nodes],iterations
