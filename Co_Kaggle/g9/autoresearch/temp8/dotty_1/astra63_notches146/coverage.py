"""Outer graph of unrestricted reentries, then a certified incompatibility partition."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from .exchange import P,W,FIXED,verify_inputs,sha

def centers(H,N):
    # The complete square, with final cells rounded out at upper/right walls.
    m=int(np.ceil(W*N));d=.5*np.sqrt(2)/N
    p=(np.arange(m)+.5)/N
    wy=np.minimum(p,W-p)
    clear=np.minimum(wy[None,:],wy[:,None])>=.5-d-1e-8
    for x,y,a in H:
        i=np.where(abs(x-p)<=1.4)[0]
        j=np.where(abs(y-p)<=1.4)[0]
        dx=p[i,None]-x;dy=p[None,j]-y
        u=abs(dx*np.cos(a)+dy*np.sin(a))-.5;v=abs(dx*np.sin(a)-dy*np.cos(a))-.5
        sl=np.ix_(i,j)
        clear[sl]&=np.maximum(u,0)**2+np.maximum(v,0)**2>=(.5-d-1e-8)**2
    return clear

def cover(H,N=40,NA=64,points=None,mask=None):
    xy=(np.argwhere(centers(H,N))+.5)/N if points is None else points
    t=np.arange(NA)*np.pi/(2*NA)
    a=np.pi/(4*NA);p=1/(np.cos(a)+np.sin(a))-1e-8
    c=np.cos(t);s=np.sin(t)
    h=c+s
    active=np.ones((len(xy),NA),bool)
    for X in H:
        r=X[2];cr=np.cos(r);sr=np.sin(r)
        I=np.flatnonzero((abs(xy[:,0]-X[0])<1.42)&(abs(xy[:,1]-X[1])<1.42))
        if not len(I):continue
        d=xy[I]-X[:2];x=d[:,0,None];y=d[:,1,None]
        q=abs(np.cos(r-t))+abs(np.sin(r-t))
        uv=np.maximum(abs(x*c+y*s),abs(x*s-y*c)) +h*(.5/N) - .5*(p+q)
        ab=np.maximum(abs(x*cr+y*sr),abs(x*sr-y*cr))+(abs(cr)+abs(sr))*(.5/N)-.5*(1+p*q)
        active[I]&=np.maximum(uv,ab)>=-1e-8
    if mask is not None:active&=mask
    keep=active.any(1);xy=xy[keep];active=active[keep]
    if mask is not None:return xy,active,None,p,c,s,h,keep
    Q=abs(np.cos(t[:,None]-t[None,:]))+abs(np.sin(t[:,None]-t[None,:]))
    gap=np.array([np.min(Q[q],axis=0) for q in active])
    return xy,active,gap,p,c,s,h
def joint(xy,active,gap,p,c,s,h,N=40):
    edge=np.zeros((len(xy),len(xy)),bool)
    for i in range(0,len(xy),64):
        x=xy[i:i+64,None,0]-xy[None,:,0];y=xy[i:i+64,None,1]-xy[None,:,1]
        m=(abs(x)+1/N)**2+(abs(y)+1/N)**2
        e=m>=2-1e-8
        j,k=np.where((m>=1.-1e-8)&~e)
        for start in range(0,len(j),4000):
            u,v=j[start:start+4000],k[start:start+4000]
            x1=x[u,v,None];y1=y[u,v,None]
            dot=np.maximum(abs(x1*c+y1*s),abs(x1*s-y1*c))+h/N
            e[u,v]=np.any((dot>=.5*p*(1+gap[v])-1e-8)&active[u+i],axis=1)
        edge[i:i+64]=e
    edge|=edge.T
    return edge

def color(edge):
    # If N(i) subset N(j), map i to j. Neighborhoods are open,
    # hence this preserves every edge; there is no edge i-j.
    assert not edge.diagonal().any() and np.array_equal(edge,edge.T)
    piv=np.arange(len(edge))
    representative=piv.copy()
    E=edge;trace=[len(E)]
    while True:
        adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(E,bitorder='little',axis=1)]
        keep=[];mapping=np.empty(len(E),int)
        for i in np.argsort(-E.sum(1),kind='stable'):
            a=adj[i]
            target=next((k for k,j in enumerate(keep) if (a|adj[j])==adj[j]),None)
            if target is None:
                target=len(keep);keep.append(i)
            mapping[i]=target
        if len(keep)==len(E):break
        E=E[keep,:][:,keep];piv=piv[keep];trace.append(len(E))
        representative=mapping[representative]
    assert len(E)==9
    _,labels=np.unique(representative,return_inverse=True)
    for k in range(labels.max()+1):
        ids=np.flatnonzero(labels==k)
        # Recheck the lifted label partition in the original full graph.
        assert not edge[np.ix_(ids,ids)].any()
    assert labels.max()+1==9
    return labels,trace


def cores(E,labels):
    remain=np.arange(len(E))
    while True:
        keep=np.ones(len(remain),bool)
        for k in range(9):
            b=remain[labels[remain]==k]
            keep&=(labels[remain]==k)|E[np.ix_(remain,b)].any(1)
        if keep.all():return remain
        remain=remain[keep]
def arc(xy,act,lab,p,c,s,h,N=40):
    M=len(c)
    X,Y=xy[:,0,None],xy[:,1,None]
    B=np.stack([X*c+Y*s,Y*c-X*s,-X*c-Y*s,X*s-Y*c],axis=2)
    T=np.arange(M)*np.pi/(2*M)
    Q=abs(np.cos(T[:,None]-T[None,:]))+abs(np.sin(T[:,None]-T[None,:]))
    G=.5*p*(1+Q)
    A=act.copy()
    trace=[]
    rejected=0;worst=-1.e6
    for step in range(40):
        hist=[int(A[lab==j].sum()) for j in range(9)]
        trace.append(hist)
        if min(hist)==0:break
        if step and hist==trace[-2]:break
        for j in np.argsort(hist):
            ib,jb=np.where(A&(lab[:,None]==j))
            if not len(ib):break
            # Max support per donor angle along its own four normals.
            best=np.full((M,4),-np.inf)
            np.maximum.at(best,jb,B[ib,jb])
            # Along the angle of the query hypothesis instead.
            tau=np.zeros((M,4))
            for a in range(M):
                tau[a]=np.max(B[ib,a]-G[a,jb,None],axis=0)
            previous=A.copy()
            i,a=np.where(A&(lab[:,None]!=j))
            keep=np.any(tau[a]-B[i,a]+h[a,None]/N>=-1.e-8,axis=1)
            u=i[~keep];v=a[~keep]
            for k in range(0,len(u),500):
                x=u[k:k+500];t=v[k:k+500]
                other=np.max(best[None,:,:]-B[x],axis=2)+h/N-G[t]
                A[x,t]=np.any(other>=-1e-8,axis=1)
            # Second, direct test for EVERY rejected center-bearing hypothesis.
            # No support envelopes or precomputed maxima in this check.
            ii,aa=np.where(previous&~A)
            rejected+=len(ii)
            for r in range(0,len(ii),max(1,60000//len(ib))):
                end=r+max(1,60000//len(ib))
                I=ii[r:end,None]; u=aa[r:end,None]
                x=xy[I,0]-xy[ib,0];y=xy[I,1]-xy[ib,1]
                f=np.maximum(abs(x*c[u]+y*s[u]),abs(y*c[u]-x*s[u]))+h[u]/N
                g=np.maximum(abs(x*c[jb]+y*s[jb]),abs(y*c[jb]-x*s[jb]))+h[jb]/N
                w=np.max(np.maximum(f,g)-G[u,jb]);assert w<-9.9e-9
                worst=max(worst,float(w))
    return A,trace,rejected,worst
def refine(H,xy,act,lab,p,c,s,h,N=40):
    records=[]
    for step in range(3):
        A,b,rejected,worst=arc(xy,act,lab,p,c,s,h,N)
        records.append(dict(grid=N,bins=len(c),cells=len(xy),trace=b,direct_rejections=rejected,least_negative_pair_gap=worst))
        if min(b[-1])==0:return records
        use=A.any(1)
        # Re-evaluate the exact inherited center boxes at 2x spatial and 3x angular resolution.
        xy=np.repeat(xy[use],4,axis=0)+np.tile(np.array([[i,j] for i in [-1,1] for j in [-1,1]])/(4*N),(int(use.sum()),1))
        lab=np.repeat(lab[use],4)
        mask=np.roll(np.repeat(np.repeat(A[use],4,axis=0),3,axis=1),-1,axis=1)
        N*=2
        xy,act,gap,p,c,s,h,keep=cover(H,N,len(c)*3,xy,mask)
        lab=lab[keep]
    raise RuntimeError(records)
def main(root):
    hashes=verify_inputs();H=P[FIXED]
    xy,act,gap,p,c,s,h=cover(H)
    out=dict(guard=1.e-8,grid=40,angle_bins=64,input=hashes,base=len(H),
             spatial_cells=int(np.ceil(W*40))**2,possible_cells=len(xy),
             angle_cell_poses=int(act.sum()),inner_side=p,parts=[])
    cert=np.full(len(xy),-1,int)
    side=xy[:,0]-xy[:,1]<.5
    for k,idx in enumerate((side,~side)):
        graph=joint(xy[idx],act[idx],gap[idx],p,c,s,h)
        labels,trace=color(graph)
        cert[idx]=labels+9*k
        q=cores(graph,labels)
        data=refine(H,xy[idx][q],act[idx][q],labels[q],p,c,s,h)
        assert min(data[-1]['trace'][-1])==0
        row=dict(cells=int(idx.sum()),possible_pairs=int(graph.sum())//2,
                 homomorphism_sizes=trace,classes=np.bincount(labels).tolist(),
                 slots=9,core=len(q),refinement=data,upper=8)
        out['parts'].append(row);print(row,flush=True)
    assert np.min(cert)==0 and np.max(cert)==17
    cells=np.rint(xy*40-.5).astype(int).tolist()
    codes=[(i*1024+j)*32+int(z) for (i,j),z in zip(cells,cert)]
    archive=root/'labels.json'
    archive.write_text(json.dumps(codes,separators=(',',':'))+'\n')
    out.update(upper_new=16,upper_total=len(H)+16,labels_sha=sha(archive))
    (root/'bound.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
