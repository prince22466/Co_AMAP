from .first import *
from collections import deque
def net_loads(z,moves):
    dual=-z.ineqlin.marginals
    n=nrm.copy()
    for k,j in moves:n[k]=ax[k,j]
    f=dual[:K,None]*n
    for (k,j),load in zip(moves,dual[K+8*N:]):
        f[k]-=load*nrm[k] # account for the old-face displacement fixture
    w=dual[K:K+4*N].reshape(2,N,2)
    d=w[0]-w[1]
    np.add.at(d,q,f);np.add.at(d,p,-f)
    assert abs(d).max()<2e-7
    return f,w
def route(f,w,lock,a):
    # Directed horizontal or vertical component of the reaction graph.
    arcs={}
    for k in np.flatnonzero(abs(f[:,a])>1e-8):
        u,v=named(k)
        if f[k,a]<0:u,v=v,u
        arcs[u,v]=abs(f[k,a])
    for i in range(N):
        if w[0,i,a]>1e-8:arcs[-1,i]=w[0,i,a]
        if w[1,i,a]>1e-8:arcs[i,N]=w[1,i,a]
    s,t=named(lock)
    if f[lock,a]<0:s,t=t,s
    assert (s,t)in arcs
    def segment(u,v):
        # Widest segment, then fewest hops and ascending labels.
        for h in sorted(set(arcs.values()),reverse=True):
            prev={u:None};Q=deque([u])
            while Q and v not in prev:
                b=Q.popleft()
                for y in sorted(y for (x,y),z in arcs.items() if x==b and z>=h and y not in prev):
                    prev[y]=b;Q.append(y)
            if v in prev:
                e=v;chain=[]
                while e is not None:chain.append(e);e=prev[e]
                return chain[::-1]
        raise ValueError('no complete reaction path')
    path=segment(-1,s)+segment(t,N)
    assert len(set(path))==len(path)
    loads=[arcs[u,v] for u,v in zip(path,path[1:])]
    return dict(axis='xy'[a],labels=path[1:-1],flows=loads,strength=min(loads))
def ranking(z,X,moves,lock):
    F,w=net_loads(z,moves)
    paths=[route(F,w,lock,a) for a in range(2)]
    shared=set(paths[0]['labels']).intersection(paths[1]['labels'])
    rank=[]
    for k,j,d in menu(X):
        if k in [t for t,s in moves]:continue
        score=0.;use=[]
        for a,path in enumerate(paths):
            seq=path['labels']
            for r,(u,v) in enumerate(zip(seq,seq[1:])):
                if sorted((u,v))!=named(k):continue
                h=min(abs(pos-t)for pos in (r,r+1)for t,y in enumerate(seq) if y in shared)
                distlock=min(abs(pos-t)for pos in (r,r+1)for t,y in enumerate(seq) if y in named(lock))
                gain=abs(np.linalg.det(np.vstack([nrm[k],ax[k,j]])))
                part=path['strength']*gain/((1+h)*(1+distlock))
                score+=part
                use.append(dict(axis='xy'[a],distance_shared=h,distance_new=distlock,contribution=part))
        rank.append(dict(k=k,pair=named(k),next_axis=j,pressure=F[k].tolist(),cost=d,score=score,links=use))
    rank.sort(key=lambda t:(-t['score'],t['cost'],t['k']))
    best=rank[0]
    nearest=min(rank,key=lambda t:(t['cost'],t['k']))
    assert best['score']>0 and best!=nearest
    return dict(paths=paths,shared=sorted(shared),menu=rank,
                selected={'connected':[best['k'],best['next_axis']],'nearest':[nearest['k'],nearest['next_axis']]})

def generate(out):
    moves,z,X,lock,info=setup(out)
    assert sha(out/'first.json')=='e2d0078831dc6dda5a634303dfdccdeb12aefb8d572672a812a9c7a9628e080f'
    r=ranking(z,X,moves,lock)
    assert r['selected']=={'connected':[2839,1],'nearest':[3693,1]} and len(r['menu'])==76
    r.update(first_sha=sha(out/'first.json'),seed=info['seed_bytes'])
    print('second registration',dump(out/'selection.json',r))
    return moves,z,X,lock,info,r

