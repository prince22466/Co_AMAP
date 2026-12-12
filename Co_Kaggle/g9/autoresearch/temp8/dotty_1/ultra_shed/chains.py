"""Separate long continuous-axis interval conflicts from finite router incumbents."""
import argparse, itertools,json,math
from pathlib import Path
import numpy as np
from .router import angle,lattice,marks,normals,in_cell
from .neighbors import profiles,conflict,solve
S=Path(__file__).parent
GUARD=3e-8
def extent(d,keep):
    n=d['nei'];P=d['z'];bl=d['blocked']
    use=np.array([k in keep for k in n],dtype=bool)
    hit=~bl[:,use].any(axis=1)
    if not np.any(hit):return None
    return np.r_[P[hit].min(axis=0)-GUARD,P[hit].max(axis=0)+GUARD]
def edge(X,Y,a):
    # The marker cells already force their longitudinal order. If even the
    # most separated lateral centers differ by <1, touching requires +1 long.
    b=1-a
    return max(Y[b+2]-X[b],X[b+2]-Y[b]) < 1-GUARD
def long_paths(K,active,bounds):
    out=[]
    for a in range(2):
        flow=np.full(K*K,-np.inf);pred=np.full(K*K,-1,dtype=int)
        for i,j in itertools.product(range(K),repeat=2):
            marker=i*K+j if a==0 else j*K+i
            if marker not in active:continue
            val=bounds[marker]
            if val is None:continue
            if flow[marker]<val[a]:flow[marker]=val[a];pred[marker]=-1
            if flow[marker]>val[a+2]+4*GUARD:
                st=marker;path=[marker]
                while pred[st]>=0:
                    st=int(pred[st]);path.append(st)
                out.append((flow[marker]-val[a+2],list(reversed(path)),a))
            if i>=K-1:continue
            for j2 in (j-1,j,j+1):
                if not 0<=j2<K:continue
                neighbor=(i+1)*K+j2 if a==0 else j2*K+(i+1)
                if neighbor not in active or bounds[neighbor] is None:continue
                if edge(val,bounds[neighbor],a) and flow[marker]+1>flow[neighbor]:
                    flow[neighbor]=flow[marker]+1;pred[neighbor]=marker
    return sorted(out,key=lambda x:-x[0])
def bad_chain(D,Q,a,retained):
    E=[extent(D[i],retained) for i in Q]
    if any(w is None for w in E):return True # marker itself impossible
    return E[0][a]+len(E)-1>E[-1][a+2]+4*GUARD and all(edge(x,y,a) for x,y in zip(E[:-1],E[1:]))
def go(n,L,ratio,phase,out):
    K=math.floor(L);a,_,_=angle(*ratio);T,ij=lattice(L,a,*ratio,phase);F,H=normals(a)
    M=marks(L);B=[];D=[];Q=[]
    for m in M:
        ps,_,d=in_cell(m,L,T,F,H,True)
        D.append(d);B.append(ps);Q.append(profiles(d,2))
    base=[]
    for i in range(K):
        for j in range(K):
            a=i*K+j
            for di,dj in ((1,0),(0,1),(1,1),(1,-1)):
                if 0<=i+di<K and 0<=j+dj<K:
                    b=(i+di)*K+j+dj
                    base.extend((a,b,c) for c in conflict(Q[a],Q[b]))
    hist=[];cuts=[];seen=set();start=dict(n=n,L=L,ratio=ratio,phase=phase,records=hist,neighbor_cuts=len(base))
    for z in range(5):
        row,x=solve(T,B,base,6.,cuts,True)
        update=dict(model=row,iteration=z,observed_chain_conflicts=0,new_cuts=0)
        hist.append(update)
        if x is None or row['upper'] is not None and row['upper']<n:
            break
        retained=set(int(i) for i in np.flatnonzero(x[:len(T)]))
        active=set(int(i) for i in np.flatnonzero(x[len(T):]))
        extent0={i:extent(D[i],retained) for i in active}
        p=long_paths(K,active,extent0)
        update['observed_chain_conflicts']=len(p)
        changes=[]
        for gap,Q0,a in p[:28]:
            pin={int(j) for i in Q0 for j in D[i]['nei'] if j in retained}
            assert bad_chain(D,Q0,a,pin)
            for k in sorted(pin,reverse=True):
                test=pin-{k}
                if bad_chain(D,Q0,a,test):pin=test
            key=(tuple(Q0),frozenset(pin))
            if key not in seen:
                cuts.append((Q0,pin));seen.add(key)
                changes.append(dict(marker_ids=Q0,retained=sorted(pin),coordinate=a,gap=gap))
        update['new_cuts']=len(changes)
        update['cut_witnesses']=changes
        print(n,z,row,len(p),len(changes),flush=True)
        if not changes:break
        out.write_text(json.dumps(start,indent=2))
    out.write_text(json.dumps(start,indent=2))
def control():
    K=3
    x={0:np.array([.25,0,.90,.67]),3:np.array([1.0,0,1.60,.67]),6:np.array([2.0,0,2.15,.67])}
    assert x[3][2]-x[0][0]>1 and x[6][2]-x[3][0]>1
    p=long_paths(K,set(x),x)
    assert p and p[0][1]==[0,3,6] and p[0][2]==0
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    control()
    for n,L,r,p in ((344,18.9906,(1,3),(.50,.10)),(384,19.988,(1,3),(.50,.10))):
        go(n,L,r,p,o/f'{n}.json')
if __name__=='__main__':main()
