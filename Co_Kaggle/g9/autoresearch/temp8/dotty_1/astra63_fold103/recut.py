"""Two-pocket free re-entry upper, without angle or direction constraints."""
from .geometry import W,shape,radius
from autoresearch.common.geometry import groups
from ..astra63_notches146.coverage import cover,joint
from pathlib import Path
import numpy as np,json,hashlib,sys
def outside(H,N):
    x=(np.arange(int(np.ceil(N*W)))+.5)/N
    p=np.minimum(x,W-x)
    d=np.sqrt(.5)/N
    z=np.minimum(p[None,:],p[:,None])>=.5-d-1e-8
    for a,b,t in H:
        i=np.flatnonzero(abs(x-a)<1.4);j=np.flatnonzero(abs(x-b)<1.4)
        u=x[i,None]-a;v=x[None,j]-b;c=np.cos(t);s=np.sin(t)
        dx=(abs(c*u+s*v)-.5).clip(0);dy=(abs(c*v-s*u)-.5).clip(0)
        z[np.ix_(i,j)]&=dx**2+dy**2>=(.5-d-1e-8)**2
    return (np.argwhere(z)+.5)/N
def compact(E):
    labels=np.arange(len(E));K=E
    trace=[len(K)]
    while True:
        adj=[int.from_bytes(bytes(z),'little') for z in np.packbits(K,bitorder='little',axis=1)]
        keep=[];mapping=np.empty(len(K),int)
        for i in np.argsort(-K.sum(axis=1),kind='stable'):
            L=adj[i]
            k=next((k for k,j in enumerate(keep) if (L|adj[j])==adj[j]),len(keep))
            if k==len(keep):keep.append(i)
            mapping[i]=k
        if len(keep)==len(K):break
        K=K[keep,:][:,keep];labels=mapping[labels];trace.append(len(K))
    colors=np.full(len(K),-1)
    def assign(q):
        if q==len(K):return True
        i=max(np.flatnonzero(colors<0),key=lambda j:(len(set(colors[K[j]])),int(K[j].sum())))
        blockers=set(colors[K[i]])
        for t in range(min(9,colors.max()+2)):
            if t not in blockers:
                colors[i]=t
                if assign(q+1):return True
        colors[i]=-1;return False
    if not assign(0):
        print(K.astype(int));raise ValueError('inconclusive')
    labels=colors[labels]
    for k in range(9):
        i=np.flatnonzero(labels==k)
        assert not E[np.ix_(i,i)].any()
    return labels,trace

def check(P,N=32,M=64):
    left=np.array([70,78,16,18,15,62,86,69,77])
    # Mixed aperture selected by the deepest near-contact of four incumbents.
    z=np.asarray(radius(P)['point'])
    distances=np.linalg.norm(P[:,:2]-z,axis=1)
    assert set(np.flatnonzero(distances<=np.sort(distances)[8]+1e-8))==set(left)
    B=W-P[left,:2]
    right=np.array([np.linalg.norm(P[:,:2]-b,axis=1).argmin() for b in B])
    assert np.max(abs(P[right,:2]-B))<1e-10
    H=np.delete(P,np.r_[left,right],axis=0)
    pts=outside(H,N)
    xy,a,gap,p,c,s,h=cover(H,N,M,points=pts)
    print(len(H),len(pts),len(xy),flush=True)
    total=0;rows=[];codes=[]
    for idx in (xy[:,0]<W/2,xy[:,0]>=W/2):
        E=joint(xy[idx],a[idx],gap[idx],p,c,s,h,N)
        labels,trace=compact(E)
        bins=np.bincount(labels).tolist()
        assert len(bins)==9
        cells=np.rint(xy[idx]*N-.5).astype(int).tolist()
        codes.extend([(i*512+j)*32+int(label)+total for (i,j),label in zip(cells,labels)])
        total+=len(bins)
        print(trace,bins,flush=True)
        rows.append(dict(trace=trace,classes=bins))
    return codes,dict(host=len(H),left=left.tolist(),right=right.tolist(),grid=N,angles=M,
                disk_pass=len(pts),cells=len(xy),angle_poses=int(a.sum()),proxy=p,
                checked=rows,cap=len(H)+total)

def main(root):
    p=next((root/'fold').glob('*.csv'))
    [(n,d)]=list(groups(p))
    X=np.asarray(d,float)
    assert np.array_equal(X,shape(W,True))
    codes,record=check(X)
    assert record['cap']==102
    q=root/'labels.json';q.write_text(json.dumps(codes,separators=(',',':'))+'\n')
    record.update(labels_sha=hashlib.sha256(q.read_bytes()).hexdigest(),
                  source_sha=hashlib.sha256(p.read_bytes()).hexdigest())
    (root/'cap.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
