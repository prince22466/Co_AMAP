"""One-sided end-release exclusion on the hard mixed 196 control."""
import json
import numpy as np
from .run import P, full, stamps, cover, edges, flag, WALL, J
T=np.vstack([P,full()])
assert len(T)==196
# Low / high terminal, neighboring wing pair, adjacent center, then one
# relevant paid outer corner seat. Indices in the nominal mixed196 order.
release=[[],[182],[195],[156,157,182],[180,181,195],
    [156,157,182,183],[180,181,194,195],
    [156,157,182,183,0],[180,181,194,195,77]]
out=[]
for d in release:
    H=T[np.setdiff1d(np.arange(len(T)),d)]
    r,k=20,128
    I,A,n=cover(stamps(H),32100,k,r,None)
    if len(I):
        assert len(d)>0
        e=edges(I,A,k,r)
        p=np.argsort(-e.sum(1).astype(int),kind='stable')
        if len(d)==1:
            assert not e.any(), d
            nn=0
        else:
            ids,nn=flag(e[p][:,p],len(d)+1)
            assert not ids, (d,ids)
    else:
        nn=0
    out.append(dict(released=d,held=len(H),pitch=r,bins=k,disk_cells=n,live=len(I),calls=nn,cap=196))
# Both complete endpoints are now free simultaneously. The partition is
# over *whole* cells. Each half still has at most five independent seats.
d=sorted(release[-2]+release[-1]); H=T[np.setdiff1d(np.arange(len(T)),d)]
r,k=20,128
I,A,n=cover(stamps(H),32100,k,r,None)
assert min(abs(I.sum(1)-WALL))>J//r
split=I.sum(1)<WALL
halves=[]
for q in (split,~split):
    e=edges(I[q],A[q],k,r)
    p=np.argsort(-e.sum(1).astype(int),kind='stable')
    ids,nn=flag(e[p][:,p],6)
    assert not ids
    halves.append(dict(cells=int(q.sum()),calls=nn,cap=5))
out.append(dict(released=d,held=len(H),pitch=r,bins=k,disk_cells=n,live=len(I),halves=halves,cap=196))
print(json.dumps(out,indent=2))
