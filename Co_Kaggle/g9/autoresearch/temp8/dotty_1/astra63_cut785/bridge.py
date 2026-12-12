"""Cross-check each lower witness against the independent upper partition."""
import sys,json,hashlib
from pathlib import Path
from .cut import Q,np,sha
def cross(receipt,folder):
    z=json.loads(receipt.read_text())
    out={}
    for name in ['partition','disk']:
        path=folder/(name+'.txt')
        gs=[set(map(int,l.split()[1:]))for l in path.read_text().splitlines()]
        s,h=[set(z[k]['anchor_ids'])for k in ('straight','free')]
        assert len(gs)==729 and len(set.union(*gs))==2916
        assert all(len(s&g)==len(h&g)==1 for g in gs)
        uv=np.array([[next(iter(s&g)),next(iter(h&g))]for g in gs])
        delta=Q[uv[:,0]]-Q[uv[:,1]]
        n=np.linalg.norm(delta[:,:2],axis=1)
        out[name]=dict(sha256=sha(path),saturated_each=len(gs),different_center={
            str(e):int(sum(n>e))for e in [1e-8,.001,.01,.05,.1,.25,.5,.75]},
            replaced_bearing_over_01rad=int((abs(delta[:,2])>.01).sum()),
            largest_center_shift=n.max(),anchor_pair=uv[n.argmax()].tolist(),
            largest_bearing_change_deg=np.rad2deg(abs(delta[:,2])).max(),
            bearing_pair=uv[abs(delta[:,2]).argmax()].tolist())
    return out
if __name__=='__main__':
    receipt=Path(sys.argv[1]);folder=Path(sys.argv[2])
    print(json.dumps(cross(receipt,folder),indent=2,allow_nan=False))

