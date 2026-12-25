"""Portable narrowly scoped schema of authorized external simulator archives."""
import hashlib,json
from pathlib import Path
import numpy as np
NEWPIN='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,data):
    Path(p).write_text(json.dumps(data,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else list(v),allow_nan=False))
def schema(p):
    with np.load(p,allow_pickle=False) as z:
        G=z['global_X'];now=z['count_now'];act=z['count_action']
        assert G.shape==(len(now),18) and z['X'].shape==(*now.shape,43) and z['raw_schedule'].shape==(len(now),2)
        assert np.array_equal(now[2:],act[:-2]) and np.allclose(now.sum(1),G[:,0])
        assert np.all(np.diff(z['decision_time'].astype('datetime64[m]').astype(int))==5)
        sl=np.rint(G[:,4]*12).astype(int)%288
        assert np.all(np.diff(sl)%288==1)
        return dict(now=now,action=act,native=z['native_vacant'],gate=z['native_gate'],head=G[:,0],weekday=G[:,5],slots=sl)
