"""Count changed pair atoms, ignoring each real orbital's global sign."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

if __name__=='__main__':
    a,b=sys.argv[1:3]
    with np.load(a,allow_pickle=False) as left, np.load(b,allow_pickle=False) as right:
        u,v=left['u'],right['u']
    assert u.shape==v.shape
    d=np.minimum(np.linalg.norm(u-v,axis=-1),np.linalg.norm(u+v,axis=-1))
    touched=d>1.e-12
    print(json.dumps(dict(old_sha256=sha(a),new_sha256=sha(b),tolerance=1.e-12,
        changed_rows=int(touched.sum()),changed_groups=np.flatnonzero(touched.any(axis=1)).tolist()),indent=2))
