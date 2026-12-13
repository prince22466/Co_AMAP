"""A topology-and-bearing gate with a provable fixed-face obstruction."""
import json, sys
from pathlib import Path
import numpy as np
from refit import checks
from replace import candidates, solve

def main(out):
    p = np.array([[0.5, 0.5, 0], [1.5, 0.5, 0], [2.5, 0.5, 0], [0.5, 1.5, 0], [1.5, 1.5, 0]], float)
    L = 2.72
    patch = list(range(5))
    rec = []
    for face, mode in [('old', 'old'), ('old', 'fixture'), ('switch', 'old'), ('switch', 'fixture')]:
        A = candidates(p, patch, mode, 0)
        r, q = solve(p, patch, A, face, L, 0.0, 0.9, 5.0, cap=10)
        r.update(face=face, mode=mode)
        if q is not None:
            r['v20'] = checks(q)
            r['poses'] = q.tolist()
            assert all((c['reason'] == 'ok' and float(c['side']) < L + 1e-08 for c in r['v20'].values()))
        rec.append(r)
        print(face, mode, r['status'], r.get('returned_objective'), flush=True)
    assert all((r['highs_status'] == 2 for r in rec[:3]))
    assert rec[3]['changed_bearings'] and rec[3]['necessary_face_changes'] and ('v20' in rec[3])
    out.write_text(json.dumps(rec, indent=2))
if __name__ == '__main__':
    main(Path(sys.argv[1]))
