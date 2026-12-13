"""One preselected full-count compacting test plus a loose-domain witness check."""
import csv, hashlib, io, json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
from choose import align
from replace import candidates, solve
from transfer import read, length

def serialize(q):
    n = len(q)
    st = io.StringIO()
    w = csv.writer(st, lineterminator='\n')
    w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
    w.writerows([[n * (n - 1) // 2 + i, n, i, *[format(v, '.16g') for v in x]] for i, x in enumerate(q)])
    return st.getvalue().encode()

def verify(byte, n):
    direct = list(csv.DictReader(io.StringIO(byte.decode())))
    results = {}
    for key in ['decimal', 'round_trip', 'default']:
        d = direct if key == 'decimal' else pd.read_csv(io.BytesIO(byte), float_precision=None if key == 'default' else key).astype(str).to_dict('records')
        _, s, L, reason = evaluate_single_puzzle(n, d)
        results[key] = {'side': L, 'reason': reason, 'score': s}
    return results

def group(source, n):
    with source.open('rb') as f:
        head = f.readline()
        prefix = ','.encode() + str(n).encode() + b','
        rows = [line for line in f if line.split(b',', 2)[1] == str(n).encode()]
        assert len(rows) == n
    return head + b''.join(rows)

def run(csvpath, chosen, out):
    sel = json.loads(chosen.read_text())
    n = sel['selected_n']
    patch = sel['selected_patch']['tiles']
    p = align(read(csvpath, [n])[n])
    inc = length(p)
    control = verify(group(csvpath, n), n)
    nom = float(control['decimal']['side'])
    results = []
    assert abs(nom - inc) < 1e-10
    # Same strict bound in every primary arm. Fixed/new-contact and fixed/new-angle
    # arms share input coordinates, patch, background, and movement limits.
    configs = [('old', 'old', 0.6, 0.0, nom - 1e-06, 3), ('old', 'free', 0.6, 1.3, nom - 1e-06, 5), ('switch', 'old', 0.6, 0.0, nom - 1e-06, 6), ('switch', 'free', 0.6, 1.3, nom - 1e-06, 8), ('switch', 'free', 0.36, 0.16, nom - 1e-06, 8), ('switch', 'free', 0.8, 6.0, nom - 1e-06, 10), ('switch', 'free', 0.36, 0.16, nom + 5e-05, 20)]
    for k, (face, mod, rin, delta, L, sec) in enumerate(configs):
        A = candidates(p, patch, mod, delta)
        r, q = solve(p, patch, A, face, L, 0.075, rin, sec)
        r.update(arm=k, faces=face, bearings=mod, delta_deg=delta, solver_limit=sec, loose_control=k == 6)
        if q is not None:
            byte = serialize(q)
            v = verify(byte, n)
            r['v20'] = v
            r['accepted'] = all((x['reason'] == 'ok' for x in v.values()))
            r['incumbent_improved'] = r['accepted'] and all((float(x['side']) < nom - 1e-09 for x in v.values()))
            fn = ('offer_' if r['incumbent_improved'] else 'diagnostic_') + str(n) + '_' + str(k) + '.csv'
            (out.parent / fn).write_bytes(byte)
            r['output'] = fn
            r['sha256'] = hashlib.sha256(byte).hexdigest()
        results.append(r)
        print(k, r['status'], r.get('binary_vars'), r.get('nodes'), r.get('returned_objective'), r.get('changed_bearings'), r.get('incumbent_improved'), flush=True)
        out.write_text(json.dumps({'source_sha256': hashlib.sha256(csvpath.read_bytes()).hexdigest(), 'original_group_sha256': hashlib.sha256(group(csvpath, n)).hexdigest(), 'source_v20': control, 'n': n, 'patch': patch, 'target': nom - 1e-06, 'rows': results}, indent=2))
if __name__ == '__main__':
    run(*map(Path, sys.argv[1:4]))
