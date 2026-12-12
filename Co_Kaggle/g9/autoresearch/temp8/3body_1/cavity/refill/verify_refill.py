"""Re-read pool CSVs, verify exact saved full-count bytes, and replay finite upper bounds."""
import csv, hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
from packing import component, solve
from exact_edges import proved
from transfer_patch import verify

def tests():
    rng = np.random.default_rng(1284)
    count = 0
    for n in range(3, 14):
        for k in range(5):
            mat = np.tril(rng.random((n, n)) < rng.uniform(0.2, 0.8), -1)
            m = mat | mat.T
            adj = [int.from_bytes(x.tobytes(), 'little') for x in np.packbits(m, axis=1, bitorder='little')]
            best = max((len(c) for size in range(n + 1) for c in itertools.combinations(range(n), size) if all((m[i, j] for i, j in itertools.combinations(c, 2)))))
            pick, ub, limited, _ = component(adj, 1.0)
            assert not limited and best == ub == len(pick)
            count += 1
    p = np.array([[0, 0, 0], [1, 0, 0], [0.99, 0, 0], [2.0, 0, 0]])
    assert proved(p, np.array([0, 0, 0]), np.array([1, 2, 3])).tolist() == [False, True, False]
    return count

def main(root):
    tested = tests()
    r = json.loads((root / 'receipt.json').read_text())
    source = (root / 'exterior_41.csv').read_bytes()
    assert hashlib.sha256(source).hexdigest() == r['exterior_sha256']
    assert verify(source, 41) == r['exterior_v20']
    src = list(csv.DictReader(source.decode().splitlines()))
    out = []
    for z in r['pools']:
        pool = np.loadtxt(root / z['pool_file'], delimiter=',', skiprows=1, ndmin=2)
        assert len(pool) == z['pool_size']
        idx = z['chosen_indices']
        bb = (root / z['file']).read_bytes()
        q = list(csv.DictReader(bb.decode().splitlines()))
        assert len(q) == 41 + len(idx) and all((tuple((rr[k] for k in ('x', 'y', 'angle'))) == tuple((ss[k] for k in ('x', 'y', 'angle'))) for rr, ss in zip(q, src)))
        for j, k in enumerate(idx):
            assert [q[41 + j][name] for name in ('x', 'y', 'angle')] == [format(x, '.16g') for x in pool[k]]
        valid = verify(bb, len(q))
        assert z['v20'] == valid and all((v['reason'] == 'ok' for v in valid.values()))
        perm = np.random.default_rng(7).permutation(len(pool))
        _, sub, _ = solve(pool[perm], seconds=8.0, proved_only=True)
        upper = sum((k['upper'] for k in sub))
        assert upper == len(idx) == z['upper']
        out.append({'variant': z['variant'], 'pool_file_sha256': hashlib.sha256((root / z['pool_file']).read_bytes()).hexdigest(), 'partial_sha256': hashlib.sha256(bb).hexdigest(), 'verified_n': len(q), 'finite_maximum': upper, 'missing_vs_65': 65 - len(q)})
    result = {'tested_graphs_by_brute_force': tested, 'exact_contact_treated_as_compatible': True, 'frozen': 41, 'target': 65, 'needed_additions': 24, 'pools': out, 'model_scope': 'exact maximum only over saved finite poses at written precision; no continuous upper bound'}
    (root / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result)
if __name__ == '__main__':
    main(Path(sys.argv[1]))
