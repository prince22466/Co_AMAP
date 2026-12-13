"""Finite-difference/energy-identity checks plus exact CSV replay."""
import hashlib, json, sys
from decimal import Decimal as DD
from pathlib import Path
import numpy as np
from spine import linear, curvature, constraints, block
from transfer import read, length
from choose import align
from transfer_patch import verify, group

def derivatives(p):
    n = len(p)
    m = constraints(p)
    L = length(p)
    g, J, t = linear(p, L, m)
    rng = np.random.default_rng(413)
    err1 = err2 = errH = 0.0
    I, K, S, B = m[0].T
    pair = K >= 0
    for _ in range(10):
        d = rng.standard_normal(p.shape)
        d /= np.linalg.norm(d, ord=np.inf)
        dl = rng.uniform(-1, 1)
        y = rng.random(len(g))
        h = 0.0001
        qa = p + h * d
        qb = p - h * d
        ga = linear(qa, L + h * dl, m)[0]
        gb = linear(qb, L - h * dl, m)[0]
        v0 = J @ d.ravel() + m[3] * dl
        nd, nr, up = t
        ak = np.where(pair, d[S, 2], 0.0)
        dv = d[I, :2] - np.where(pair[:, None], d[K, :2], 0.0)
        gpp = -nd * ak ** 2 + 2 * ak * np.sum(up * dv, axis=1) + nr * (d[B, 2] - ak) ** 2
        H = curvature(p, m, t, y)
        e1 = np.max(abs((ga - gb) / (2 * h) - v0))
        e2 = np.max(abs((ga + gb - 2 * g) / (h * h) - gpp))
        e3 = abs(d.ravel() @ H @ d.ravel() - y @ gpp)
        err1 = max(err1, float(e1))
        err2 = max(err2, float(e2))
        errH = max(errH, float(e3))
    assert err1 < 2e-07 and err2 < 2e-05 and (errH < 1e-09)
    return {'directions': 10, 'max_first_derivative_error': err1, 'max_second_derivative_error': err2, 'max_stress_quadratic_identity_error': errH}

def main(src, out):
    c = json.loads((out / 'control.json').read_text())
    r = json.loads((out / 'real.json').read_text())
    p = align(read(src, [37])[37])
    dv = derivatives(p)
    b = c['best_per_family']
    s = lambda z: DD(z['verified_routes']['decimal']['side'])
    assert s(b['one_sided']) < s(b['cone_random']) - DD('.02') and s(b['curvature']) < s(b['null_random']) - DD('.02')
    source = verify(group(src, 37), 37)
    assert source == r['source']
    assert all((t['reason'] == 'ok' for t in source.values()))
    results = []
    for rec, label, n in [(r, 'real', 37), (c, 'control', 11)]:
        for trial in rec['polish']:
            if 'file' not in trial:
                continue
            bb = (out / trial['file']).read_bytes()
            v = verify(bb, n)
            assert v == trial['checks'] and hashlib.sha256(bb).hexdigest() == trial['sha256']
            results.append({'type': label, 'arm': trial['arm'], 'v20_decimal_side': v['decimal']['side']})
    final = next((x for x in r['polish'] if x['arm'] == 'best_measured'))
    result = {'n': 37, 'source_v20': source, 'n37_best_final_v20': final['checks'], 'final_minus_source_by_route': {k: str(DD(v['side']) - DD(source[k]['side'])) for k, v in final['checks'].items()}, 'derivative_checks': dv, 'control_results': results, 'finite_runs_control': len(c['trials']), 'finite_runs_real': len(r['trials']), 'winning_offer': all((DD(v['side']) < DD(source[k]['side']) for k, v in final['checks'].items()))}
    (out / 'summary.json').write_text(json.dumps(result, indent=2))
    print(result['final_minus_source_by_route'], dv)
if __name__ == '__main__':
    main(*map(Path, sys.argv[1:3]))
