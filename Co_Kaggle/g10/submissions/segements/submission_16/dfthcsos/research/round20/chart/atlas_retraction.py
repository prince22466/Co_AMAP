"""Fixed FeMoCo: target-trained shared skew retractions and exact b6 envelope."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from quantized_pursuit import quantize, read_target
from unlock_sixth import bill, orbit, official, sha
from dead_branch_completion import dead_mask
from spectral_frames import chart_fit
from group_witness import witness


def loss(t, pair, u, w):
    f = pair.feature(u)
    xx = (w.transpose(0, 2, 1) @ f).reshape(-1, f.shape[-1])
    return np.linalg.norm(t - xx.T @ xx)


def skew_gradient(t, pair, u, w, chunks):
    """Gradient wrt left SO(n) action on groups, at the identity."""
    f = pair.feature(u)
    r, _, c = w.shape
    x = (w.transpose(0, 2, 1) @ f).reshape(r*c, -1)
    d = -4 * (x @ (t - x.T @ x))
    mat, dmat = pair.unpack(x), pair.unpack(d)
    m = (dmat @ mat).reshape(r, c, pair.n, pair.n).sum(axis=1)
    return [m[g].sum(axis=0) - m[g].sum(axis=0).T for g in chunks]


def apply(u, chunks, gs, step):
    v = u.copy()
    for g, k in zip(chunks, gs, strict=True):
        op = np.linalg.norm(k, ord=2)
        assert op > 0
        q = expm((-step / op) * k)
        np.testing.assert_allclose(q.T @ q, np.eye(len(q)), atol=3e-14)
        v[g] = u[g] @ q.T
    return v


def integerize(v, a, u_seed, edges):
    n = u_seed.shape[-1]
    # Preserve native gauge on unchanged projectors. For changed rows,
    # try both physical signs and choose minimum whole six-bit Hamming move.
    v = v.reshape(-1, n)
    base = a[n:]
    w1, _ = quantize(v, edges, 6)
    w2, _ = quantize(-v, edges, 6)
    for w in (w1, w2):
        dead = dead_mask(w, edges, 6)
        w[dead] = base[dead]
    pop = np.array([int(i).bit_count() for i in range(64)])
    choose = pop[base ^ w1].sum(axis=1) <= pop[base ^ w2].sum(axis=1)
    w = np.where(choose[:, None], w1, w2)
    same = np.abs(np.sum(v * u_seed.reshape(-1, n), axis=1)) > 1-3e-14
    w[same] = base[same]
    return np.concatenate([a[:n], w])


def fit(t, pair, u, c, sweeps):
    w, trace, x = chart_fit(t, pair.feature(u), c, sweeps)
    return w, trace, int(np.linalg.matrix_rank(x, tol=1e-8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('archive', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--sweeps', type=int, default=3)
    p.add_argument('--witness-sweeps', type=int, default=12)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t, pair, edges = read_target(a.source)
    with np.load(a.archive, allow_pickle=False) as dat:
        old, w_seed, native_u = dat['actual'], dat['w'], dat['u']
        np.testing.assert_array_equal(edges, dat['tree_edges'])
        assert int(dat['bits']) == 6
    r, b, c = w_seed.shape
    orig = orbit(old[pair.n:], edges).reshape(r, b, pair.n)
    np.testing.assert_allclose(orig, native_u, atol=5e-14, rtol=0.)
    e0 = loss(t, pair, orig, w_seed)
    g = skew_gradient(t, pair, orig, w_seed, [np.arange(r)])[0]
    eps = 1e-5
    qp = apply(orig, [np.arange(r)], [g], eps)
    qm = apply(orig, [np.arange(r)], [g], -eps)
    fd = (loss(t,pair,qp,w_seed)**2-loss(t,pair,qm,w_seed)**2)/(2*eps)
    predicted = -np.vdot(g,g)/np.linalg.norm(g,ord=2)
    np.testing.assert_allclose(fd, predicted, rtol=2e-6, atol=2e-7)
    rec = dict(scope='fixed FeMoCo E2 and exact static resource projection only',
               seed=sha(a.archive), source=sha(a.source), shape=(r,b,c), seed_E2_Ha=e0,
               E2_gate_Ha=.02, coefficient_refit_sweeps=a.sweeps, witness_sweeps=a.witness_sweeps,
               fd_check={'observed':fd,'analytic':predicted}, trials=[])
    rows = [('fixed', 0., 0, orig)]
    rng = np.random.default_rng(4130)
    cfgs = [(1, .075, 'learned'), (1, .18, 'learned'), (1, .18, 'random'),
            (4, .075, 'learned'), (4, .18, 'learned'), (4, .18, 'random')]
    for packs, step, name in cfgs:
        chunks = np.array_split(np.arange(r), packs)
        gs = skew_gradient(t, pair, orig, w_seed, chunks)
        if name == 'random':
            rnd = rng.standard_normal((packs, pair.n, pair.n))
            gs = [z-z.T for z in rnd]
        v = apply(orig, chunks, gs, step)
        rows.append((name,step,packs,v))
    for name, step, packs, v in rows:
        words = integerize(v,old,orig,edges)
        dec = orbit(words[pair.n:], edges).reshape(orig.shape)
        cs = bill(words,w_seed.shape)
        lower = witness(t,pair.feature(dec),a.witness_sweeps)
        w, trace, rank = fit(t,pair,dec,c,a.sweeps)
        e,u = official(words,w,pair,edges,b)
        np.testing.assert_allclose(u,dec,atol=5e-14,rtol=0.)
        np.testing.assert_allclose(trace[-1],e,atol=2e-9,rtol=0.)
        assert lower['combined_floor_Ha'] <= e + 2e-8
        tc = None if name == 'fixed' else fit(t,pair,v,c,a.sweeps)[1]
        tag = f'{name}-p{packs}-step{step}'
        path = a.out / f'{tag}.npz'
        np.savez_compressed(path,bits=6,actual=words,u=u,w=w,tree_edges=edges,
                            words=words[pair.n:].reshape(r,b,-1))
        row = dict(tag=tag,archive_sha256=sha(path),changed_projectors=int(np.sum(
                       np.abs(np.sum(dec*orig,axis=-1)) < 1-3e-14)),
                   b6_different_angle_words=int(np.count_nonzero(words!=old)),
                   fixed_weight_continuous_E2_Ha=loss(t,pair,v,w_seed),
                   continuous_refit_trace_Ha=tc, b6_refit_trace_Ha=trace,
                   official_word_E2_Ha=e, b6_assembled_rank=rank,
                   group_blind_bound_Ha=lower['same_geometry_group_blind_floor_Ha'],
                   group_aware_bound_Ha=lower['combined_floor_Ha'],resources=cs)
        rec['trials'].append(row)
        (a.out / 'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
        print(tag,'words_changed',row['b6_different_angle_words'],'b6',e,
              'floor',row['group_aware_bound_Ha'],'cont',tc,
              [(z['J'],z['angle_T_pass'],z['proxy_lambda52']) for z in cs],flush=True)

if __name__ == '__main__':
    main()
