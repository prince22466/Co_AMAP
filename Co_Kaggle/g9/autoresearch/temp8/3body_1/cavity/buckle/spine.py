"""Whole-layout second-order flexes at a signed-contact branch; exact revalidation is separate."""
import sys, json, time, math, itertools
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize
from scipy.spatial import cKDTree
from transfer import read, length
from choose import align
from cavity import half
from refit import refit
from pilot import center
from transfer_patch import verify, serialize, group
V = np.array([[x, y] for x in [-0.5, 0.5] for y in [-0.5, 0.5]])

def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

def perp(u):
    return np.array([-u[1], u[0]])

def constraints(p, near=0.2):
    n = len(p)
    L = length(p)
    ids = []
    fixed = []
    verts = []
    wall = []
    for i, j in cKDTree(p[:, :2]).query_pairs(1.415 + near, output_type='ndarray'):
        d = p[i, :2] - p[j, :2]
        h = [i, i, j, j]
        t = np.r_[p[i, 2], p[i, 2] + np.pi / 2, p[j, 2], p[j, 2] + np.pi / 2]
        U = np.c_[np.cos(t), np.sin(t)]
        v = U @ d
        g = abs(v) - 0.5 - half(p[j, 2] - p[i, 2])
        k = int(np.argmax(g))
        if g[k] > near:
            continue
        kn = h[k]
        oth = int(j if kn == i else i)
        alpha = (0 if k % 2 == 0 else np.pi / 2) + (0 if v[k] >= 0 else np.pi)
        for r in V:
            ids.append((int(i), int(j), int(kn), oth))
            fixed.append(alpha)
            verts.append(r)
            wall.append(0.0)
    for i in range(n):
        for t in range(4):
            u = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])[t]
            K = t >= 2
            nd = float(u @ p[i, :2] + K * L - half(p[i, 2]))
            if nd > near:
                continue
            for r in V:
                ids.append((i, -1, -1, i))
                fixed.append(float(t * np.pi / 2))
                verts.append(r)
                wall.append(float(K))
    return (np.array(ids), np.asarray(fixed), np.asarray(verts), np.asarray(wall))

def linear(p, L, model):
    i, j, k, b = model[0].T
    wall = j < 0
    pair = ~wall
    phi = model[1] + np.where(pair, p[k, 2], 0.0)
    u = np.c_[np.cos(phi), np.sin(phi)]
    up = np.c_[-u[:, 1], u[:, 0]]
    a = p[b, 2]
    vx, vy = model[2].T
    co, si = (np.cos(a), np.sin(a))
    v = np.c_[co * vx - si * vy, si * vx + co * vy]
    vp = np.c_[-v[:, 1], v[:, 0]]
    d = p[i, :2] - np.where(pair[:, None], p[j, :2], 0.0)
    dot = lambda x, y: (x * y).sum(axis=1)
    nd = dot(u, d)
    nr = dot(u, v)
    npr = dot(u, vp)
    pd = dot(up, d)
    g = nd + model[3] * L - 0.5 * pair - nr
    I = np.arange(len(g))
    J = np.zeros((len(g), 3 * len(p)))
    J[I, 3 * i] = u[:, 0]
    J[I, 3 * i + 1] = u[:, 1]
    J[I[pair], 3 * j[pair]] -= u[pair, 0]
    J[I[pair], 3 * j[pair] + 1] -= u[pair, 1]
    J[I[pair], 3 * k[pair] + 2] += pd[pair] + npr[pair]
    J[I, 3 * b + 2] -= npr
    return (g, J, (nd, nr, up))

def curvature(p, model, terms, y):
    n = len(p)
    H = np.zeros((3 * n, 3 * n))
    nd, nr, up = terms
    for t in np.flatnonzero(y > 1e-10):
        i, j, k, b = model[0][t]
        S = 3 * b + 2
        w = y[t]
        H[S, S] += w * nr[t]
        if j == -1:
            continue
        K = 3 * k + 2
        H[K, K] += w * (nr[t] - nd[t])
        H[K, S] -= w * nr[t]
        H[S, K] -= w * nr[t]
        for pos, sign in [(i, 1), (j, -1)]:
            for z in range(2):
                P = 3 * pos + z
                H[P, K] += w * sign * up[t, z]
                H[K, P] += w * sign * up[t, z]
    return H

def analyze(p):
    n = len(p)
    L = length(p)
    model = constraints(p)
    g, J, terms = linear(p, L, model)
    act = g < 1e-06
    A = J[act]
    h = model[3][act]
    lp = linprog(np.r_[np.zeros(3 * n), 1], A_ub=-np.c_[A, h], b_ub=np.zeros(len(A)), bounds=[(-1.0, 1.0)] * (3 * n) + [(None, None)], method='highs')
    assert lp.success, lp.message
    y = np.zeros(len(g))
    y[act] = -lp.ineqlin.marginals
    H = curvature(p, model, terms, y)
    N = null_space(A, rcond=2e-07)
    loaded = null_space(J[y > 1e-07], rcond=2e-07)

    def modes(Z):
        if Z.shape[1] == 0:
            return (np.array([]), Z)
        ev, E = np.linalg.eigh(Z.T @ H @ Z)
        ix = np.argsort(ev)[::-1]
        return (ev[ix], Z @ E[:, ix])
    eig, B = modes(N)
    el, BL = modes(loaded)
    rng = np.random.default_rng(1284)
    D = []

    def add(mode, v):
        d = v.reshape(-1, 3)
        v = v / max(np.linalg.norm(d[:, :2], axis=1).max(), abs(d[:, 2]).max(), 1e-10)
        D.append((mode, v.reshape(-1, 3)))
    for j in range(min(3, len(eig))):
        add('curvature', B[:, j])
        add('null_random', N @ rng.standard_normal(N.shape[1]))
    # A unilateral flex may open unloaded contacts. Project the strongest loaded
    # curvature directions onto the cone that violates no other active face.
    U = A @ loaded
    for j in range(min(3, len(el)) * 2):
        mode = 'one_sided' if j < 3 else 'cone_random'
        v0 = loaded.T @ BL[:, j] if j < 3 else rng.standard_normal(loaded.shape[1])
        v0 /= max(1e-20, np.linalg.norm(v0))
        use = np.linalg.norm(U, axis=1) > 1e-07
        for s in [1, -1]:
            rs = minimize(lambda x: (0.5 * np.sum((x - s * v0) ** 2), x - s * v0), np.zeros_like(v0), jac=True, constraints=({'type': 'ineq', 'fun': lambda x: U[use] @ x + 1e-09, 'jac': lambda x: U[use]},), method='SLSQP', options={'ftol': 1e-11, 'maxiter': 80})
            v = loaded @ rs.x
            if rs.success and np.linalg.norm(v) > 0.04:
                x = v / np.linalg.norm(v)
                d = x.reshape(-1, 3)
                add(mode, x)
    return (model, D, {'active_vertex_inequalities': int(act.sum()), 'first_order_dL': float(lp.fun), 'loaded': int((y > 1e-07).sum()), 'bilateral_nullity': N.shape[1], 'loaded_nullity': loaded.shape[1], 'bilateral_top_eig': eig[:5].tolist(), 'loaded_top_eig': el[:5].tolist(), 'total_modes': len(D)})

def block(n, ang):
    w = np.array([[x, y] for x in range(n) for y in range(n)], float) * (1 + 5e-08)
    w -= w.mean(axis=0)
    w = w @ rot(ang).T
    return align(np.c_[w, np.full(len(w), ang)])
if __name__ == '__main__':
    p = align(read(Path(sys.argv[1]), [37])[37])
    for name, x in [('control', block(3, np.pi / 4)), ('real', p)]:
        model, D, r = analyze(x)
        print(name, r, flush=True)
