"""Maximum cardinality of a finite pool via bitset maximum clique in compatible pairs."""
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pilot import margin

def unpack(mask):
    while mask:
        bit = mask & -mask
        yield (bit.bit_length() - 1)
        mask ^= bit

def component(adj, seconds):
    # Branch/color method: color the compatibility graph greedily, generating
    # a verifiable bound for a clique extension. Timeout is always explicit.
    n = len(adj)
    full = (1 << n) - 1
    start = time.perf_counter()
    best = []
    nodes = 0
    limit = False
    # Dominance in the compatibility graph: when N(v) subset N(u), the two
    # vertices are incompatible, and any clique using v can replace it by u.
    avail = full
    for _ in range(5):
        prev = avail
        order0 = sorted(unpack(avail), key=lambda v: -(adj[v] & avail).bit_count())
        for idx, u in enumerate(order0):
            if not avail >> u & 1:
                continue
            au = adj[u] & avail
            for v in order0[idx + 1:]:
                if avail >> v & 1 and adj[v] & avail & ~au == 0:
                    avail &= ~(1 << v)
        if avail == prev:
            break
    full = avail

    def colors(subset):
        order = []
        bound = []
        col = 0
        q = subset
        while q:
            col += 1
            avail = q
            while avail:
                x = avail & -avail
                i = x.bit_length() - 1
                order.append(i)
                bound.append(col)
                q ^= x
                avail &= ~(adj[i] | x)
        return (order, bound)
    order, B = colors(full)
    ub = B[-1] if B else 0
    for order0 in [order, list(reversed(order)), sorted(range(n), key=lambda i: -adj[i].bit_count())]:
        q = full
        pick = []
        for i in order0:
            if q >> i & 1:
                pick.append(i)
                q &= adj[i]
        if len(pick) > len(best):
            best = pick

    def visit(q, p):
        nonlocal nodes, limit, best
        nodes += 1
        if nodes & 255 == 0 and time.perf_counter() - start > seconds:
            limit = True
            return
        order, b = colors(q)
        for u in range(len(order) - 1, -1, -1):
            if limit or len(p) + b[u] <= len(best):
                return
            i = order[u]
            nxt = q & adj[i]
            v = p + [i]
            if len(v) > len(best):
                best = v.copy()
            if nxt:
                visit(nxt, v)
            q &= ~(1 << i)
    if len(best) < ub:
        visit(full, [])
    return (best, ub if limit else len(best), limit, nodes)

def solve(pool, seconds=4.0, proved_only=False):
    n = len(pool)
    if n == 0:
        return ([], [], [])
    ij = cKDTree(pool[:, :2]).query_pairs(2 ** 0.5 + 1e-07, output_type='ndarray')
    i, j = ij.T
    if proved_only:
        from exact_edges import proved
        bad = proved(pool, i, j)
    else:
        bad = margin(pool[i], pool[j]) < 2e-08
    I = i[bad]
    J = j[bad]
    M = coo_matrix((np.ones(len(I) * 2), (np.r_[I, J], np.r_[J, I])), shape=(n, n)).tocsr()
    cnt, label = connected_components(M, directed=False)
    res = []
    sel = []
    sets = []
    for k in range(cnt):
        ids = np.flatnonzero(label == k)
        mat = M[ids][:, ids].toarray().astype(bool)
        degrees = mat.sum(axis=1)
        idx = np.argsort(-degrees, kind='stable')
        mat = mat[np.ix_(idx, idx)]
        nodes = ids[idx]
        allow = ~(mat | np.eye(len(mat), dtype=bool))
        A = [int.from_bytes(x.tobytes(), 'little') for x in np.packbits(allow, axis=1, bitorder='little')]
        picked, bound, timeout, visits = component(A, seconds)
        sel.extend(nodes[picked].tolist())
        sets.append(nodes.tolist())
        res.append({'pool_size': len(ids), 'lower': len(picked), 'upper': bound, 'closed': not timeout, 'nodes': visits})
    return (sel, res, sets)
