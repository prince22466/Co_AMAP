"""Static sanity checks for the proof, and exact support checks for its k=14 example."""
from itertools import combinations, product
from collections import Counter
import json

# All support distances are DOUBLED. Pairs (a,b) mean a+b*d, d=1/sqrt(2).
def sub(x, y):
    return x[0]-y[0], x[1]-y[1]


def nonnegative(x):
    a, b = x
    if a >= 0:
        return b >= 0 or 2*a*a >= b*b
    return b > 0 and b*b >= 2*a*a


def distance(x, y):
    return sub(x, y) if nonnegative(sub(x, y)) else sub(y, x)


def ge(x, y):
    return nonnegative(sub(x, y))


def local_table():
    # 2x2 truth table only, not a geometric search. Entries ordered SW SE NW NE.
    steps = ((0, 0), (0, 1), (1, 1))
    counts = Counter()
    for (a,b), (c,e), (p,r), (q,s) in product(steps, repeat=4):
        counts["cases"] += 1
        z = (a-c)*(p-q)
        if z != 1:
            continue
        if (a > e and p > s) or (c > b and q > r):
            counts["positive_collision"] += 1
            continue
        # The + case needs a jump on north or east; the - on south or west.
        row, col = ((e-c, s-q) if a else (b-a, r-p))
        assert row or col
        counts["positive_supported"] += 1
    assert counts["cases"] == 81
    return dict(counts)


def witness():
    k = 14
    r, c, holes = {}, {}, []
    for t in range(5):
        p, q = 3*t+1, 2*t+1
        r[p] = r[p+1] = q
        c[q] = c[q+1] = p
        if t < 4:
            r[p+2] = q+1
        holes.append((p, q))
    c.update({j: 13 for j in range(11, 15)})
    I = range(1, k+1)
    assert sorted(r) == sorted(c) == list(I)

    def H(i, j):
        return int(j == k or (j > 0 and j > r[i]))

    def V(i, j):
        return int(i == k or (i > 0 and i > c[j]))

    jumps = sum((H(i,j)-H(i,j-1))*(V(i,j)-V(i-1,j)) for i,j in product(I, repeat=2))
    crosses = Counter((H(i,j)-H(i+1,j))*(V(i,j)-V(i,j+1))
                      for i,j in product(range(1, k), repeat=2))
    assert crosses[1]-crosses[-1] == jumps-1 >= len(holes)-1
    assert crosses[1] <= 2*(k-2*len(holes))

    # Integer indices suffice; no angle or coordinate files are inputs or outputs.
    U = [('U', i, j) for i,j in product(I, repeat=2)]
    D = [('D', i, j) for i,j in holes]

    def support(t):
        kind, i, j = t
        if kind == 'D':
            return (2*j, 1), (2*i, 1), (0, 2)
        return (2*j-1, 2*int(j > r[i])), (2*i-1, 2*int(i > c[j])), (1, 0)

    width = (2*k, 2)
    for t in U+D:
        x, y, h = support(t)
        for z in (x, y):
            assert ge(z, h) and ge(sub(width, z), h)
    pairs = Counter()
    for a,b in combinations(U+D, 2):
        x, y, _ = support(a)
        u, v, _ = support(b)
        X, Y = distance(x, u), distance(y, v)
        L = X[0]+Y[0], X[1]+Y[1]
        kind = a[0]+b[0]
        if kind == 'UU':
            assert ge(X,(2,0)) or ge(Y,(2,0))
        elif kind == 'DD':
            assert ge(L,(0,4))
        else:
            assert kind == 'UD'
            assert ge(X,(1,2)) or ge(Y,(1,2)) or ge(L,(2,2))
            _, i, j = a
            _, p, q = b
            same_row, same_col = i in (p,p+1), j in (q,q+1)
            if same_row and same_col:
                assert X == Y == (1,1)
                pairs['UD_pins'] += 1
            elif same_row:
                assert ge(X,(3,1))
            elif same_col:
                assert ge(Y,(3,1))
            else:
                assert ge(L,(6,-2))
        pairs[kind] += 1
    assert pairs == {'UU':19110, 'DD':10, 'UD':980, 'UD_pins':20}
    return dict(uprights=len(U), diamonds=len(D), full_count=len(U)+len(D),
                pinned_width='14+1/sqrt(2)', wall_tests=4*(len(U)+len(D)),
                diamond_cap=(2*k+1)//5, pairs=dict(pairs), jumps=jumps,
                positive_terms=crosses[1], negative_terms=crosses[-1])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    print(json.dumps(dict(local_table=local_table(), witness=witness()), sort_keys=True, indent=2))
