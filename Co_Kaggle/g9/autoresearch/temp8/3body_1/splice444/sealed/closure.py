"""Conflict closure and two physical-center cut tests. No position fitting."""
from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.spatial import cKDTree

from material import ensure, folded, gaps, GAP


def members(u):
    while u:
        lsb = u & -u
        yield lsb.bit_length()-1
        u ^= lsb


def mask(indices):
    return sum(1 << int(i) for i in indices)


def implication(n, i, j):
    M = csr_matrix((np.ones(len(i)), (i,j)), shape=(n,n))
    num, lab = connected_components(M, directed=True, connection='strong')
    edges = [set() for _ in range(num)]
    group = [0]*num
    for a,b in zip(lab[i],lab[j]):
        if a!=b:
            edges[a].add(int(b))
    for k,g in enumerate(lab):
        group[g] |= 1<<k
    answer = {}
    def expand(v):
        if v not in answer:
            q = group[v]
            for w in edges[v]:
                q |= expand(w)
            answer[v] = q
        return answer[v]
    return [expand(v) for v in lab], lab


class Pair:
    def __init__(self, a, b, core, end):
        self.a, self.b, self.n = a, b, len(a)
        D = cKDTree(a[:,:2]).sparse_distance_matrix(cKDTree(b[:,:2]), 1.414214, output_type='coo_matrix')
        i,j = D.row, D.col
        common = (D.data<=1e-6)&(folded(a[i,2]-b[j,2])<=1e-6)
        ua, ub = core.copy(), core.copy()
        ua[i[common]] = ub[j[common]] = False
        self.ua, self.ub = ua, ub
        self.ea, self.eb = ua&end, ub&end
        bad = gaps(a,b,i,j)<GAP
        self.i, self.j = i[bad],j[bad]
        graph = csr_matrix((np.ones(bad.sum()),(self.i,self.j)), shape=(len(a),len(b)))
        graph.sort_indices()
        self.graph = graph
        self.m = maximum_bipartite_matching(graph, perm_type='column')
        self.size = int((self.m>=0).sum())
        if self.size == self.n:
            self.inv = np.argsort(self.m)
            self.R, self.lab = implication(self.n, self.i, self.inv[self.j])

    def maximum_union(self):
        # A = vertices reachable from unmatched A; B = unvisited B.
        left = set(np.flatnonzero(self.m<0))
        right = set()
        inv = {b:k for k,b in enumerate(self.m) if b>=0}
        queue = list(left)
        while queue:
            u = queue.pop()
            for v in self.graph.indices[self.graph.indptr[u]:self.graph.indptr[u+1]]:
                if v not in right:
                    right.add(v)
                    w = inv[v]
                    if w not in left:
                        left.add(w)
                        queue.append(w)
        z = np.vstack((self.a[sorted(left)], self.b[sorted(set(range(self.n))-right)]))
        ensure(len(z)==2*self.n-self.size,'matching cover')
        return z

    def choose(self, U, gate=True):
        x = np.zeros(self.n,bool)
        x[list(members(U))] = True
        y = ~x[self.inv]
        ensure(not (x[self.i]&y[self.j]).any(), 'cross conflict')
        if gate:
            ensure((x&self.ua).sum()>=2 and (y&self.ub).sum()>=2 and
                  (self.ea&~x).any() and (self.eb&~y).any(), 'material')
        return np.vstack((self.a[x],self.b[y]))

    def straight(self):
        """For each projection event t, select A<=t, B>t. Ties are grouped."""
        if min(self.ua.sum(),self.ub.sum()) < 2 or not (self.ea.any() and self.eb.any()):
            return None
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1),(1,-1),(-1,1)]:
            p = self.a[:,0]*dx + self.a[:,1]*dy
            q = self.b[:,0]*dx + self.b[:,1]*dy
            ev, ranks = np.unique(np.r_[p,q], return_inverse=True)
            L, R = np.split(ranks,2)
            def cum(t):
                return np.bincount(t,minlength=len(ev)).cumsum()
            # Same number of retained A as omitted B; exclude every conflict
            # over the half-open interval p_i <= t < q_j.
            i,j = self.i,self.j
            relevant = L[i] < R[j]
            ok = (cum(L)==cum(R)) & (cum(L[i[relevant]])==cum(R[j[relevant]]))
            ok &= (cum(L[self.ua])>=2)&(cum(R[self.ub])<=self.ub.sum()-2)
            ok &= (cum(L[self.ea])<self.ea.sum())&(cum(R[self.eb])>0)
            if ok.any():
                t = ev[np.flatnonzero(ok)[0]]
                U = mask(np.flatnonzero(p<=t))
                ensure(np.all((q[self.m]>t)==(p>t)), 'projection matching')
                return U, [dx,dy,float(t)]
        return None

    def crossed(self, remaining):
        """First guarded four-center crossing with both endpoint omissions.
        Returns (witness or None, compatible tests, exhausted test budget).
        B indices in the logic are the *matched A* indices.
        """
        A = [int(u) for u in np.flatnonzero(self.ua)]
        B = mask(np.flatnonzero(self.ub[self.m]))
        EA = mask(np.flatnonzero(self.ea))
        EB = mask(np.flatnonzero(self.eb[self.m]))
        tests = 0
        if not (EA and EB):
            return None,tests,False
        # The crossing test is between actual pose centers, not averages.
        a = self.a[:,:2].tolist()
        b = self.b[self.m,:2].tolist()
        def orient(x,y,z):
            return (y[0]-x[0])*(z[1]-x[1]) - (y[1]-x[1])*(z[0]-x[0])
        def straddles(x,y,z,w):
            c, d = orient(x,y,z), orient(x,y,w)
            return min(c,d)<-1e-6 and max(c,d)>1e-6
        for u,v in combinations(A,2):
            S = self.R[u] | self.R[v]
            avail = B & ~S
            if avail.bit_count()<2 or not (EA & ~S):
                continue
            for k,l in combinations(members(avail),2):
                if tests>=remaining:
                    return None,tests,True
                tests += 1
                if not straddles(a[u],a[v],b[k],b[l]) or not straddles(b[k],b[l],a[u],a[v]):
                    continue
                forbid = (1<<k)|(1<<l)
                # Omitted B endpoint j means z_j=1; closure then gives the
                # minimal positive assignment. Some A endpoint must stay out.
                for j in members(EB):
                    U = S | self.R[j]
                    if not (U & forbid) and (EA & ~U):
                        return (U,[u,v,int(self.m[k]),int(self.m[l])]),tests,False
        return None,tests,False
