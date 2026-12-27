"""Build the V76 runtime patch for the V72 occupancy and trajectory kernels."""

def patch_source(src):
    if 'def _v76_total_band(' in src:
        raise ValueError('occupancy runtime patch already applied')

    def replace(old, new, count=1):
        nonlocal src
        if src.count(old) != count:
            raise ValueError(f'expected {count} occurrence(s): {old[:90]}')
        src = src.replace(old, new)

    replace('def _condition_nonnegative_columns(p,total):', '''def _v76_total_band(pre, post, room, width):
    """Only coefficients N..N-width+1 of pre[room] * post[room+1].

    Nonnegative, normalized FP64 tables. At the edges one factor is the
    exact delta at zero. In the interior a valid correlation computes the
    required band without forming the other 2*N+1-width coefficients.
    Keep the old convolution for short/wide bands where it is cheaper.
    """
    left, right = pre[room], post[room+1]
    if room == 0:
        return right[::-1][:width]
    if room + 1 == len(pre) - 1:
        return left[::-1][:width]
    n = len(left)
    if n < 128 or 3*width >= n:
        return np.convolve(left,right)[:n][::-1][:width]
    padded = np.empty(n + width - 1, dtype=left.dtype)
    padded[:width-1] = 0.
    padded[width-1:] = left
    return np.correlate(padded, right[::-1], 'valid')[::-1]


def _condition_nonnegative_columns(p,total):''')
    replace('''            v=np.convolve(pre[i],post[i+1])[:N+1]
            out[i,:width]=tilted[i,:width]*v[::-1][:width]''',
            '''            band=_v76_total_band(pre,post,i,width)
            out[i,:width]=tilted[i,:width]*band''')
    replace('''   v=np.convolve(pre[i],post[i+1])[:N+1]
   # Keep support/invalid negative behavior of reference.
   valid=p[i,:width]>0
   out[i,:width]=np.where(valid,p[i,:width]*v[::-1][:width],0.)''',
            '''   band=_v76_total_band(pre,post,i,width)
   # Keep support/invalid negative behavior of reference.
   valid=p[i,:width]>0
   out[i,:width]=np.where(valid,p[i,:width]*band,0.)''')
    replace('''        for k in range(C):
            pre[i+1, k:] += pre[i, :C-k] * p[i, k]
            suf[j, k:] += suf[j+1, :C-k] * p[j, k]''',
            '''        # Compute the same truncated polynomial products in NumPy.
        pre[i+1] = np.convolve(pre[i], p[i])[:C]
        suf[j] = np.convolve(suf[j+1], p[j])[:C]''')
    replace('''    dp = np.full(C, -np.inf)''',
            '''    if C == 1 and np.all(p == 1.):
        # Aggregate zero has exactly one feasible joint assignment.
        return np.zeros(R, np.int32)
    dp = np.full(C, -np.inf)''')
    replace('''            delta,days=self._clock_delta(p32,s)''',
            '''            if H == 0:
                # The zero-total posterior cannot be tilted. Still count matching
                # days and update all historical, timing and future-forecast state.
                delta=None
                days=sum(bool(d[2][s]) for d in self._completed[self._group])
            else:
                delta,days=self._clock_delta(p32,s)''')
    replace('''N=int(round(N));R=len(event);initial=initial_dist(R,N);actual_ok=True
  if self.prev_total is None:now=initial;''',
            '''N=int(round(N));R=len(event);actual_ok=True
  if self.prev_total is None:now=initial_dist(R,N);''', count=2)
    replace('''def log_poisson(k,lam):
 k=np.asarray(k,int);lam=np.maximum(np.asarray(lam,float),1e-12);mx=int(np.max(np.maximum(k,0))) if k.size else 0;lg=np.array([math.lgamma(j+1) for j in range(mx+1)],float);return -lam+np.maximum(k,0)*np.log(lam)-lg[np.maximum(k,0)]''',
            '''# Immutable numerical constants (not predictions, history or weights).
_V76_LOG_FACTORIAL = np.array([math.lgamma(j+1) for j in range(1025)], float)
_V76_LOG_FACTORIAL.setflags(write=False)
def log_poisson(k,lam):
 k=np.maximum(np.asarray(k,int),0);lam=np.maximum(np.asarray(lam,float),1e-12);mx=int(k.max()) if k.size else 0
 lg=_V76_LOG_FACTORIAL if mx < _V76_LOG_FACTORIAL.size else np.array([math.lgamma(j+1) for j in range(mx+1)],float)
 return -lam+k*np.log(lam)-lg[k]''')
    return src
