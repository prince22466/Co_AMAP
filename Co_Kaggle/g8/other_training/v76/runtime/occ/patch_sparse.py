"""Optional compact exact-support DP for wide signed-count conditioning."""
helper='''def _v76_compact_signed_dp(p, N):
    """Same nonnegative polynomial products, omitting exact outer zeros only.

    Each pair (offset, coefficients) represents a contiguous slice of the old
    zero-padded vector. Products above the target cannot contribute. Never
    threshold a coefficient or use FFT subtraction. Return None on a numeric
    guard so the original dense and tilted fallback paths remain available.
    """
    R,Q=p.shape
    if np.any(p<0):return None
    proper=p/p.sum(1,keepdims=True)
    def trim(x, offset=0):
        support=np.flatnonzero(x)
        if not len(support):return None
        a,b=int(support[0]),int(support[-1])+1
        return offset+a,x[a:b]
    rows=[trim(row) for row in proper]
    if any(v is None for v in rows):return None
    pre=[None]*(R+1);post=[None]*(R+1)
    pre[0]=post[R]=(0,np.ones(1))
    def advance(cur,row):
        off=cur[0]+row[0]
        if off>N:return None
        v=np.convolve(cur[1],row[1])[:N-off+1];total=v.sum()
        if total<1.e-250 or not np.isfinite(total):return None
        return trim(v/total,off)
    for i in range(R):
        j=R-i-1
        pre[i+1]=advance(pre[i],rows[i]);post[j]=advance(post[j+1],rows[j])
        if pre[i+1] is None or post[j] is None:return None
    out=np.zeros_like(proper)
    for i in range(R):
        off = N-pre[i][0]-post[i+1][0]
        a,b=pre[i][1],post[i+1][1]
        lower=max(rows[i][0],off-(len(a)+len(b)-2))
        upper=min(rows[i][0]+len(rows[i][1])-1,off)
        if lower>upper:return None
        if len(a)<len(b):a,b=b,a
        lo,hi=off-upper,off-lower
        # Coefficients lo..hi only, by a valid correlation of a against b.
        # The aligned window can be shorter than the old N+1 by orders of
        # magnitude, especially after many terms no longer carry mass.
        if len(b)==1:
            val=a[lo:hi+1]*b[0]
        elif len(a)*len(b)<=2048 or (hi-lo)*3>=len(a)+len(b):
            val=np.convolve(a,b)[lo:hi+1]
        else:
            start=lo-len(b)+1;stop=hi+1
            if start>=0 and stop<=len(a):
                window=a[start:stop]
            else:
                window=np.zeros(stop-start)
                u,v=max(0,start),min(stop,len(a))
                window[u-start:v-start]=a[u:v]
            val=np.correlate(window,b[::-1],'valid')
        out[i,lower:upper+1]=proper[i,lower:upper+1]*val[::-1]
    den=out.sum(1,keepdims=True)
    if np.any(den<1.e-250) or not np.isfinite(den).all():return None
    out/=den
    if abs(float((out@np.arange(Q)).sum())-N)>1.e-7*max(1,N):return None
    return out


'''
def patch_source(src):
    if 'def _v76_compact_signed_dp' in src:raise ValueError('compact signed DP already patched')
    mark='def fast_condition(p,N):'
    if src.count(mark)!=1:raise ValueError('expected one fast_condition')
    src=src.replace(mark,helper+mark)
    marker=' p=p/p.sum(1,keepdims=True);pre=np.zeros((R+1,N+1));post=pre.copy();pre[0,0]=post[R,0]=1.'
    if src.count(marker)!=1:raise ValueError('expected one product recurrence')
    return src.replace(marker,''' # Wide signed-event sum: compact polynomial support is beneficial at large
 # totals; short direct-count grids keep the original small dense kernel.
 if N>=512 and R>=16 and N>4*Q:
  result=_v76_compact_signed_dp(p,N)
  if result is not None:return result
'''+marker)
