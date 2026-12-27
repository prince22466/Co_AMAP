"""Equivalent 13-row prefix optimization of V74/V75's causal day mixture.

The legacy full-horizon calculation is the fallback on noncanonical donor
storage, malformed/floating-point inputs, or uncertain coverage. No room,
candidate, or safety decision is pruned.
"""
from pathlib import Path

START='def day_count_mixture(hist,n,observed_slot,start,stop,head):'
END='def event_aligned_role(history,obs_slot,H,n):'
CALL='q=day_count_mixture(h,n,s,S,288,0.)'

HELPER = '''
# V75 day-mixture fast path. The only caller uses at most the first 13 bins.
V75_DAY_PREFIX_ENABLED = True

import weakref as _v75_weakref
_v75_checked_day_arrays = {}

def _v75_prefix_eligible(p,h,valid,n):
    # Only ordinary owned read-only storage from completed trajectory days.
    # Cache by identity with weakrefs, never reuse a check for a new array.
    if not (type(p) is np.ndarray and p.dtype == np.float32
            and p.ndim == 3 and p.shape[:2] == (288,n)
            and p.shape[2] >= 1 and p.flags.owndata and not p.flags.writeable
            and type(h) is np.ndarray and h.shape == (288,)
            and h.dtype == np.int32 and h.flags.owndata and not h.flags.writeable
            and type(valid) is np.ndarray and valid.shape == (288,)
            and valid.dtype == np.bool_ and valid.flags.owndata and not valid.flags.writeable
            and valid.all()):
        return False
    old = _v75_checked_day_arrays.get(id(p))
    if old is not None and old[0]() is p and old[1]() is h and old[2]() is valid:
        return old[3]
    # FP64 check supplies strict margin to legacy mixture's 3e-6 rtol.
    # Any canonical row outside this sufficient (not necessary) condition
    # falls back to the full legacy path, not an altered result.
    ok = bool(np.isfinite(p).all() and (p >= 0).all()
              and np.max(np.abs(p.sum(axis=-1,dtype=float)-1.)) <= 1.e-6
              and (h >= 0).all())
    if len(_v75_checked_day_arrays) >= 64:
        _v75_checked_day_arrays.clear()
    _v75_checked_day_arrays[id(p)] = (_v75_weakref.ref(p),_v75_weakref.ref(h),
                                     _v75_weakref.ref(valid),ok)
    return ok

def v75_day_count_prefix(hist,n,observed_slot,start,stop,head):
    if not V75_DAY_PREFIX_ENABLED:
        return day_count_mixture(hist,n,observed_slot,start,stop,head)
    try:
        # Positive weights and strict normalized-donor validation imply the
        # omitted row mass checks. All legacy coverage checks remain.
        if (0 <= observed_slot < start < stop <= 288
                and hist._group in (0,1) and not hist._future_disabled_day
                and np.isfinite(head)):
            result = _v75_day_count_prefix_impl(hist,n,observed_slot,start,stop,head)
            if result is not None:
                return result
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError):
        pass
    return day_count_mixture(hist,n,observed_slot,start,stop,head)

'''

def patch_source(src):
    if src.count(START)!=1 or src.count(END)!=1 or src.count(CALL)!=1:
        raise ValueError('V75 day-mixture anchors changed')
    legacy=src[src.index(START):src.index(END)]
    fast=legacy.replace(START,'def _v75_day_count_prefix_impl(hist,n,observed_slot,start,stop,head):',1)
    pairs = [
        ('    if not active:return None\n',
         '    if not active:return None\n'
         '    if any(not _v75_prefix_eligible(*source[j][0],n) for j in active):return None\n'),
        ('    w=np.exp(logits-logits.max(axis=0))',
         '    w=np.exp(logits-logits.max(axis=0))\n'
         '    if np.any((w>0)&(w<1.e-200)):return None'),
        ('    prob=np.zeros((H,n,K),dtype=float)',
         '    Pfx=min(13,H)\n    prob=np.zeros((Pfx,n,K),dtype=float)'),
        ('        P=p[first+ofs:last+ofs]\n        if P.shape[1]!=n:return None\n        total[L]+=w[k]\n        prob[L,:,:P.shape[2]]+=P*w[k][None,:,None]',
         '        total[L]+=w[k]\n'
         '        last=min(last,start+Pfx)\n'
         '        if last<=first:continue\n'
         '        P=p[first+ofs:last+ofs]\n'
         '        if P.shape[1]!=n:return None\n'
         '        prob[first-start:last-start,:,:P.shape[2]]+=P*w[k][None,:,None]'),
        ('prob.sum(-1),total,rtol=3.e-6', 'prob.sum(-1),total[:Pfx],rtol=3.e-6')
    ]
    for old,new in pairs:
        if fast.count(old)!=1:
            raise ValueError('V75 prefix anchor changed')
        fast=fast.replace(old,new,1)
    result=src.replace(END,HELPER+fast+END,1).replace(CALL,'q=v75_day_count_prefix(h,n,s,S,288,0.)',1)
    compile(result,'<V75 day-prefix patch>','exec')
    return result
