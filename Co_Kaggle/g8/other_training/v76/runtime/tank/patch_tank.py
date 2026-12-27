"""Lossless V76 speculative snapshot optimization. Input: V76 controller cell source."""
_MARKER = "# V75 timing ablations. Native closure routing is restored by default."
_CONSTRUCTOR = "self._v72_model=V72Backend(V72_ARTIFACT)"
_FREEZE = '''# V76 tank snapshots: offline weights are constants, not rollback state.
# Freeze a controller's deployment copy once, inside the existing model
# allocation guard. No building observations or online state are shared.
from collections.abc import Mapping as _V76Mapping
from types import MappingProxyType as _V76MappingProxy

V76_FROZEN_SNAPSHOT_PARAMETERS = True

class _V76NumericParameters(tuple):
    """Bytes, dtype and shape; return a fresh read-only view per access."""
    __slots__ = ()
    def as_array(self):
        return np.frombuffer(self[0], dtype=self[1]).reshape(self[2])

class _V76FrozenParameters(_V76Mapping):
    __slots__ = ('_data',)
    def __init__(self, value):
        object.__setattr__(self, '_data', _V76MappingProxy(
            {k: _v76_freeze_parameters(v, k) for k, v in value.items()}))
    def __setattr__(self, key, value):
        raise TypeError("frozen V76 parameters")
    def __delattr__(self, key):
        raise TypeError("frozen V76 parameters")
    def __getitem__(self, k):
        v = self._data[k]
        return v.as_array() if type(v) is _V76NumericParameters else v
    def __len__(self): return len(self._data)
    def __iter__(self): return iter(self._data)
    def __deepcopy__(self, memo):
        # Only recursive JSON constants are reachable from this object.
        memo[id(self)] = self
        return self

def _v76_freeze_parameters(v, field=None):
    if type(v) is dict:
        return _V76FrozenParameters(v)
    if type(v) is list:
        # These fields already go through np.asarray on each inference call.
        # Keep identical dtype, rank, shape and values, but parse only once.
        if field in ('coef', 'mean', 'std', 'intercept', 'weighted_sign_prior', 'classes'):
            a = np.asarray(v)
            if a.dtype.kind in "bifu":
                return _V76NumericParameters((a.tobytes(order='C'), a.dtype.str, a.shape))
        return tuple(_v76_freeze_parameters(x) for x in v)
    if v is None or type(v) in (str, bool, int, float):
        return v
    raise TypeError("V76 frozen parameters must be decoded JSON")

'''
_NEW_CONSTRUCTOR = """self._v72_model=V72Backend(_v76_freeze_parameters(V72_ARTIFACT)
                    if V76_FROZEN_SNAPSHOT_PARAMETERS else V72_ARTIFACT)"""

_RING_MARKER = "class V72TrajectoryHistory:"
_RING = """# Snapshotting this rolling filter used to copy up to 72 large numeric
# rows on EACH speculative step, although the filter overwrites only one
# complete row. Keep private ring indices + immutable row bytes: overwriting
# one branch cannot mutate another. Logical byte accounting remains dense.
V76_SNAPSHOT_RING_ROWS = True

class _V76SnapshotRing:
    __slots__ = ('_shape', '_rows', 'nbytes')

    def __init__(self, rows, shape):
        self._shape = tuple(shape)
        self.nbytes = int(rows)*math.prod(shape)*8
        self._rows = [None]*rows

    def __getitem__(self, index):
        # A fresh array header prevents shape/stride changes leaking across
        # branches. Immutable bytes also prevent writeability re-enablement.
        data = self._rows[index]
        if data is None: return np.zeros(self._shape, dtype=np.float64)
        return np.frombuffer(data, dtype=np.float64).reshape(self._shape)

    def __setitem__(self, index, value):
        x = np.asarray(value, dtype=np.float64)
        if x.shape != self._shape:
            raise ValueError('invalid V76 trajectory ring row')
        self._rows[index] = x.tobytes(order='C')

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        new._shape = self._shape
        new.nbytes = self.nbytes
        new._rows = self._rows.copy()
        return new

"""
_RING_ALLOC = "self._ring = np.zeros((72,D,R+1,2),float)"
_RING_FAST = """self._ring = (_V76SnapshotRing(72, (D,R+1,2)) if V76_SNAPSHOT_RING_ROWS else
                      np.zeros((72,D,R+1,2),float))"""
_RING_BYTES = """            if isinstance(v, np.ndarray):
                n += v.nbytes"""
_RING_ACCOUNTING = """            if isinstance(v, (np.ndarray, _V76SnapshotRing)):
                n += v.nbytes"""

def patch_source(src: str) -> str:
    """Reject missing/duplicate anchors rather than patching a different release."""
    replacements = ((_MARKER, _FREEZE + _MARKER), (_CONSTRUCTOR, _NEW_CONSTRUCTOR),
                    (_RING_MARKER, _RING + _RING_MARKER), (_RING_ALLOC, _RING_FAST),
                    (_RING_BYTES, _RING_ACCOUNTING))
    for before, after in replacements:
        if src.count(before) != 1:
            raise ValueError("unrecognized V76 tank snapshot/prior/ring source: " + before)
        src = src.replace(before, after)
    return src
