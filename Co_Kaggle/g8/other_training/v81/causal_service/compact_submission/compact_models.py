"""Lossless representation of the decision-relevant HGB parameters.
Inactive internal-node values and leaf split fields are never read by prediction.
All active split thresholds and leaf values retain their original float64 bits.
"""
import numpy as np
import json

PREFIXES = ('pulse', 'heat_clf', 'heat_reg', 'prior')
def pack(arrays):
    chunks, spec = [], []
    def write(name, a):
        a = np.asarray(a)
        spec.append((name, a.dtype.str, list(a.shape)))
        chunks.append(a.tobytes(order='C'))
    for p in PREFIXES:
        leaf = arrays[p+'_leaf'].astype(bool)
        internal = ~leaf
        for k in ('offset','baseline'):
            write(p+'_'+k, arrays[p+'_'+k])
        write(p+'_leaf_bits', np.packbits(leaf))
        write(p+'_missing_bits', np.packbits(arrays[p+'_missing'][internal]))
        for k in ('feature','left','right'):
            write(p+'_'+k, arrays[p+'_'+k][internal])
        threshold = arrays[p+'_threshold'][internal]
        unique, inv = np.unique(threshold.view(np.uint64), return_inverse=True)
        assert len(unique) <= 65536
        write(p+'_threshold_dict', unique)
        write(p+'_threshold_index', inv.astype(np.uint16))
        write(p+'_value', arrays[p+'_value'][leaf])
    for k in ('heat_idx','iso_x','iso_y','metadata'):
        write(k, arrays[k])
    return b''.join(chunks), spec

def unpack(raw, spec):
    fields = {}
    offset = 0
    for name, dtype, shape in spec:
        n = int(np.prod(shape, dtype=np.int64))
        dt = np.dtype(dtype)
        fields[name] = np.frombuffer(raw, dt, count=n, offset=offset).reshape(shape)
        offset += n*dt.itemsize
    if offset != len(raw):
        raise ValueError('invalid packed model size')
    for p in PREFIXES:
        n = int(fields[p+'_offset'][-1])
        leaf = np.unpackbits(fields.pop(p+'_leaf_bits'), count=n).astype(bool)
        internal = ~leaf
        fields[p+'_leaf'] = leaf.astype(np.uint8)
        f = np.zeros(n, dtype=np.uint8)
        f[internal] = np.unpackbits(fields.pop(p+'_missing_bits'), count=int(internal.sum()))
        fields[p+'_missing'] = f
        for k in ('feature','left','right'):
            key = p+'_'+k
            a = fields[key]
            f = np.zeros(n,dtype=a.dtype); f[internal] = a; fields[key] = f
        f = np.zeros(n,dtype=np.float64)
        f[internal] = fields.pop(p+'_threshold_dict')[fields.pop(p+'_threshold_index')].view(np.float64)
        fields[p+'_threshold'] = f
        a = fields[p+'_value']
        f = np.zeros(n,dtype=a.dtype);f[leaf]=a;fields[p+'_value']=f
    return fields
