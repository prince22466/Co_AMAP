"""Unit checks for the exact FeMoCo address-side candidate mechanism."""
from pathlib import Path
import tempfile
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_circuit, batch_deltas
from check_words import check
from address_regroup import A,N,WIDTH,BITS,J,pairs,perm_map,masks_draw
from emit_address import wrap_address

for masks in masks_draw(200, 20261221):
    u=perm_map(masks)
    assert np.array_equal(u[:N],np.arange(N))
    assert np.all(u[N:A]<A) and np.all(u[A:]>=A)
    for k,i in enumerate((0,47,83,133,523,685,1023)):
        for s,t in pairs(masks):i^=((i>>s)&1)<<t
        assert i==u[(0,47,83,133,523,685,1023)[k]]

rng=np.random.default_rng(42)
# Active data only in the first few angle slots keeps this test small
# while still exercising standard recovered address, word, and pad maps.
original=np.zeros((A,75),dtype=np.int64)
original[:,:4]=rng.integers(0,1<<BITS,size=(A,4))
masks=(18,57,20)
p=perm_map(masks)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)
    for j,d in enumerate(batch_deltas(original,J)):
        c=build_angle_k_circuit(np.pad(d,((0,(1<<WIDTH)-len(d)),(0,0))),BITS)
        w=wrap_address(c,masks)
        assert w.num_qubits==c.num_qubits
        assert w.operation_statistics().num_toffoli_like==c.operation_statistics().num_toffoli_like
        w.to_file(path/f"angle_k_{j}.kmb",format="kmb")
    np.savez_compressed(path/"submission.npz",angle_words=original[p[:A]])
    check(path,seed=888)
print("PASS: fixed one-body/padding, actual register order, and exact dirty Xor/undo with CNOT input composition")
