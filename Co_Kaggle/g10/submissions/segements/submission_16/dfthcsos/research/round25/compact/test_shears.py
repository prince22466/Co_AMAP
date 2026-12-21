"""Known-answer common waveform, rank-one retraction and exact dirty oracle."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import build_angle_k_circuit,batch_deltas
from check_words import check
from rebase_lookup import wrap
from function_shears import null_functions,intersection,compose,indexbits,packed,bit_table
from emit_shears import apply


def main():
    rows,nf=27,75
    before=np.zeros((rows,nf),np.int64)
    before[:3,0]=1  # nonzero frozen one-body control, independent of desired mask
    signal=np.asarray([3,5,7,9,10,19,23])
    before[signal,2]=4
    before[signal,9]=8
    # Δ[0] carries bit 14 in group 0; Δ[1] carries the same
    # waveform via bits 9 and 14. Extra bits on disjoint addresses.
    before[12,3]=2
    before[13,10]=16
    d=batch_deltas(before,8)
    y=[packed(bit_table(q,6)) for q in d]
    guard=7
    a=null_functions(y[0],guard,None);b=null_functions(y[1],guard,None)
    carriers=intersection(a,b)
    want=sum(1<<int(i) for i in signal)
    assert any(q[0]==want for q in carriers)
    c0=1<<14;c1=1<<9
    assert compose(y[0],c0)==want==compose(y[1],c1)
    move=dict(delta=0,targets=(1<<5)|(1<<22),rows=signal.tolist(),a=c0,b=c1)
    expect=before.copy();expect[signal,0]^=32;expect[signal,3]^=16
    a0=d.copy()
    ops=apply(a0,move,"multi")
    np.testing.assert_array_equal(a0,batch_deltas(expect,8))
    # Add a second noncommuting operation in Δ0 to exercise inverse ordering.
    move2=dict(delta=0,targets=1<<6,rows=signal.tolist(),a=1<<5,b=1<<5)
    ops+=apply(a0,move2,"multi")
    expect[signal,1]^=1
    np.testing.assert_array_equal(a0,batch_deltas(expect,8))
    with TemporaryDirectory() as td:
        td=Path(td)
        for i,chunk in enumerate(d):
            baseline=build_angle_k_circuit(chunk,6)
            new=wrap(baseline,[(s,t) for j,s,t in ops if i==j][::-1])
            assert new.num_qubits==baseline.num_qubits
            assert new.operation_statistics().num_toffoli_like==baseline.operation_statistics().num_toffoli_like
            new.to_file(td/f"angle_k_{i}.kmb",format="kmb")
        np.savez_compressed(td/"submission.npz",angle_words=expect)
        check(td,seed=52144)
    print("PASS: common waveform, whole Δ preservation, noncommuting exact CNOT conjugations")

if __name__=="__main__":
    main()
