"""Emit a screened FeMoCo angle family and verify its exact logical behavior.

This deliberately does not call the chemistry acceptance gate on fixtures
already known to be invalid. A receipt proves exact angle loading only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas, load_angle_words
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
from compact_qrom import build_compact
from banked_anf import build_banked
from measured_copy import build_measured


def emit(d,word_bits,choice):
    how,split=choice["method"],choice["split"]
    if how=="banked-anf":
        c=build_banked(d,word_bits,split,choice["bank_bits"],compress_output=True)
    elif how=="gray-prefix":
        c=build_compact(d,word_bits,split)
    elif how=="measured-copy":
        c=build_measured(d,word_bits,split)
    else:
        raise ValueError(f"Unknown compiler: {how!r}")
    if c.operation_statistics().num_toffoli_like!=choice["T"]:
        raise AssertionError(f"Static and native Toffoli counts differ for {choice!r}")
    return c


def check(fixture, plan, outfile, *, seed=212671):
    words=load_angle_words(fixture)
    b,J=plan["beta"],plan["J"]
    circuits=[emit(d,b,c) for d,c in zip(batch_deltas(words,J),plan["banks"],strict=True)]
    peak=max(c.num_qubits for c in circuits)
    if peak>plan["MAX_ANGLE_Q"] or peak>128:
        raise AssertionError("emitted angles exceeded the planned cap")
    actual, reg, total_t = recover_words_from_circuits(
        circuits,num_vectors=len(words), num_angles=words.shape[1], shots_per_address=64,seed=seed,
    )
    np.testing.assert_array_equal(actual,words)
    if round(total_t)!=2*plan["angle_T"]:
        raise AssertionError("Cumulative static Toffoli count did not match the simulator")
    receipt=dict(status="EXACT_ANGLE_XOR_VERIFIED",claims="logical angle-family only; not chemistry validity",
        source_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        angles=len(circuits),max_angle_qubits=peak,
        address_count=len(words),shots_per_address=64,seed=seed,angle_T=total_t,
        beta=reg.brot,J=reg.batch_size,compiler_mix={m:sum(x["method"]==m for x in plan["banks"]) for m in {x["method"] for x in plan["banks"]}},
        conditional_score=plan["score"],conditional_Lambda_eff_assumption="see static planning receipt")
    outfile.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz",type=Path)
    p.add_argument("screen",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(a.npz,json.loads(a.screen.read_text())["plans"][0],a.out)


if __name__=="__main__":
    main()
