"""Check the exact FeMoCo words, plus the XOR law on nonzero word registers."""
from __future__ import annotations

import argparse
from pathlib import Path

import kickmix as km
import numpy as np

from compact_qrom import bit_table
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas, load_angle_words
from dfthcsos.scoreinfra.circuits import read_circuit_family, register_layout


def check(directory: Path, seed: int) -> None:
    words = load_angle_words(directory / "submission.npz")
    circuits = read_circuit_family(directory)
    layout = register_layout(circuits)
    deltas = batch_deltas(words, layout.batch_size)
    if len(circuits) != len(deltas):
        raise AssertionError("Unexpected circuit count")
    width = layout.batch_size * layout.brot
    n = len(layout.selection)
    # Check every valid and padded address with additional random incoming words.
    addresses = np.tile(np.arange(1 << n), 4)
    valid = addresses < len(words)
    out = km.array([x for r in layout.words for x in r])
    addr = ((addresses[None] >> np.arange(n)[:,None]) & 1).astype(bool)
    rng = np.random.default_rng(seed)
    sim = km.Simulator(len(addresses), seed=seed, debug_print=False)
    sim.use_same_registers_as(circuits[0])
    sim.write_across_shots(layout.selection, addr)
    for k, (circuit, delta) in enumerate(zip(circuits, deltas, strict=True)):
        saved = rng.integers(0, 2, (width,len(addresses)), dtype=np.int8).astype(bool)
        sim.write_across_shots(out, saved)
        expected = saved.copy()
        expected[:,valid] ^= bit_table(delta, layout.brot)[addresses[valid]].T
        work = [km.q(i) for i in range(circuit.num_qubits) if i not in layout.public_qubits]
        for target in (expected, saved):
            sim.do(circuit)
            np.testing.assert_array_equal(sim.read_across_shots(out), target)
            np.testing.assert_array_equal(sim.read_across_shots(layout.selection), addr)
            if np.any(sim.read_phase_flipped_across_shots()) or (work and np.any(sim.read_across_shots(work))):
                raise AssertionError(f"ANGLE_{k}: phase/workspace error")
    print(f"PASS: {len(circuits)} circuits × {len(addresses)} inputs × 2 applications; "
          f"{int(np.count_nonzero(valid))} valid input cases per circuit; seed={seed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=90347)
    a = p.parse_args()
    check(a.directory, a.seed)
