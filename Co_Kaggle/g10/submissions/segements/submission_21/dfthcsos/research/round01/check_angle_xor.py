"""Independent contract test, not a modification of the official scorer."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import kickmix as km
import numpy as np
from dfthcsos.scoreinfra.circuits import load_circuits, register_layout
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas


def bitplanes(words, n):
    return ((words[None, :] >> np.arange(n)[:, None]) & 1).astype(bool)


def check(path: Path, seed: int, n_random: int, include_basis: bool):
    circuits = load_circuits(path)
    layout = register_layout(circuits)
    with np.load(path / "submission.npz", allow_pickle=False) as p:
        words = p["angle_words"]
    deltas = batch_deltas(words, layout.batch_size)
    assert len(circuits) == len(deltas)
    n = len(words)
    rng = np.random.default_rng(seed)
    # Zero and all ones plus single-bit targets test common polarity/bit bugs.
    width = layout.batch_size * layout.brot
    n_patterns = 2 + (width if include_basis else 0) + n_random
    maxword = (1 << layout.brot) - 1
    patterns = np.zeros((n_patterns, n, layout.batch_size), dtype=np.int64)
    patterns[1, :, :] = maxword
    if include_basis:
        for i in range(width):
            j, b = divmod(i, layout.brot)
            patterns[2 + i, :, j] = 1 << b
    if n_random:
        patterns[-n_random:] = rng.integers(
            0, maxword + 1, (n_random, n, layout.batch_size)
        )
    addr = bitplanes(
        np.tile(np.arange(n, dtype=np.int64), n_patterns), len(layout.selection)
    )
    trials = n * n_patterns
    entries = []
    for k, c in enumerate(circuits):
        sim = km.Simulator(
            batch_size=trials,
            debug_print=False,
            seed=seed + k,
            counting_operations=False,
        )
        sim.use_same_registers_as(c)
        sim.write_across_shots(layout.selection, addr)
        for j, word in enumerate(layout.words):
            sim.write_across_shots(
                word, bitplanes(patterns[:, :, j].ravel(), layout.brot)
            )
        expected = patterns ^ deltas[k][None, :, :]
        sim.do(c)
        mismatch = np.zeros(trials, bool)
        for j, word in enumerate(layout.words):
            mismatch |= np.any(
                sim.read_across_shots(word)
                != bitplanes(expected[:, :, j].ravel(), layout.brot),
                axis=0,
            )
        work = [km.q(i) for i in range(c.num_qubits) if i not in layout.public_qubits]
        entry = {
            "circuit": k,
            "addresses_with_word_mismatch": int(
                mismatch.reshape(n_patterns, n).any(axis=0).sum()
            ),
            "word_mismatch_shots": int(mismatch.sum()),
            "phase_mismatch_shots": int(
                np.count_nonzero(sim.read_phase_flipped_across_shots())
            ),
            "changed_selection_shots": int(
                np.any(sim.read_across_shots(layout.selection) != addr, axis=0).sum()
            ),
            "nonzero_scratch_shots": int(
                np.any(sim.read_across_shots(km.array(work)), axis=0).sum()
            )
            if work
            else 0,
        }
        entries.append(entry)
    return {
        "seed": seed,
        "random_targets_per_address": n_random,
        "basis_included": include_basis,
        "patterns": n_patterns,
        "addresses": n,
        "shots_per_circuit": trials,
        "circuits": entries,
        "pass": all(
            not any(v for k, v in x.items() if k != "circuit") for x in entries
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("submission_dir", type=Path)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--random", type=int, default=8)
    p.add_argument("--basis", action="store_true")
    a = p.parse_args()
    print(json.dumps(check(a.submission_dir, a.seed, a.random, a.basis), indent=2))
