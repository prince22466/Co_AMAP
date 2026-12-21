"""Small truth-table tests independent of the chemistry metric."""
import unittest

import kickmix as km
import numpy as np

from compact_qrom import bit_table, build_compact
from dfthcsos.scoreinfra.circuits import register_layout


class CompactQromTests(unittest.TestCase):
    def assert_oracle(self, delta, brot, prefix_bits, compiler=build_compact):
        rng = np.random.default_rng(882)
        count = len(delta)
        n = (count - 1).bit_length()
        width = brot * delta.shape[1]
        circuit = compiler(delta, brot, prefix_bits)
        layout = register_layout([circuit])
        out = km.array([q for word in layout.words for q in word])
        # Include the unused address suffix and nonzero incoming words.
        addresses = np.tile(np.arange(1 << n), 64)
        addr = ((addresses[None] >> np.arange(n)[:,None]) & 1).astype(bool)
        saved = rng.integers(0, 2, (width, len(addresses)), dtype=np.int8).astype(bool)
        expected = np.zeros_like(saved)
        valid = addresses < len(delta)
        expected[:,valid] = bit_table(delta, brot)[addresses[valid]].T
        sim = km.Simulator(len(addresses), seed=403, debug_print=False)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(layout.selection, addr)
        sim.write_across_shots(out, saved)
        work = [km.q(i) for i in range(circuit.num_qubits) if i not in layout.public_qubits]
        for target in (saved ^ expected, saved):
            sim.do(circuit)
            np.testing.assert_array_equal(sim.read_across_shots(layout.selection), addr)
            np.testing.assert_array_equal(sim.read_across_shots(out), target)
            self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
            if work:
                self.assertFalse(np.any(sim.read_across_shots(work)))

    def test_partial_and_complete_partitions(self):
        rng = np.random.default_rng(747)
        for n in (2, 3, 5, 8, 9, 23, 65):
            delta = rng.integers(0, 32, (n, 2))
            for p in range(1, (n - 1).bit_length()+1):
                with self.subTest(rows=n, prefix=p):
                    self.assert_oracle(delta, 5, p)

    def test_constant_and_heavily_repeated_rows(self):
        d = np.repeat([[6, 10], [0, 0], [1, 10]], [12, 4, 17], axis=0)
        self.assert_oracle(d, 4, 4)

    def test_invalid_qubit_and_word_depth(self):
        with self.assertRaisesRegex(ValueError, "exceed"):
            build_compact(np.zeros((3976, 10), dtype=int), 12, 4)
        with self.assertRaisesRegex(ValueError, "Out-of-range"):
            build_compact(np.array([[0], [16]]), 4, 1)


if __name__ == "__main__":
    unittest.main()
