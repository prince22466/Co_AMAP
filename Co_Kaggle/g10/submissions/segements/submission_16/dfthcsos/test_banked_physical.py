"""Verify clean banked output-basis circuits on arbitrary incoming words."""
import unittest
import kickmix as km
import numpy as np
from banked_physical import active_output_basis, indices, build_banked
from compact_qrom import bit_table
from dfthcsos.scoreinfra.circuits import register_layout


class PhysicalBankTests(unittest.TestCase):
    def assert_oracle(self, delta, brot, low_width, bank_bits):
        rng=np.random.default_rng(312)
        count=len(delta)
        n=(count-1).bit_length()
        width=brot*delta.shape[1]
        rows=bit_table(delta,brot)
        layout=None
        circuit=build_banked(delta,brot,low_width,bank_bits)
        layout=register_layout([circuit])
        out=km.array([q for word in layout.words for q in word])
        addresses=np.tile(np.arange(1<<n),64)
        addr=((addresses[None]>>np.arange(n)[:,None])&1).astype(bool)
        saved=rng.integers(0,2,(width,len(addresses)),dtype=np.int8).astype(bool)
        expected=np.zeros_like(saved)
        valid=addresses<count
        expected[:,valid]=rows[addresses[valid]].T
        sim=km.Simulator(len(addresses),seed=714,debug_print=False)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(layout.selection,addr)
        sim.write_across_shots(out,saved)
        work=[km.q(i) for i in range(circuit.num_qubits) if i not in layout.public_qubits]
        for target in (saved^expected,saved):
            sim.do(circuit)
            np.testing.assert_array_equal(sim.read_across_shots(layout.selection),addr)
            np.testing.assert_array_equal(sim.read_across_shots(out),target)
            self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
            if work:
                self.assertFalse(np.any(sim.read_across_shots(work)))

    def test_linear_dependencies(self):
        z=np.random.default_rng(12).integers(0,2,(92,3)).astype(bool)
        rows=np.column_stack((z,z[:,0]^z[:,2],z[:,1],np.zeros(92,dtype=bool)))
        basis,deps=active_output_basis(rows)
        self.assertEqual(len(basis),3)
        self.assertEqual(len(deps),3)
        for j,k in deps.items():
            value=np.zeros(len(rows),dtype=bool)
            for i in indices(k):
                self.assertIn(i,basis)
                value^=rows[:,i]
            np.testing.assert_array_equal(value,rows[:,j])

    def test_output_conjugation(self):
        rng=np.random.default_rng(13)
        for n in (10,16,23,48):
            x=rng.integers(0,8,(n,1))
            delta=np.column_stack((x, x^((x&1)<<2), x))
            for low in (1,2,3):
                for banks in (1,min(3,(n-1).bit_length()-low)):
                    self.assert_oracle(delta,3,low,banks)
    def test_zero_tables_with_dirty_target(self):
        self.assert_oracle(np.zeros((12,2),dtype=np.int64),3,2,1)


if __name__=="__main__":
    unittest.main()
