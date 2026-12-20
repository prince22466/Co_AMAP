"""Small algebra tests for native-offset-preserving channel compaction."""
import unittest

import numpy as np

from compact_channels import offset_basis, pack_lower, refit_orthogonal_block


class CompactChannelsTests(unittest.TestCase):
    def test_packed_pair_preserves_full_frobenius(self):
        random = np.random.default_rng(42)
        tensor = random.normal(size=(4, 4, 4, 4))
        tensor += tensor.swapaxes(0, 1)
        tensor += tensor.swapaxes(2, 3)
        i, j = np.tril_indices(4)
        weight = np.where(i == j, 1.0, np.sqrt(2.0))
        self.assertAlmostEqual(np.linalg.norm(tensor), np.linalg.norm(pack_lower(tensor, i, j, weight)))

    def test_truncation_retains_offset_norm_and_contraction(self):
        random = np.random.default_rng(43)
        x = random.normal(size=(3, 5, 9))
        offset = random.normal(size=(3, 5))
        p = offset_basis(x, offset, c=3)
        xp = np.einsum("rkp,rkc->rcp", x, p)
        wp = np.einsum("rk,rkc->rc", offset, p)
        np.testing.assert_allclose(p.transpose(0, 2, 1) @ p, np.repeat(np.eye(3)[None], 3, axis=0), atol=1e-14)
        np.testing.assert_allclose(wp[:, 1:], 0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(wp, axis=1), np.linalg.norm(offset, axis=1), atol=1e-14)
        np.testing.assert_allclose(
            np.einsum("rc,rcp->rp", wp, xp), np.einsum("rc,rcp->rp", offset, x), atol=1e-14
        )

    def test_refit_keeps_offset_axis_and_reduces_error(self):
        x = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        target = np.diag([1.25, 0.75, 1.0])
        t, receipt = refit_orthogonal_block(x, target)
        updated = x.copy()
        updated[:, 1:] = t @ x[:, 1:]
        np.testing.assert_array_equal(updated[:, 0], x[:, 0])
        np.testing.assert_allclose(updated[0].T @ updated[0], target, atol=1e-14)
        self.assertLess(receipt["error_2_after_refit"], receipt["error_2_before_refit"])


if __name__ == "__main__":
    unittest.main()
