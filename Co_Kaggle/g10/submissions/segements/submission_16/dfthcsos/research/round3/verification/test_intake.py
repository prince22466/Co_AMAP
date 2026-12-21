"""Read-only self-test against the checked-in full local S14/prior receipts."""
import argparse
import copy
from pathlib import Path
import math
import unittest

import intake


def tests(repo, hydrate):
    g10 = repo / "Co_Kaggle/g10"
    official = g10 / "competition_material/google-verifiable-quantum-circuit-compilation/dfthcsos"
    submissions = g10 / "submissions/segements"
    campaign = submissions / "submission_16/dfthcsos"

    class IntakeTests(unittest.TestCase):
        def setUp(self):
            self.official = official
            self.s14 = campaign / "results/s14_official.json"
            self.prior = campaign / "research/round2/receipts/r64-c28-gap-aware-official.json"
            self.path = submissions / "submission_14/dfthcsos"
            self.m = {"shape": [64, 60, 28], "batch_size": 3, "brot": 11}
            self.pass_summary = intake.read_json(self.prior)

        def test_sources(self):
            for file, pin in intake.SOURCE_BLOBS.items():
                with self.subTest(file=file):
                    self.assertEqual(intake.git_blob(official / file), pin)

        @unittest.skipUnless(hydrate, "Use --hydrate only with materialized FCIDUMP")
        def test_reference(self):
            self.assertEqual(intake.pinned_verifier(self.official)["ref"], intake.PIN)

        def test_baseline_receipts(self):
            for name, file, manifest in (
                ("s14", self.s14, {"shape": [65, 60, 60], "batch_size": 8, "brot": 12}),
                ("previous_best", self.prior, self.m),
            ):
                with self.subTest(name=name):
                    receipt = intake.read_json(file)
                    self.assertEqual(intake.git_blob(file),
                                     intake.BASELINES[name + "_default_receipt_git_blob"])
                    self.assertEqual(receipt["submission_sha256"],
                                     intake.BASELINES[name + "_submission_sha256"])
                    self.assertEqual(receipt["score"], intake.BASELINES[name + "_score"])
                    self.assertFalse(intake.validate(receipt, manifest)["passes_30x"])
            self.assertEqual(intake.validate(self.pass_summary, self.m)["previous_best_improvement_ratio"], 1.)
            self.assertTrue(math.isclose(intake.validate(self.pass_summary, self.m)["s14_improvement_ratio"],
                                         1.668295564921572, rel_tol=1e-14))

        def test_candidate_shape_and_circuit_inventory(self):
            self.assertEqual(intake.shape(self.path / "submission.npz"), [65, 60, 60])
            inventory = intake.contents(self.path, 8)
            self.assertEqual(len(inventory), 11)
            self.assertGreater(inventory["angle_k_9.kmb"]["bytes"], 0)
            with self.assertRaises(ValueError):
                intake.contents(self.path, 7)

        def test_bad_pass_not_promoted(self):
            for path, replacement in (
                (("verified_shots",), 3916),
                (("brot",), 10),
                (("batch_size",), 2),
                (("num_circuits",), 24),
                (("submission_sha256",), ""),
                (("score",), self.pass_summary["score"] - 1.0),
                (("score",), float("inf")),
                (("metrics", "error_2"), .0200001),
                (("metrics", "error_1"), float("nan")),
                (("metrics", "Lambda"), 49.),
                (("metrics", "E_gap"), 3.914898),
                (("metrics", "gap_in_domain"), False),
                (("resources", "angles_qubits"), 129),
                (("status",), "FAIL"),
            ):
                with self.subTest(path=path):
                    bad = copy.deepcopy(self.pass_summary)
                    obj = bad if len(path) == 1 else bad[path[0]]
                    obj[path[-1]] = replacement
                    with self.assertRaises(ValueError):
                        intake.validate(bad, self.m)

    return unittest.defaultTestLoader.loadTestsFromTestCase(IntakeTests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("--hydrate", action="store_true", help="Also test the large hydrated reference bytes")
    args = p.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(tests(args.repo, args.hydrate))
    raise SystemExit(0 if result.wasSuccessful() else 1)

