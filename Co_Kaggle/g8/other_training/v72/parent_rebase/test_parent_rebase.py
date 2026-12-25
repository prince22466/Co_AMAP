"""Synthetic engineering and exact artifact checks; no simulator/evaluation data."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from build_corrected_parent import (render, sha, digest, CORRECTED_PARENT, TRAINING_PARENT,
                                    TRAINED_MODEL, HISTORICAL_NOTEBOOK, LEARNED_OVERLAY)

PARENT = Path(os.environ['V72_CORRECTED_PARENT'])
ARTIFACTS = Path(os.environ['V72_RESTORED_ARTIFACTS'])
CURRENT = Path(os.environ['V72_FIXTURE_NOTEBOOK'])
OLD_PARENT = Path(os.environ['V72_HISTORICAL_PARENT'])
OLD_NOTEBOOK = Path(os.environ['V72_HISTORICAL_NOTEBOOK'])
EXPECTED_CURRENT = '4ce210457acdbc8d4f7fa502818e47f989853ce62a15c8c0937c62b52e6195cb'


def load_legacy():
    p = ARTIFACTS/'integration/build_notebook.py'
    spec = importlib.util.spec_from_file_location('v72_legacy_fixture', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ParentRebaseTests(unittest.TestCase):
    def test_exact_rebuild_and_historical_training_provenance(self):
        nb, receipt = render(PARENT, ARTIFACTS)
        self.assertEqual(digest(nb), EXPECTED_CURRENT)
        self.assertEqual(nb, CURRENT.read_bytes())
        expected_receipt = Path(__file__).with_name('build.json').read_text()
        self.assertEqual(json.dumps(receipt, indent=2)+'\n', expected_receipt)
        self.assertEqual(receipt['base_v71_sha256'], CORRECTED_PARENT)
        self.assertEqual(receipt['model_training_reference_v71_sha256'], TRAINING_PARENT)
        self.assertEqual(receipt['model_sha256'], TRAINED_MODEL)
        self.assertFalse(receipt['calibration_gate_passed'])
        self.assertFalse(receipt['historical_results_apply_to_rebased_notebook'])

    def test_exact_storage_parent_and_identical_occupancy_tail(self):
        self.assertEqual(sha(PARENT), CORRECTED_PARENT)
        self.assertEqual(sha(OLD_PARENT), TRAINING_PARENT)
        self.assertEqual(sha(OLD_NOTEBOOK), HISTORICAL_NOTEBOOK)
        legacy = load_legacy()
        parent, current, old_parent, old = [json.loads(p.read_bytes()) for p in (PARENT, CURRENT, OLD_PARENT, OLD_NOTEBOOK)]
        # Only Markdown and the exact native vacancy/EOD replacement/code tail
        # differ from the corrected parent. Organizer server cell untouched.
        self.assertEqual(max(len(parent['cells']),len(current['cells'])),3)
        self.assertEqual(current['cells'][2], parent['cells'][2])
        self.assertEqual({k:v for k,v in current.items() if k != 'cells'}, {k:v for k,v in parent.items() if k != 'cells'})
        current_base = legacy.modify_upstream(''.join(parent['cells'][1]['source']))+'\n\n'
        historical_base = legacy.modify_upstream(''.join(old_parent['cells'][1]['source']))+'\n\n'
        current_src, historical_src = ''.join(current['cells'][1]['source']), ''.join(old['cells'][1]['source'])
        self.assertTrue(current_src.startswith(current_base))
        self.assertTrue(historical_src.startswith(historical_base))
        tail = current_src[len(current_base):]
        self.assertEqual(tail, historical_src[len(historical_base):])
        self.assertEqual(digest(tail.encode()), LEARNED_OVERLAY)
        # All tank shell code in the corrected parent remains exact, including
        # the constructor, prepare/finish and physical rollback path.
        corrected_src = ''.join(parent['cells'][1]['source'])
        storage = corrected_src[corrected_src.index('class V71TankSafety:'):]
        self.assertTrue(current_base.endswith(storage+'\n\n'))
        self.assertIn('Version 72', ''.join(current['cells'][0]['source']))

    def test_wrong_parent_rejected(self):
        with self.assertRaisesRegex(ValueError,'exact corrected V71'):
            render(OLD_PARENT, ARTIFACTS)

    def test_tampered_frozen_model_rejected(self):
        # Only small immutable code, metadata and one deliberately altered
        # model are copied; no raw data or historical experiment replay.
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            (fake/'integration').symlink_to(ARTIFACTS/'integration', target_is_directory=True)
            (fake/'PACKAGE_MANIFEST.json').symlink_to(ARTIFACTS/'PACKAGE_MANIFEST.json')
            (fake/'records').mkdir()
            (fake/'records/notebook_build.json').symlink_to(ARTIFACTS/'records/notebook_build.json')
            model = json.loads((ARTIFACTS/'records/model.json').read_text())
            model['training_reference_notebook_sha256'] = CORRECTED_PARENT
            (fake/'records/model.json').write_text(json.dumps(model))
            with self.assertRaisesRegex(ValueError,'Historical evidence mismatch: records/model.json'):
                render(PARENT, fake)


if __name__ == '__main__':
    unittest.main(verbosity=2)
