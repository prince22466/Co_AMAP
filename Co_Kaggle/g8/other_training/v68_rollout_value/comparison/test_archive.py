"""Checks for historical reconstruction provenance and isolated comparison."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'archive'))
import compare
from compare_archive import export


class ArchiveTests(unittest.TestCase):
    def test_explicit_missing_global_metadata_not_inferred(self):
        rows = [dict(native_selection=dict(horizon_ticks=10, incumbent_index=0),
                     score_incumbent=1., score_challenger=.9)]
        with self.assertRaises(ValueError):
            compare.selection_summary(rows)
        stats = compare.selection_summary(rows, allow_missing_global=True)
        self.assertEqual(stats['challenger_lower_raw_score'],1)
        self.assertEqual(stats['reference_fallbacks'],'not captured in archive reconstruction')
        self.assertEqual(stats['raw_global_argmin_different_from_emitted'],'not captured in archive reconstruction')

    def test_reconstruct_export_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            arc = HERE/'archive'
            scores, manifest, report = (tmp/f for f in ('scores.jsonl','manifest.json','report.json'))
            export(arc/'receipts',scores,manifest)
            self.assertEqual(scores.read_bytes(),(arc/'original_scores.jsonl').read_bytes())
            self.assertEqual(manifest.read_bytes(),(arc/'replay_manifest.json').read_bytes())
            original = json.loads(manifest.read_text())
            self.assertEqual(original['original_archive_pairs'],64)
            self.assertEqual(original['total_long_baseline_checks'],4)
            result = compare.compare(HERE.parent/'data/pairs.jsonl',scores,
                                 HERE.parent/'results/model.json',report,panel='archive')
            self.assertEqual(result['holdout_pairs'],32)
            self.assertEqual(result['train_pairs'],32)
            self.assertEqual(set(result['horizons']),{'10','48'})
            self.assertEqual(result['promotion'],'not accepted')
            self.assertEqual(report.read_bytes(),(arc/'report.json').read_bytes())


if __name__ == '__main__':
    unittest.main()
