"""Small checks of locked source selection and prospective rank stratification."""
import subprocess
import sys
import random
import unittest
from collect_long import stratified_candidates
from assemble_long import manifest,HERE

class LongTests(unittest.TestCase):
    def test_runner_uses_campaign5_provenance(self):
        # The older campaigns also have prepare_data.py, with a different API.
        p = subprocess.run([sys.executable, str(HERE / "run_campaign.py"), "--help"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--manifest", p.stdout)
    def test_strata_and_reproducibility(self):
        menu=[7,3,1,6,9]
        picked=stratified_candidates(menu,random.Random(1))
        self.assertEqual(picked,stratified_candidates(menu,random.Random(1)))
        self.assertIn(picked[0][0],menu[:3]);self.assertEqual(picked[0][2],1/3)
        self.assertIn(picked[1][0],menu[3:]);self.assertEqual(picked[1][2],1/2)
        self.assertEqual(stratified_candidates([4],random.Random(2)),[(4,"random_only_finite",1.)])
    def test_locked_manifest_and_source_fit(self):
        rows=manifest(HERE/"manifest.tsv")
        self.assertEqual(len(rows),11)
        self.assertEqual(sum(r["label_source"]=="prior_short_outcome_selected" for r in rows),4)
        self.assertEqual(sum(r["label_source"]=="prospective_random_development" for r in rows),3)
        self.assertEqual(sum(r["label_source"]=="prospective_blind_holdout" for r in rows),4)

if __name__=="__main__":
    unittest.main()
