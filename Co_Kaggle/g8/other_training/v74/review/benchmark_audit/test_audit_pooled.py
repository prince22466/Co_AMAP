import copy
import hashlib
import unittest
import numpy as np
from audit_pooled import opening_starts, valid_receipt, N, V73

class AuditTests(unittest.TestCase):
    def test_initial_occupied_is_not_an_opening(self):
        r=np.zeros((80,2,4));r[0:5,0,0]=1;r[23:50,1,0]=1
        day=np.full(80,0)
        self.assertEqual(opening_starts(r,day), [])
    def test_known_prior_vacancy_and_right_censoring(self):
        r=np.zeros((80,2,4));r[14:20,1,0]=1;r[75:,0,0]=1
        day=np.repeat([0,1],[50,30])
        self.assertEqual(opening_starts(r,day), [14])
        self.assertEqual(opening_starts(r,day,3), [14,75])
    def test_baseline_notebook_receipt_is_pinned(self):
        ah="00"*32; sh=hashlib.sha256(bytes.fromhex(ah)*N).hexdigest()
        pins={"capture_sha256":"a","config_sha256":"b"}
        rec={"case":"case","steps":N,"notebook_sha256":V73,"source_pins":pins,
            "actual_label_timeline_verified":True,"metrics":{"loss":3., "energy":1.,"carbon":1.,"comfort":1.,"action_sha256":sh},
            "local_step_receipts":[{"action":ah} for _ in range(N)]}
        valid_receipt(rec,"case",V73,pins)
        tampered=copy.deepcopy(rec);tampered["notebook_sha256"]="wrong"
        with self.assertRaisesRegex(ValueError,"notebook pin"):valid_receipt(tampered,"case",V73,pins)
        tampered=copy.deepcopy(rec);tampered["local_step_receipts"][0]["action"]="ff"*32
        with self.assertRaisesRegex(ValueError,"action digest"):valid_receipt(tampered,"case",V73,pins)

if __name__=="__main__":unittest.main()
