"""Lossless context codec regression: float64 values and byte ordering."""
import tempfile
from pathlib import Path
import unittest
from schema import (FEATURE_SCHEMA, GLOBAL_NAMES, CANDIDATE_NAMES, BUILDING_ZONE_NAMES, FOCAL_ZONE_NAMES)
from pack_factual import pack,unpack,dump

class PackTest(unittest.TestCase):
    def row(self,i):
        n=2;whole=[[0.]*len(BUILDING_ZONE_NAMES) for _ in range(n)]
        whole[i][BUILDING_ZONE_NAMES.index("focal_ahu")]=1.
        focal=[[0.]*len(FOCAL_ZONE_NAMES)]
        # Negative zero must never be treated as byte-equivalent to +0.0.
        focal[0][FOCAL_ZONE_NAMES.index("observed_K")]=-0.0
        return dict(case="a",tick=1,role="native",ahu=i,state_id=f"a:1:{i}",
                    room_slice=[i,i+1],building_zone_count=n,focal_zone_count=1,
                    **FEATURE_SCHEMA,global_features=[.1]*len(GLOBAL_NAMES),
                    candidate_features=[.12345678901234567]*len(CANDIDATE_NAMES),
                    building_zone_features=whole,focal_zone_features=focal,
                    total_end=[.1,.2,.3],tail_end=[.01,.02,.03],observed_sensor_next_K=None)
    def test_exact_gzip_and_xz(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"raw.jsonl"
            source.write_bytes(b"".join(dump(self.row(i)) for i in range(2)))
            for ext in (".gz",".xz"):
                packed=root/("packed"+ext);decoded=root/("decoded"+ext)
                receipt=pack(source,packed);restored=unpack(packed,decoded)
                self.assertEqual(receipt["original_sha256"],restored["original_sha256"])
                self.assertEqual(receipt["rows"],2)
                self.assertEqual(decoded.read_bytes(),source.read_bytes())
                decoded.write_text("wrong")
                with self.assertRaises(ValueError):unpack(packed,decoded)
if __name__=="__main__":unittest.main()
