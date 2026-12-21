"""Audit E1 transfer invariants and identify exact emitted lookup circuits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("physical",type=Path);p.add_argument("revised",type=Path)
    p.add_argument("lookup",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    digest=lambda v:hashlib.sha256(v.read_bytes()).hexdigest()
    d=np.load(a.physical,allow_pickle=False)
    m=np.load(a.revised,allow_pickle=False)
    keys=("U","W","H1_I","Hsym_lower","tree_edges","bits")
    for k in keys:
        np.testing.assert_array_equal(d[k],m[k])
    n=m["U"].shape[-1]
    wd,wm=d["angle_words"],m["angle_words"]
    np.testing.assert_array_equal(wd[n:],wm[n:])
    receipt=a.lookup/"lookup.json"
    if not receipt.is_file():
        receipt=a.lookup/"receipt.json"
    lookup=json.loads(receipt.read_text())
    assert int(lookup["checks"])>0 and lookup["archive_sha256"]==digest(a.revised)
    np.testing.assert_array_equal(wm,np.load(a.lookup/"submission.npz")["angle_words"])
    hashes={v.name:digest(v) for v in sorted(a.lookup.glob("angle_k_*.kmb"))}
    assert len(hashes)>0
    a.output.write_text(json.dumps(dict(
        physical_source_sha256=digest(a.physical),final_candidate_sha256=digest(a.revised),
        unchanged=[*keys,f"all_{len(wm)-n}_two_body_rows"],
        one_body_words_changed=int(np.count_nonzero(wm[:n]!=wd[:n])),
        native_offset_entries_changed=int(np.count_nonzero(m["H2_I"]!=d["H2_I"])),
        lookup_file_sha256=hashes,
        need_unchanged_official_full_verifier_for_score=True),indent=2)+"\n")

if __name__=="__main__":
    main()
