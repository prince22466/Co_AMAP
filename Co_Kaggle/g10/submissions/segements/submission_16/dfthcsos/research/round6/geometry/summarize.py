"""Pack exact original FeMoCo geometry receipts without scratch paths."""
import argparse
import json
from pathlib import Path
import math

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("ablation",type=Path)
p.add_argument("outfile",type=Path)
args=p.parse_args()
r=args.ablation
official=json.loads((r/"official-e2.json").read_text())
arms={}
for arm,check in zip(("control","moderate","strong"),official,strict=True):
    run=json.loads((r/arm/"continuous.json").read_text())
    rounded=json.loads((r/arm/"rounded/receipt.json").read_text())
    assert check["diagnostic_npz_sha256"]==rounded["diagnostic_npz_sha256"]
    assert math.isclose(check["metrics"]["error_2"],rounded["e2_ha"],abs_tol=1.e-10,rel_tol=0.)
    assert not check["official_word_accuracy_pass"]
    arms[arm]={"continuous":run,"native":rounded,"unchanged_official_word_check":check}
summary={"scope":"FeMoCo R24/B25/C18 native b6; zero-offset diagnostic, only E2 meaningful; never compiled or scored",
         "selftest":(r/"selftest.log").read_text().strip(),
         "arms":arms}
args.outfile.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
