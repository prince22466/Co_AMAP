"""Cross-check packed-Gram diagnostic E2 with the unchanged official word evaluator."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from quantized_pursuit import quantize
from dfthcsos.scoreinfra.dfthc_math import build_h1_prime, reconstruct_x
from dfthcsos.verify import evaluate_words, load_inputs, passes_accuracy


def screen(path):
    with np.load(path,allow_pickle=False) as archive:
        u,w,bits,words,edges=(archive[k] for k in ("u","w","bits","words","tree_edges"))
    n=u.shape[-1]
    # Offsets are deliberately zero and H1 is only a word-metric placeholder.
    # Hard benchmark shifts are still loaded and enforced by load_inputs.
    inputs=load_inputs({"U":u,"W":w,"H2_I":w.sum(axis=1),"H1_I":np.array(0.),
                        "Hsym_lower":np.zeros(n*(n+1)//2)})
    ref=inputs.ref
    h1=build_h1_prime(ref["h1_thc"],inputs.S,inputs.beta_1,ref["electrons"],inputs.W,
                      reconstruct_x(u,w))
    _,vectors=np.linalg.eigh(h1)
    first,_=quantize(vectors.T,edges,int(bits))
    table=np.concatenate((first,words.reshape(-1,n-1)))
    metrics=evaluate_words(inputs,table,edges,int(bits))
    if (path.parent/"receipt.json").exists():
        expected=json.loads((path.parent/"receipt.json").read_text())["e2_ha"]
        np.testing.assert_allclose(metrics["error_2"],expected,atol=2e-10,rtol=2e-10)
    return {"scope":"Official word-only chemistry for a diagnostic with zero offsets. No circuits, score, or candidate.",
            "shape":list(w.shape),"bits":int(bits),
            "diagnostic_npz_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
            "official_word_accuracy_pass":passes_accuracy(metrics),
            "metrics":{k:(None if isinstance(x,float) and not math.isfinite(x) else x)
                       for k,x in metrics.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("diagnostic",nargs="+",type=Path)
    args=parser.parse_args()
    reports=[]
    for path in args.diagnostic:
        r=screen(path)
        reports.append(r)
        print(json.dumps(r,allow_nan=False),flush=True)
    args.out.write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

