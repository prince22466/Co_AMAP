"""Combine continued coefficients and exactly equivalent completed words."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from unlock_sixth import official, bill

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("s14","continued","completed","output"):
        p.add_argument(x,type=Path)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.continued,allow_pickle=False) as g, np.load(a.completed,allow_pickle=False) as h:
        d=dict(g); new=h["actual"]
        assert int(g["bits"])==int(h["bits"])==6 and g["w"].shape==h["w"].shape
        np.testing.assert_array_equal(g["actual"][:pair.n],new[:pair.n])
        np.testing.assert_array_equal(edges,h["tree_edges"])
    old=d["actual"]
    w=d["w"]
    def rows(words):
        u=reconstruct_u_vectors(words[pair.n:]/32,edges)
        return pair.feature(u)
    delta=float(np.max(np.abs(rows(new)-rows(old))))
    assert delta<3e-14
    e2, u=official(new,w,pair,edges,w.shape[1])
    prior=float(official(old,w,pair,edges,w.shape[1])[0])
    assert abs(e2-prior)<2e-10
    x=(w.transpose(0,2,1)@pair.feature(u)).reshape(-1,t.shape[0])
    save=a.output.with_suffix(".npz")
    np.savez_compressed(save,**{**d,"u":u,"actual":new,
                                "words":new[pair.n:].reshape(*w.shape[:2],-1)})
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    result=dict(continued_sha256=sha(a.continued),completed_sha256=sha(a.completed),
                combined_sha256=sha(save),max_quadratic_row_delta=delta,E2_Ha=e2,
                continued_E2_Ha=prior,assembled_rank_at_1e_8=int(np.linalg.matrix_rank(x,tol=1e-8)),
                resources=bill(new,w.shape))
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":
    main()
