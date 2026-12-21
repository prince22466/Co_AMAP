"""Loose support floor and ideal coordinate-chart support floor, by archive."""
import argparse, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from atlas_support_gap import diagnose
from unlock_sixth import sha

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("archives",type=Path,nargs="+");a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    out={}
    for path in a.archives:
        with np.load(path,allow_pickle=False) as dat:
            r,b,c=dat["w"].shape
            u=reconstruct_u_vectors(dat["actual"][pair.n:]/(1<<(int(dat["bits"])-1)),edges)
        magnitude=np.abs(u)
        # Native atlas rows are basis vectors or equal sums of two vectors.
        # Verify exact chart up to trigonometric floating-point roundoff.
        ideal=np.where(magnitude<1e-12,0.,np.where(magnitude>.99,np.sign(u),np.sign(u)*2**-.5))
        np.testing.assert_allclose(ideal,u,rtol=0.,atol=5e-14)
        f,fexact=[pair.feature(x).reshape(r,b,-1) for x in (u,ideal)]
        out[path.stem]=dict(archive_sha256=sha(path),loose=diagnose(t,f),ideal=diagnose(t,fexact))
    a.out.write_text(json.dumps(out,indent=2)+"\n")
