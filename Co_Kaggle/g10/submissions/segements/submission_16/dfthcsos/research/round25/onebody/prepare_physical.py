"""Combine frozen molecular rows with their already-fitted native offset."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry",type=Path);p.add_argument("shift",type=Path)
    p.add_argument("out",type=Path);a=p.parse_args()
    with np.load(a.geometry,allow_pickle=False) as dat:
        d=dict(dat)
    with np.load(a.shift,allow_pickle=False) as s:
        if not {"effective_offset","one_body_words"}.issubset(s.files):
            raise ValueError("use the matched learned physical shift and actual one-body words")
        z=s["effective_offset"];new=s["one_body_words"]
    u,w=d["u"],d["w"]
    n=u.shape[-1]
    words=d["actual"].copy();assert words[:n].shape==new.shape
    words[:n]=new
    H2=w.sum(axis=1)+z.reshape(*w.shape[::2])
    physical=d|dict(W=w,U=u,H2_I=H2,H1_I=np.array(0.),
                    Hsym_lower=np.zeros(n*(n+1)//2),angle_words=words,actual=words)
    # Organizer S/beta are set in load_inputs, not adjusted in the fitter.
    pin=load_inputs(physical)
    np.testing.assert_allclose(pin.W,z.reshape(pin.W.shape),rtol=0.,atol=2.e-15)
    np.savez_compressed(a.out,**physical)

if __name__=="__main__":
    main()
