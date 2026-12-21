"""Early compiler bill on representative rows, not a physical chart."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from paired_price import plans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    d=dict(np.load(a.archive,allow_pickle=False))
    tab,w=d["actual"],d["w"]
    assert w.shape==(33,64,28) and int(d["bits"])==7
    chunks=tab[76:].reshape(33,64,75)
    prices={}
    for R,B,C in ((33,64,28),(35,64,23),(36,64,22),(35,64,24),(36,64,24),(37,64,22)):
        v=np.concatenate((chunks,chunks[(2,7,13,31),:,:][:R-33]))
        sample=np.vstack((tab[:76],v.reshape(-1,75)))
        prices[f"R{R}-B{B}-C{C}"]=plans(dict(actual=sample,w=np.zeros((R,B,C)),bits=7),[4,5,6])[:3]
        print((R,B,C),prices[f"R{R}-B{B}-C{C}"][0])
    a.out.write_text(json.dumps(dict(seed_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
                   scope="Representative padded-word price only; no claimed chemistry.",
                   arms=prices),indent=2)+"\n")

if __name__=="__main__":
    main()
