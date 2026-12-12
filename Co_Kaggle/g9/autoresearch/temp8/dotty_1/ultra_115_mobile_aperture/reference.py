"""Non-offer full-count references: safe decimal transport of owned material."""
import argparse,hashlib,json
from pathlib import Path
from .mobile import BASE,V20,donors,centered
from ..ultra_318.strike import validate

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    b=Path('submission_13.csv')
    assert hashlib.sha256(b.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    Q=donors(b);records=[]
    for n,L in ((109,10.992),(110,10.99995)):
        P=Q[n].copy();P[:,:2]*=(1.+3e-7)
        records.append(validate(out,centered(P,L),n,L))
    (out/'references.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
