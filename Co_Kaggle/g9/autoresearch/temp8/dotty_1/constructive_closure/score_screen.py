"""Enumerate certified-construction widths from existing sides, not coordinates."""
from argparse import ArgumentParser
import csv, hashlib, json, math
from decimal import Decimal as D
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def screen(path):
    with path.open() as f:
        rows=[(int(r['n']),D(r['L'])) for r in csv.DictReader(f)]
    assert [n for n,_ in rows]==list(range(1,1001))
    base={n:L or D(math.isqrt(n-1)+1) for n,L in rows}
    eps=D('0.00000010')
    sources=[(n,L) for n,L in rows if L]
    winners={}; families={}; ops=0
    for n,L in sources:
        for m in range(1,math.isqrt(1000//n)+1):
            # m by m disjoint copies; then upright columns at their right
            # and upright rows across the top. Crop arbitrary surplus labels.
            width=L*m; count=n*m*m; k=int(width)
            for t in range(math.isqrt(1000)+2-k):

                W=width+t
                cap=min(1000,count+t*(2*k+t))
                for dst in range(1,cap+1):
                    ops+=1
                    gain=base[dst]-W
                    if gain<=eps: continue
                    rec=(W,n,L,m,t,cap)
                    fam="repeat" if m>1 else ("frame" if t else "crop")
                    fam_best=families.setdefault(fam,{})
                    if dst not in fam_best or rec<fam_best[dst]:fam_best[dst]=rec
                    if dst not in winners or rec<winners[dst]:winners[dst]=rec
    def report(out):
        return dict(n_dest=len(out), projected_score_gain=math.fsum(float(base[j]-v[0])/math.sqrt(j) for j,v in out.items()),
                    cases=[dict(n=j,old=str(base[j]),width=str(v[0]),seed=v[1],seed_side=str(v[2]),replicate=v[3],frame=v[4],cap=v[5]) for j,v in sorted(out.items())])
    return dict(sides_sha=sha(path),n_sources=len(sources),n_evaluations=ops,epsilon=str(eps),
                by_family={k:report(v) for k,v in sorted(families.items())},union=report(winners))

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('sides',type=Path);z=p.parse_args()
    print(json.dumps(screen(z.sides),indent=2))
