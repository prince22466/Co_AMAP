"""Generate and validate row-infill offers from Submission 13 geometry."""
import argparse
import hashlib
import math
import pathlib
import subprocess
from autoresearch.common.geometry import bounds, grid_side, groups, side
from autoresearch.common.score_official import verify

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=pathlib.Path)
    parser.add_argument('binary', type=pathlib.Path)
    parser.add_argument('out', type=pathlib.Path)
    parser.add_argument('--max-core', default=100, type=int)
    parser.add_argument('--min-core', default=1, type=int)
    parser.add_argument('--focus', type=int, default=0)
    parser.add_argument('--side', type=float, default=0)
    parser.add_argument('--donors', type=int, nargs='+')
    parser.add_argument('--tilt-degrees', type=float,
                        help='Keep only tiles above this inclination from an axis')
    args = parser.parse_args()
    if not ((args.focus == 0 and args.side == 0) or (1 <= args.focus <= 1000 and 2 <= args.side <= 32)):
        parser.error('--focus and --side must be provided together')
    ls = dict(groups(args.baseline))
    old = {n: min(grid_side(n), side(bounds([tuple(map(float,r)) for r in rows])))
           for n, rows in ls.items()}
    small = {n: rows for n, rows in ls.items() if args.min_core <= n <= args.max_core and (not args.donors or n in args.donors)}
    if args.tilt_degrees is not None:
        small = {n: [r for r in rows if abs(math.remainder(float(r[2]),math.pi/2)) >
                                                  math.radians(args.tilt_degrees)]
                 for n, rows in small.items()}
        small = {n: rows for n, rows in small.items() if rows}
    data = [" ".join(str(old.get(n,grid_side(n))) for n in range(1,1001)),f"{len(small)} {args.focus} {args.side}"]
    for n, rows in small.items():
        data.append(str(len(rows)))
        data.extend(' '.join(r) for r in rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w') as f:
        f.write('id,n,square_id,x,y,angle\n')
        f.flush()
        subprocess.run([str(args.binary.resolve())],input='\n'.join(data),text=True,stdout=f,check=True)
    accepted = []
    for n, rows in groups(args.out):
        direct = verify((n,rows))
        transported = verify((n,[tuple(repr(float(v)) for v in r) for r in rows]))
        if direct[2] is not None and transported[2] is not None:
            worst=max(float(direct[2]),float(transported[2]))
            if worst < old.get(n,grid_side(n))-1e-7:
                accepted.append((n,worst))
    print({'input_sha256':hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
           'seeds':len(small),'offers':len(list(groups(args.out))),
           'accepted_after_decimal_and_float64':accepted}, flush=True)

if __name__ == "__main__":
    main()
