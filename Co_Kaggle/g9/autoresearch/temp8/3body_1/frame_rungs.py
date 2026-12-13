"""Find count/side tradeoffs for a single hypothetical family, using S13."""
import argparse
from pathlib import Path
import math
import numpy as np
from portfolio import read, side

def lift(base,n,L):
    previous=0
    gains=np.zeros(1001)
    for t in range(int(33-L)):
        cap=min(1000,n+t*(2*math.floor(L)+t))
        sizes=np.arange(previous+1,cap+1)
        gains[sizes]=np.maximum(0,(base[sizes]-L-t)/np.sqrt(sizes))
        previous=cap
    return gains

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    args=parser.parse_args()
    layouts=read(args.baseline)
    old=np.array([0]+[1+math.isqrt(n-1) for n in range(1,1001)],dtype=float)
    for n,rows in layouts.items():
        old[n]=min(old[n],side(rows))
    total=math.fsum(old[n]/math.sqrt(n)-1 for n in range(1,1001))
    # Bound for the hardened baseline includes the measured 2.14e-8 cost.
    required=total+2.1422452e-8-22.04
    print("tiles,projected_gain_at_17.9847,projected_gain_at_17.95,break_even_side,improved_sizes_at_break_even")
    for n in range(305,319):
        l,h=math.sqrt(n),18.
        if lift(old,n,l).sum()<=required:
            print(n,"unreachable from this family")
            continue
        for _ in range(50):
            m=(l+h)/2
            if lift(old,n,m).sum()>required:
                l=m
            else:
                h=m
        print(f"{n},{lift(old,n,17.9847).sum():.9f},{lift(old,n,17.95).sum():.9f},{l:.9f},{np.count_nonzero(lift(old,n,l)>1e-8)}")

if __name__=="__main__":
    main()
