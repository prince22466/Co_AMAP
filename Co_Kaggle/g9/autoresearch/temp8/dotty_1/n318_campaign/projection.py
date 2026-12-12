"""Model n318 frame transfers with the pinned v20 metric, not proposed coordinates."""
from argparse import ArgumentParser
from decimal import Decimal
import hashlib,json,math
from pathlib import Path
from autoresearch.common.geometry import SIZES, grid_side
from autoresearch.common.score_official import load_sides,score_from_lengths,file_hash
from autoresearch.common import metric_v20
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
SIDES='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
GOAL=22.04

def per(n,L):
    return max(0.,metric_v20.score_puzzle(n,float(L)))

def project(base,L,marg=Decimal('0')):
    L=Decimal(str(L))
    w=int(L)
    offers={}
    for t in range(int(33-L)):
        width=L+t+marg
        cap=min(1000,318+t*(2*w+t))
        for n in range(1,cap+1):
            prev=base[n] or grid_side(n)
            g=per(n,prev)-per(n,width)
            if g>1e-8 and (n not in offers or g>offers[n]['gain']):
                bad=metric_v20.infeasible_score(n)-per(n,width)
                offers[n]=dict(n=n,t=t,side=str(width),gain=g,
                               loss_if_grid=bad,baseline_uses_grid=base[n] is None)
    local=score_from_lengths(base)
    projected=local-math.fsum(x['gain'] for x in offers.values())
    top=max(offers.values(),key=lambda x:x['gain'],default=None)
    grid=max(offers.values(),key=lambda x:x['loss_if_grid'],default=None)
    return dict(seed_side=str(L),width_padding=str(marg),count=len(offers),projected=projected,
                worst_revert_n=top and top['n'],after_largest_S13_revert=projected+(top['gain'] if top else 0),
                worst_grid_n=grid and grid['n'],after_largest_grid_fallback=projected+(grid['loss_if_grid'] if grid else 0),
                family_lost=local,offers=list(offers.values()))

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('sides',type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES
    base=load_sides(z.sides)
    sc=[project(base,L) for L in ('17.99999','17.99','17.9847','17.9844','17.98')]
    sc.append(project(base,'17.9844',Decimal('0.000001')))
    def threshold(key):
        lo,hi=17.97459518711171,18.
        if project(base,lo)[key]>=GOAL:return None
        for _ in range(36):
            m=(lo+hi)*.5
            if project(base,m)[key]<GOAL:lo=m
            else:hi=m
        return lo
    print(json.dumps(dict(baseline_sha256=PIN,side_receipt_sha256=SIDES,verified_local=score_from_lengths(base),
                          target=GOAL,scope='hypothetical math only; no legal n318 candidate',
                          existing_neighbor_sides={n:base[n] for n in range(300,326)},
                          thresholds={k:threshold(k) for k in ('projected','after_largest_S13_revert','after_largest_grid_fallback')},
                          scenarios=sc),indent=2))
if __name__=='__main__':main()
