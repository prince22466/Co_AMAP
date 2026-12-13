"""Five real targets: leverage-first trio plus two lower-tilt contingency seeds."""
from argparse import ArgumentParser
import itertools,json,math
from pathlib import Path
from autoresearch.common.geometry import SIZES, grid_side
from autoresearch.common.score_official import load_sides,score_from_lengths,file_hash
from autoresearch.common import metric_v20
from ..ultra_transfer.line_budget import threshold
from .projection import PIN,SIDES,per
FRONTIER='999a67e066df5afea2d241e475a8a52458445e9f33bdbe7cefff481128d3b449'
GLOBALS={318:17.992,190:13.992,115:10.992}

def offers(base,seed,L):
    k=int(L);out={}
    for t in range(int(33-L)):
        side=L+t
        cap=min(1000,seed+t*(2*k+t))
        for n in range(1,cap+1):
            old=base[n] or grid_side(n)
            g=per(n,old)-per(n,side)
            if g>1e-8 and (n not in out or g>out[n][0]):out[n]=(g,side)
    return out

def combine(base,seeds):
    local=score_from_lengths(base)
    dest={}
    for v in seeds:
        for n,item in v.items():
            dest[n]=max(dest.get(n,(0.,0.)),item)
    gain=math.fsum(item[0] for item in dest.values())
    fallback=max((metric_v20.infeasible_score(n)-per(n,item[1]) for n,item in dest.items()),default=0.)
    return dict(gain=gain,n_sizes=len(dest),score=local-gain,after_worst_grid=local-gain+fallback)

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('sides',type=Path);a.add_argument('frontier',type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES and file_hash(z.frontier)==FRONTIER
    b=load_sides(z.sides)
    bounds={int(n):(float(u),float(l)) for n,u,l in json.loads(z.frontier.read_text())['numeric_bounds']}
    def details(n,L):
        lo=max(bounds[n][1],math.sqrt(n))
        k=grid_side(n)
        assert b[n] is None and bounds[n][0]>=k-1e-7 and lo<L<k
        t=threshold(n,L)['spacing_limit_screen']
        count=max(t['min_nonaxis'],n-int(L)**2)
        return dict(n=n,grid=k,side=L,lower_reference=lo,min_tilted=count,
                    mean_folded_deg=t['mean_folded_deg'])
    prim=[(details(n,L),offers(b,n,L)) for n,L in GLOBALS.items()]
    bank=[]
    for n in range(6,101):
        k=grid_side(n);L=k-.02
        if b[n] is not None or k*k-n<=5 or bounds[n][0]<k-1e-7 or max(bounds[n][1],math.sqrt(n))>=L:continue
        d=details(n,L)
        if d['min_tilted']<=14:bank.append((d,offers(b,n,L)))
    # Reserve two distinct lower-cost shell backups. Optimize after dropping
    # n318 entirely, since its dominance otherwise hides backup overlap.
    fixed=[s for _,s in prim[1:]]
    pairs=[((a[0]['n'],c[0]['n']),combine(b,[*fixed,a[1],c[1]])['after_worst_grid'],(a,c))
           for a,c in itertools.combinations(bank,2) if a[0]['grid']!=c[0]['grid']]
    _,_,chosen=min(pairs,key=lambda x:(x[1],x[0]))
    candidates=[*prim,*sorted(chosen,key=lambda row:-combine(b,[*fixed,row[1]])['gain'])]
    dest=[x[1] for x in candidates]
    r=dict(scope='conditional score planning; none of these five widths has a legal witness',
           exact_baseline=score_from_lengths(b),candidate_ranking=[],
           backup_search=dict(max_tiles=100,max_minimum_tilted=14,shrink=.02,pair_count=len(pairs),criterion='minimize worst-grid conditional score without n318'),
           three_primary=combine(b,dest[:3]),all_five=combine(b,dest),without_318=combine(b,dest[1:]),
           leave_one_family_out={n['n']:combine(b,[d for j,d in enumerate(dest) if j!=i])for i,(n,_)in enumerate(candidates)})
    for i,(d,s) in enumerate(candidates):
        r['candidate_ranking'].append(dict(priority=i+1,**d,alone=combine(b,[s]),through_here=combine(b,dest[:i+1])))
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
