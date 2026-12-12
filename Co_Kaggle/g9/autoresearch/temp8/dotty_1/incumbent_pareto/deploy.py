"""Per-destination rollout when the experimental n101 remains donor-only."""
from argparse import ArgumentParser
import itertools,json,math
from pathlib import Path
from .rank import SIZE,PADDING,PIN,SIDES,formulas,projection
from autoresearch.common.score_official import load_sides,file_hash,score_from_lengths

def envelope(D):
    R=[]
    for f,G in itertools.groupby(sorted(D,key=lambda x:(x[3],x[0])), key=lambda x:x[3]):
        selected=[x for x in D if x[3]<=f]
        gain=math.fsum(x[2]for x in selected)
        R.append(dict(gain=gain,worst_grid_cost=f,robust_gain=gain-f,
            max_lost_gain_if_revert_S13=max(x[2]for x in selected),
            robust_under_revert=gain-max(x[2]for x in selected),n=len(selected),members=[x[0]for x in sorted(selected)]))
    return R
def n101(b):
    B=formulas(b);L=float(b[101])-.01;raw=projection(101,L,B)
    pool=raw['offers_detail'];donor=[i for i in pool if i[0]!=101]
    A=envelope(donor);whole=A[-1]
    clipped=[dict(cut=f,summary=next((x for x in reversed(A)if x['worst_grid_cost']<=f),None))for f in
             [.003,.005,.01,.015,.02,.025,.03,.035,.04,.045,.05]]
    best_nonempty=max(A,key=lambda x:(x['robust_gain'],-x['worst_grid_cost'],x['gain']))
    best=max([dict(gain=0.,worst_grid_cost=0.,robust_gain=0.,n=0,members=[]),*A],key=lambda x:x['robust_gain'])
    # Independent exhaustive solution for this small subset: dropping a row
    # is allowed even if it is the seed's most geometrically useful descendant.
    enum=0.
    for count in range(1,len(donor)+1):
        for chosen in itertools.combinations(donor,count):
            enum=max(enum,math.fsum(x[2]for x in chosen)-max(x[3]for x in chosen))
    assert abs(best['robust_gain']-enum)<1e-14
    S=score_from_lengths(b)
    def x(i):
        n,L,g,f=i
        d=math.floor(L)-math.floor(float(b[101])-.01)
        return dict(n=n,side=L,baseline_side=float(b[n]),frame_rings=d,
            saving=g,grid_penalty=f,score_if_only_this_eligible_routes_but_grid=S-g+f)
    return dict(S13_score=S,seed_goal=L,S13_n101=float(b[101]),delta=.01,transfers_allow_tile_deletion=True,
        changed_submissions_only_stress=True,does_not_estimate_fallback_probability=True,original_full_including_n101=dict(gain=raw['total'],worst_cost=raw['worst_fallback']),
        worst_absolute_fallback_order=[x(d)for d in sorted(donor,key=lambda u:(-u[3],u[0]))],all_donor_only=whole,
        grid_cost_caps=clipped,pareto=A,best_nonempty_declared=best_nonempty,minimax_safe=best,
        best_if_strict_S13_revert_can_be_guaranteed=max(A,key=lambda v:v['robust_under_revert']))
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("sides",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    assert file_hash(z.sides)==SIDES
    out=n101(load_sides(z.sides));z.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in ('worst_absolute_fallback_order','pareto','grid_cost_caps')},indent=2))
if __name__=='__main__':main()
