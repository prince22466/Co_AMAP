"""Read recent public width scalars only; official v20 counterfactual, never an offer."""
import argparse, csv, hashlib, json, math
from decimal import Decimal as D, localcontext, getcontext
from pathlib import Path
from autoresearch.common.geometry import grid_side
from autoresearch.common.score_official import load_sides,score_from_lengths
from autoresearch.common import metric_v20

getcontext().prec=180

PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
SIDES='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
V20='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
GOAL=22.04
TH=D("0.0000001")
FUDGE=D("0.000001")

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def side(row):
    if 'side' in row:return D(row['side'])
    with localcontext() as c:
        c.prec=180
        return D(row['numerator'])/D(row['denominator'])

def score(n,s):
    return max(0.,metric_v20.score_puzzle(n,float(s))) if s is not None else metric_v20.infeasible_score(n)

def widths(base):return {n:D(v) if v is not None else D(grid_side(n)) for n,v in base.items()}

def compare(records,base):
    W=widths(base);out=[]
    for row in records:
        n=row['n'];s=side(row);g=W[n]-s
        out.append(dict(**row,public_s=str(s),owned_s=str(W[n]),margin_against_S13=str(g),
            direct_signed_metric_difference=score(n,base[n])-score(n,s),
            material_breakthrough=g>TH))
    return out

def macros(seeds,base,pad,frames=False):
    selected={}
    W=widths(base)
    for n,L,id in seeds:
        k=int(L)
        spans=[]
        if not frames:spans=[(n,n,L,0)]
        else:
            prev=0
            for t in range(32-k):
                count=min(1000,n+t*(2*k+t))
                d=L+t
                spans.append((prev+1,count,d,t))
                if count==1000:break
                prev=count
        for a,b,w,t in spans:
            for d in range(a,b+1):
                s=w+(pad if (t or d!=n) else D(0))
                if W[d]-s<=TH:continue
                if d>s*s:raise AssertionError((id,n,d,s))
                if d not in selected or s<selected[d][0]:
                    selected[d]=(s,n,t,id)
    return selected

def bottle(base,chosen):
    full=score_from_lengths(base)
    new=dict(base)
    for n,(s,o,t,id) in chosen.items():new[n]=str(s)
    val=score_from_lengths(new)
    totals=[]
    for n,(s,o,t,id) in sorted(chosen.items()):
        g=score(n,base[n])-score(n,s)
        z=metric_v20.infeasible_score(n)-score(n,s)
        totals.append(dict(n=n,width=str(s),seed=o,frame=t,result=id,gain=g,grid_penalty=z))
    delta=math.fsum(t['gain'] for t in totals)
    assert abs((full-val)-delta)<1e-12
    bump=max((t['grid_penalty'] for t in totals),default=0.)
    keep=max((t['gain'] for t in totals),default=0.)
    # For any cap on the worst fallback penalty, select every positive offer
    # beneath it. Optimizing over observed caps checks every relevant subset.
    options=[(0.,0.,[])]
    for p in sorted(set(t['grid_penalty'] for t in totals)):
        good=[t for t in totals if t['grid_penalty']<=p+1e-15]
        options.append((math.fsum(t['gain'] for t in good)-p,p,[t['n'] for t in good]))
    robust=max(options)
    worst=max(totals,key=lambda t:t['grid_penalty'],default=None)
    return dict(pinned_metric=metric_v20.METRIC_VERSION,base_score=full,target=GOAL,changed_destinations=len(totals),
          optimistic_gain=delta,counterfactual_score=val,fraction_of_required_gain=delta/(full-GOAL),
          worst_single_grid_penalty=bump,worst_single_grid_destination=worst['n'] if worst else None,
          after_one_grid_fallback_score=val+bump,after_single_verified_S13_revert_score=val+keep,
          optimal_worst_one_grid_gain=robust[0],optimal_worst_one_grid_destinations=robust[2],details=totals)

def run(S13,sides,man,out):
    assert sha(S13)==PIN and sha(sides)==SIDES and sha(Path('autoresearch/common/official_v20.ipynb'))==V20
    assert metric_v20.METRIC_VERSION==20
    base=load_sides(sides)
    raw=json.loads(man.read_text());entries=compare(raw['upper'],base)
    seen={}
    for v in entries:
        n=v['n'];s=D(v['public_s'])
        ms=seen.get(n,None)
        if ms is None or s<D(ms['public_s']):seen[n]=v
    best=[v for n,v in sorted(seen.items())]
    roots=[(v['n'], D(v['public_s']),v['id']) for v in best if v['material_breakthrough']]
    assert len(roots)>=2
    scen=dict(direct=bottle(base,macros(roots,base,D(0))),
              frame_zero_transport=bottle(base,macros(roots,base,D(0),frames=True)),
              frame_1e_6=bottle(base,macros(roots,base,FUDGE,frames=True)))
    lost={}
    for n,s,i in roots:
        lost[str(n)]=bottle(base,macros([(n,s,i)],base,FUDGE,frames=True))
    out.write_text(json.dumps(dict(S13=PIN,sides=SIDES,notebook=V20,scalars_sha=sha(man),
      source_records=len(entries),unique_counts=len(best),outside_pose_data_used=False,
      accepted_owned_candidates_from_this_score_audit=0,actual_local_score_gain=0.,
      material_gap_threshold=str(TH),published_status={'lower_or_existing_only':raw['ultralight_lower_and_exact']},
      per_count=best,historical=entries,hypothetical=scen,hypothetical_seedwise=lost,
      disclaimer='Public sides only. V20 computed from substituted lengths; no external geometry evaluated. Framed geometry is a projection; no submission.'),indent=2)+'\n')
    print('roots',roots,flush=True)
    for k,s in scen.items():print(k,s['changed_destinations'],s['optimistic_gain'],s['counterfactual_score'],s['after_one_grid_fallback_score'],s['optimal_worst_one_grid_gain'],flush=True)
    return scen

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("s13",type=Path);a.add_argument("sides",type=Path)
    a.add_argument("manifest",type=Path);a.add_argument("out",type=Path);p=a.parse_args();run(p.s13,p.sides,p.manifest,p.out)
