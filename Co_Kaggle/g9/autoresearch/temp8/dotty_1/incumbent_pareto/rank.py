"""Score leverage of strictly shortening owned non-grid material; no pose generation."""
import argparse, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import grid_side
from autoresearch.common.score_official import load_sides,score_from_lengths,file_hash
from autoresearch.common import metric_v20
from autoresearch.temp8.dotty_1.n318_campaign.projection import PIN,SIDES
FRONT='999a67e066df5afea2d241e475a8a52458445e9f33bdbe7cefff481128d3b449'
SIZE=np.arange(1,1001)
GOAL=22.04
PADDING=1e-6
D=(.001,.005,.01,.02,.05)
# Explicit parked/recently exhausted campaigns or conflicting agent assignment.
PARKED={29,38,43,56,58,65,67,72,74,75,82,91,92,94,105,106,115,133,138,155,161,163,190,199,212,219,232,242,250,271,274,282,283,295,303,309,318,332,414,456,730,737,738,793,794}
def formulas(base):
    Bs=np.array([float(base[n]) if base[n] else grid_side(n) for n in SIZE])
    Gs=np.array([grid_side(n)for n in SIZE])
    denom=np.sqrt(SIZE)
    normal=Bs/denom-1.
    fallback=np.array([metric_v20.infeasible_score(int(n))for n in SIZE])
    normal=np.array([max(0.,metric_v20.score_puzzle(int(n),float(x)))for n,x in zip(SIZE,Bs)])
    assert abs(normal.sum()-score_from_lengths(base))<1e-11
    # Formula assertion; no inferred approximations allowed.
    for n,l,g in zip(SIZE,Bs,Gs):
        v=max(0.,metric_v20.score_puzzle(int(n),float(l)))
        assert np.isclose(v,(l-math.sqrt(n))/math.sqrt(n),atol=5e-14)
        assert np.isclose(metric_v20.infeasible_score(int(n)),(g-math.sqrt(n))/math.sqrt(n),atol=5e-14)
    return Bs,Gs,denom,normal,fallback
def projection(n,L,state,extended=False):
    """Minimum width per descendant. Include deletion, padding, optional subdivision."""
    Bs,Gs,denom,normal,fallback=state
    # L is the seed's four-route side; allow one extra manufacturing clearance
    # on transfers only. Staged integer frame uses floor(L), subdivision area
    # exactly conserves each unit's placement as s^2 units after dilation.
    dest=np.full(len(SIZE),np.inf)
    k=math.floor(L)
    expanded=[[n,L,False]]
    if extended:
        for a in range(32-k):
            w=L+a;cap=n+a*(2*k+a)
            for s in range(2,int(32/w)+1):
                if s*s*cap>4600:break
                expanded.append((s*s*cap,s*w,True))
    for c,w,scaled in expanded:
        k0=math.floor(w);prev=0
        for t in range(int(33-w)):
            cap=min(1000,c+t*(2*k0+t))
            if cap<=prev:break
            W=w+t+(PADDING if scaled or t>0 or cap!=n else 0.)
            dest[prev:cap]=np.minimum(dest[prev:cap],W)
            prev=cap
    usable=(dest<Bs-1e-9)&(dest>=np.sqrt(SIZE)-1e-11)
    I=np.flatnonzero(usable)
    val=(dest[I]-np.sqrt(SIZE[I]))/denom[I]
    gains=normal[I]-val
    steps=fallback[I]-val
    js=np.argsort(steps,kind='stable')
    risk_js=I[js]
    ideal_robust=np.cumsum(gains[js])-steps[js]
    # Omitting high-fallback substitutions may strictly improve the robust
    # score; all positive gains under any chosen risk cap are selected.
    if len(ideal_robust):
        j=ideal_robust.argmax()
        pos=float(ideal_robust[j])
        threshold=float(steps[js[j]])
        valid=steps<=threshold+1e-15
        robust_count=int(valid.sum())if pos>0. else 0
    else: pos=0.; threshold=0.;robust_count=0;valid=np.zeros(len(I),bool)
    top=int(steps.argmax())if len(steps)else None
    own=n-1 in I
    return dict(seed_side=L,total=float(gains.sum()),targets=len(I),nominal=float(normal.sum()-gains.sum()),
        incumbent_and_other_owned=int(np.count_nonzero(Gs[I]-Bs[I]>1e-9)),new_grid_replacements=int(np.count_nonzero(Gs[I]-Bs[I]<=1e-9)),
        worst_fallback_n=int(SIZE[I[top]])if top is not None else None,
        worst_fallback=float(steps.max(initial=0.)),all_robust=float(gains.sum()-steps.max(initial=0.)),
        safe_robust=max(0.,pos),selected_after_risk_filter=robust_count,
        risk_filter_cutoff=threshold if robust_count else None,
        direct_seed_deployed=bool(own and pos>0 and valid[np.flatnonzero(I==n-1)[0]]),
        targets_if_robust=[int(x)for x in SIZE[I[valid]]]if pos>0 else [],
        offers_detail=[[int(i+1),float(dest[i]),float(g),float(f)]for i,g,f in zip(I,gains,steps)])
def simp(t):return {k:v for k,v in t.items()if k not in ('offers_detail','targets_if_robust')}
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('sides',type=Path);a.add_argument('frontier',type=Path);a.add_argument('out',type=Path);z=a.parse_args();z.out.mkdir(exist_ok=True,parents=True)
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES and file_hash(z.frontier)==FRONT
    b=load_sides(z.sides);state=formulas(b);S=score_from_lengths(b)
    B={int(n):(float(u),float(v)) for n,u,v in json.loads(z.frontier.read_text())['numeric_bounds']}
    unbounded=[n for n in SIZE if n not in B and b[n] and float(b[n])<grid_side(n)-1e-9]
    out=[]; full=[]
    for n,(pub,low) in B.items():
        if n in PARKED or b[n] is None:continue
        L=float(b[n]); lo=max(low,math.sqrt(n))
        if L>=grid_side(n)-1e-9 or L<lo+1e-7:continue
        entry=dict(n=n,S13=L,published_upper=pub,verified_lower=lo,certified_ceiling_delta=L-lo,reported_record_gap=L-pub)
        anchor=projection(n,lo+1e-9,state)
        top=anchor['safe_robust']>S-GOAL
        if top:
            a,c=lo+1e-9,L
            for _ in range(32):
                m=.5*(a+c)
                if projection(n,m,state)['safe_robust']>S-GOAL:a=m
                else:c=m
            cap=a
        else:cap=None
        entry.update(robust_solo_threshold=cap,needed_delta=None if cap is None else L-cap,
                     bound_only=simp(anchor),deltas={})
        for d in D:
            if L-d<=lo:continue
            f=projection(n,L-d,state)
            ext=projection(n,L-d,state,extended=True)
            entry['deltas'][str(d)]=dict(delta=d,**simp(f),optional_subdivision=simp(ext))
            full.append(dict(n=n,delta=d,**f))
        out.append(entry)
    N={x['n']:x for x in out}
    ranking={}
    for d in D:
        k=str(d)
        X=[v for v in out if k in v['deltas']]
        def get(x,y):return x['deltas'][k][y]
        p=[]
        for x in X:
            x0=(get(x,'safe_robust'),get(x,'total'),n_cost(x['n']))
            def dominates(y):
                y0=(get(y,'safe_robust'),get(y,'total'),n_cost(y['n']))
                return y0[0]>=x0[0] and y0[1]>=x0[1] and y0[2]<=x0[2] and y0!=x0
            if not any(dominates(y)for y in X):p.append(x['n'])
        best=sorted(X,key=lambda x:(-get(x,'safe_robust'),-get(x,'total'),x['n']))
        ranking[k]=dict(pareto=sorted(p),safe_first=[x['n']for x in best[:12]],
            unrestricted_first=[x['n']for x in sorted(X,key=lambda x:(-get(x,'total'),x['n']))[:12]])
    R=dict(spec=dict(S13_SHA=PIN,sides_SHA=SIDES,frontier_snapshot_SHA=FRONT,score=S,goal=GOAL,transfer_side_padding=PADDING,excluded=sorted(PARKED),
        excludes_uncovered_by_public_numeric_bounds=len(unbounded),snapshot_covers_through=324,frame_subdivision_secondary_only=True),
        eligible=len(out),ranking=ranking,rankings_and_ceiling=out)
    (z.out/'ranking.json').write_text(json.dumps(R,indent=2)+'\n')
    (z.out/'offers.json').write_text(json.dumps(full,separators=(',',':'))+'\n')
    for d,r in ranking.items():
        print('DELTA',d,'PARETO',r['pareto'])
        for n in r['safe_first'][:8]:
            v=N[n]['deltas'][d];print(n,N[n]['S13'],v['total'],v['safe_robust'],v['targets'],v['worst_fallback_n'],v['new_grid_replacements'],N[n]['needed_delta'])
def n_cost(n):return n
if __name__=='__main__':main()
