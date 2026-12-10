"""Move the small square in a verified partial packing to a neighboring tile."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.geometry import save_candidates
from autoresearch.temp5.grow_insertions import MixedPressure
from autoresearch.temp5.insertion_disjunction import MIN_SIDE, blockers, close, residual, trial
from autoresearch.temp5.insertion_tracks import retain
from autoresearch.temp5.setup import ROOT, targets


def widths(size,phase,shrink):
    variance = (1.-size**2)*phase
    return np.sqrt(np.array([1.-variance,size**2+variance]))-shrink*np.sin(np.pi*phase)**2


def settle_local(energy,pose,movable,sizes,box,iterations):
    working = pose.copy()

    def objective(flat):
        working[movable] = flat.reshape(-1,3)
        score,gradient,_ = energy.mixed_objective(working.ravel(),sizes,box)
        return score,gradient.reshape(-1,3)[movable].ravel()

    result = minimize(objective,pose[movable].ravel(),method='L-BFGS-B',jac=True,
                      options={'maxiter':iterations,'gtol':1e-10,'ftol':1e-16,'maxls':30})
    working[movable] = result.x.reshape(-1,3)
    return working


def transfer(job):
    n,index,parent,pose,tile,box,mode,seconds,relocation = job
    timer = perf_counter()
    size = parent['size']
    if mode in (3,4):
        profile,turn = (3,None) if mode==3 else (7,90.)
        job = (n,index,parent['source'],pose[:-1],(size,pose[-1]),box,profile,seconds,False,0,turn,2.1)
        r,proposal = trial(job,helper_index=tile,relocation=relocation)
        r.update(parent=parent['index'],tile=int(tile),mode=mode,transfer_residual=r['residual'],
                 transfer_trace=[],wall_seconds=perf_counter()-timer,combined_bound=r['debt_lower_bound'])
        if proposal is not None and r['residual']<=4e-8:
            [[_,smaller]] = r['helper_sizes']
            proposal[[tile,-1]] = proposal[[-1,tile]]
            distance = np.linalg.norm(proposal[-1,:2]-pose[-1,:2],ord=np.inf)
            assert distance>=relocation-2e-8
            r.update(size=smaller,residual=residual(proposal,box,smaller),helper_sizes=[],relocation=float(distance))
        return r,proposal
    shift,margin = (.085,.022) if mode==5 else ((0.,0.),(.085,0.),(.055,.032))[mode]
    prior = np.delete(np.arange(n-1),tile)
    working = np.ascontiguousarray(pose[np.r_[prior,tile,n-1]])
    distances = np.linalg.norm(working[:,None,:2]-working[None,-2:,:2],axis=2)
    movable = distances.min(axis=1)<=2.65
    energy = MixedPressure(ROOT/'grow_energy.dll')
    timeline = []
    for phase in np.linspace(0.,1.,8):
        fitted = widths(size,phase,shift)
        side = box+margin*np.sin(np.pi*phase)**2
        steps = 140 if phase<1. else 340
        if mode==5:
            working = settle_local(energy,working,movable,fitted,side,steps)
        else:
            working = energy.settle(working,fitted,side,steps)
        worst = energy.mixed_objective(working.ravel(),fitted,side)[2]
        timeline.append((float(phase),float(side),float(worst)))
    working[[-2,-1]] = working[[-1,-2]]
    error = residual(working,box,size)
    # Late optimization can recover from a narrow transfer conflict while allowing the new slot to grow.
    half = 3 if mode==2 else 1
    job = (n,index,parent['source'],working[:-1],(size,working[-1]),box,half,seconds,False,0,None,2.1)
    r,proposal = trial(job,parent_size=size if error<=4e-8 else None,hold_size=max(MIN_SIDE,size-.10),
                       repair_mask=movable if mode==5 else None)
    r.update(parent=parent['index'],tile=int(tile),mode=mode,transfer_residual=error,
             transfer_trace=timeline,wall_seconds=perf_counter()-timer)
    if proposal is not None:
        r['helper_sizes'] = []
        return r,proposal
    if error<=4e-8:
        r.update(size=size,residual=error)
        return r,working
    return r,None


def load_states(path,stage):
    with (path/'trials.jsonl').open(encoding='utf-8') as journal:
        details = {r['index']:r for r in map(json.loads,journal)}
    checkpoint = path/('poses.npz' if stage is None else f'poses_{stage:02d}.npz')
    with np.load(checkpoint) as layout:
        for key in layout.files:
            ident = int(key.rsplit('_',1)[1])
            record = details[ident]
            if stage is None:
                record['source'] = f"{record['source']}_tile_{record['tile']}"
            yield record,layout[key]


def run(args):
    coords = list(load_states(args.checkpoint,args.stage))
    specs = {int(r['n']):r for r in targets() if int(r['n']) in args.sizes}
    boxes = {n:float(spec['published_side'])-6e-7 for n,spec in specs.items()}
    best = {n:Decimal(r['incumbent_side']) for n,r in specs.items()}
    library = (ROOT/'grow_energy.dll').resolve()
    for phase in (0.,.19,.5,1.):
        np.testing.assert_allclose(np.sum(widths(.7,phase,0.)**2),1.49,atol=2e-15,rtol=0.)
    np.testing.assert_allclose(widths(.7,0.,.085),[1.,.7],atol=2e-15,rtol=0.)
    np.testing.assert_allclose(widths(.7,1.,.085),[.7,1.],atol=2e-15,rtol=0.)
    args.output.mkdir(parents=True,exist_ok=False)
    starts = []
    index = 0
    for n in specs:
        for parent,pose in retain(coords,n,args.seeds):
            assert residual(pose,boxes[n],parent['size'])<=4e-8
            trust = np.ones(n)
            nearest = blockers(pose,parent['size'],trust,args.pivots)
            for tile in nearest:
                for mode in args.modes:
                    starts.append((n,index,parent,pose,tile,boxes[n],mode,args.seconds,args.move_away))
                    index += 1
    kept = []
    checked = []
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as journal:
        jobs = [pool.submit(transfer,job) for job in starts]
        for done,future in enumerate(as_completed(jobs),1):
            row,pose = future.result()
            journal.write(json.dumps(row)+'\n')
            journal.flush()
            if pose is not None and row['residual']<=4e-8:
                # The last tile has changed, so comparisons are now specific to that tile.
                row['source'] = f"{row['source']}_tile_{row['tile']}"
                kept.append((row,pose))
            if done%8==0 or done==len(jobs):
                print(f'Completed {done}/{len(jobs)} transfers ({len(kept)} checked)',flush=True)
        selected = [item for n in specs for item in retain(kept,n,args.finalists)]
        np.savez_compressed(args.output/'poses.npz',**{f"case_{r['n']}_{r['index']}":x for r,x in selected})
        refs = [pool.submit(close,(r,x,boxes[r['n']],float(best[r['n']]),library,margin,tune))
                for r,x in selected for margin,tune in ((0.,args.tune),(.025,0))]
        for future in as_completed(refs):
            r,margin,trace,rows,checks,error,polish = future.result()
            n,index = r['n'],r['index']
            checked.append(dict(n=n,index=index,margin=margin,trace=trace,checks=checks,violation=error,
                                angle_polish=polish))
            lengths = [record['side'] for record in checks.values()] if checks else []
            if lengths and all(lengths):
                side = max(map(Decimal,lengths))
                save_candidates(args.output/f'closest_{n}_{index}_{margin:.3f}.csv',{n:rows})
                if side<best[n]:
                    best[n] = side
                    wins[n] = rows
                    save_candidates(args.output/'verified_improvements.csv',wins)
                    print(f'n={n}: v20 accepted {side}',flush=True)
    largest = {n:max((r['size'] for r,_ in kept if r['n']==n),default=None) for n in specs}
    summary = dict(transfers=len(starts),verified_partial=len(kept),largest=largest,
                   refits=checked,best={n:str(v) for n,v in best.items()})
    (args.output/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--stage',type=int)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--modes',nargs='+',choices=(0,1,2,3,4,5),default=[0,1,2],type=int)
    parser.add_argument('--seeds',type=int,default=2)
    parser.add_argument('--pivots',type=int,default=3)
    parser.add_argument('--seconds',type=float,default=3.)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--tune',type=int,default=10)
    parser.add_argument('--move-away',type=float,default=0.,help='Minimum coordinate displacement from the old small tile')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if (min(args.seeds,args.pivots,args.seconds,args.finalists,args.workers)<=0 or
            min(args.tune,args.move_away)<0 or (args.stage is not None and args.stage<0)):
        parser.error('Use positive search budgets and nonnegative checkpoint and polish counts')
    if args.move_away and any(mode not in (3,4) for mode in args.modes):
        parser.error('--move-away requires exact modes 3 or 4')
    run(args)
