"""Were actual first-occupancy excursions localized or building-wide?
Measured reference bands/room temperatures only, evaluator-side. No guessing
other rooms' actual occupants or unrealized actions, no causal policy introduced.
"""
import json,numpy as np,argparse
from pathlib import Path
from collections import defaultdict, Counter
def run(path):
    ref=json.loads(path.read_text());m=ref['metrics']; S=Counter();N=m['room_tail']
    with np.load(path.with_suffix('.private-npz.npz'),allow_pickle=False) as f:n,T,lo,hi=f['rooms'].transpose(2,0,1)
    for opening in m['opening_windows']:
        t=opening['start_step']; ticks=opening['actual_steps_recorded']
        if t<12 or ticks<3:continue
        S['opening_windows']+=1
        for tt in range(t,t+3):
            occ=n[tt]>0
            if occ.sum()==0:continue
            w=n[tt]/n[tt].sum(); cold=np.maximum(0.,lo[tt]-T[tt]); hot=np.maximum(0.,T[tt]-hi[tt])
            dev=(cold+hot)/5; frac=np.where(dev<=1,dev,1+(dev-1)**2);D=.6*w*frac
            # Is the original controller already reaching band, then letting
            # the room drift out BEFORE the first arrival? Score attribution
            # only; being in band does not prove which command caused it.
            if t>=24:
                bb=(T[t-24:t]>=lo[tt]) & (T[t-24:t]<=hi[tt])
                for j,loss in enumerate(D):
                    if loss<=0:continue
                    p2=np.flatnonzero(bb[:-1,j] & bb[1:,j])+1
                    S['eligible_for_previous_2h_D']+=float(loss)
                    if len(p2):
                        age=(24-int(p2[-1]))*5
                        S['in_band_two_consecutive_samples_previous_2h_D']+=float(loss)
                        S['last_pair_5to15_D' if age<=15 else ('last_pair_20to45_D' if age<=45 else 'last_pair_50to120_D')]+=float(loss)
                    if np.any(bb[:,j]):S['in_band_once_previous_2h_D']+=float(loss)
            for sign,deviation,bound in [('cold',cold,lo),('hot',hot,hi)]:
                # Diagnose realized discomfort, weighted by number of actual people
                # (not fraction of evaluation ticks) so these totals reconcile.
                d=float(D[deviation>0].sum())
                S['opening15_D']+=d
                if not d:continue
                for off in [0,3,6,12]:
                    # Same future opening-time comfort bounds for ALL rooms; causal
                    # quantities are not claimed. Current setpoint may have been wider.
                    gap=(bound[tt]-T[t-off]) if sign=='cold' else (T[t-off]-bound[tt])
                    bad=gap>0;pct=bad.mean();k=f'minus{off*5}m_';S[k+'D_weighted_rooms_outside_share']+=pct*d
                    S[k+'D_when_all_rooms_same_side']+=(pct==1)*d
                    S[k+'D_when_majority_rooms_same_side']+=(pct>.5)*d
                    med=float(np.median(T[t-off])); lo_all=float(T[t-off].min()); hi_all=float(T[t-off].max())
                    S[k+'D_when_range_lt0p5K']+=(hi_all-lo_all<.5)*d
    return S
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,nargs='+');p.add_argument('--out',type=Path);a=p.parse_args()
    res={r.stem:run(r) for r in a.reference};total=Counter()
    for c in res.values():total.update(c)
    res['pooled']=dict(total)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
