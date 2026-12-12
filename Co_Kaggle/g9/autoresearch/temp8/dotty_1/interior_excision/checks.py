"""Portable compact receipt plus independently saved mechanism contrasts."""
import argparse, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact
from autoresearch.temp8.dotty_1.interior_excision.cut import SOURCE,sha,scan,fromrow,save
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("run",type=Path);a.add_argument("compact",type=Path);z=a.parse_args()
    D=z.run
    assert sha(z.baseline)==SOURCE
    X=json.loads((D/'receipt.json').read_text());S=X['cases'];T=X['no_fit_reentry']
    picks=dict(joint_over_both=max(S,key=lambda r:(min(r['arms'][0]['n']-q['n']for q in r['arms'][1:]),r['arms'][0]['n'])),
         joint_over_outer=max(S,key=lambda r:(r['arms'][0]['n']-r['arms'][2]['n'],r['arms'][0]['n'])))
    rr={n:np.asarray(p,float)for n,p in groups(z.baseline)if n in {r['source']for r in picks.values()}}
    O={}
    for k,j in picks.items():
        n=j['source'];p=rr[n];L=j['target_width'];A=scan((n,p,j['mode'],L))
        assert A['arms']==j['arms']or all(a['raw_selected']==b['raw_selected']for a,b in zip(A['arms'],j['arms']))
        V=[]
        for r in A['arms']:
            Q=fromrow(p,A,r);e=exact(Q,L,D,'contrast_'+k+'_'+r['arm'])
            assert e['side'] and e['side']<=L
            V.append(dict(arm=r['arm'],**e))
        O[k]=dict(donor=n,mode=j['mode'],ceiling=L,witnesses=V)
    save(D/'contrasts.json',O)
    A=[(q,a)for q in T for a in q['case_stats']]
    def minimal(a):
        return {k:v for k,v in a.items()if k in('arm','side','n','added','best_base_entrant_signed_gap','attempted','gain_at_equal_n','nearby_destinations')}
    out=dict(receipt_sha=sha(D/'receipt.json'),contrasts_sha=sha(D/'contrasts.json'),scoped_donors=len(X['sources']),
        width_cases=X['paired_cases'],cartesian_interior_pairs=sum(r['raw_joint_cartesian_pairs']for r in S),
        cartesian_outer_pairs=sum(r['raw_outer_cartesian_pairs']for r in S),
        counts_comparison={**X['counts_comparison'],'joint_under_independent':sum(r['arms'][0]['n']<r['arms'][1]['n']for r in S)},
        exact_calibrations=X['calibration'],mode_summary=X['mode_summary'],
        t287_method_scope=[dict(mode=j['mode'],width=j['target_width'],base_counts=[r['n']for r in j['arms']])for j in S if j['source']==182],
        t287_reentry=[dict(mode=j['mode'],width=j['width'],arms=[minimal(r)for r in j['case_stats']])for j in T if j['source']==182],
        no_fit_reentry=dict(cases=len(T),arms=len(A),poses=sum(a['attempted']for j,a in A),
           base_safe_poses=sum(a['eligible']for j,a in A),arms_adding_any=sum(a['added']>0 for j,a in A),max_added=max(a['added']for j,a in A)),
        known_exact_outputs=X['exact_verification'],strongest_method_contrasts=O,score_delta_verified=0.,
        passing_exact_destinations=X['distinct_direct_improvements'],passing_precursors=X['precursor_gates_not_score'])
    save(z.compact,out)
if __name__=='__main__':main()
