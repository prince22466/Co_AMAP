"""Small review receipt and independent saved-layout duplicate audit."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
from autoresearch.temp8.dotty_1.n26_soft_rigid.run import identity,ARMS
def load(D,a,s,r):
    m=r['summary'][a]
    q=m['best_per_seed'][str(s)]
    for v in m['tight_attempts']:
        if v['seed']==s and v.get('exact',{}).get('side')==q:
            return np.asarray(next(groups(D/v['exact']['csv']))[1],float)
    v=next(x for x in r['arms']if x['seed']==s and x['arm']==a)
    assert v['exact']['side']==q
    return np.asarray(next(groups(D/v['exact']['csv']))[1],float)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("run",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.run;r=json.loads((D/'receipt.json').read_text());q=json.loads((D/'four_route_audit.json').read_text())
    n=json.loads((D.parent/'native_cpu.json').read_text())['chunks']
    cpu={a:math.fsum(t for q0 in n.values()for _,m,t in q0['runs']if m==a)for a in ARMS}
    assert math.fsum(cpu.values())<=130.
    S=r['summary']['rounded']['seeds_reaching_near']
    from itertools import combinations
    checks=[]
    for i,j in combinations(S,2):
        c=identity(load(D,'rounded',i,r),load(D,'rounded',j,r))
        checks.append(dict(seeds=[i,j],closest_D4_permutation_geometry=c))
    for v in r['qualifying_topology_seeds']:
        s=v['seed'];R=load(D,'rounded',s,r)
        C=[(arm,j,identity(R,load(D,arm,j,r))) for arm in ARMS[1:]for j in range(16)]
        assert all(not c['duplicate']for a,j,c in C)==(v['duplicate_control']is None)
    # Runtime output is separate in native_cpu.json, preserving canonical results across runs.
    save(z.out,dict(benchmark='sealed n26 10x independent method calibration',reference_side=r['analytic_reference'],
       gates=r['checks'],gate_pass=r['passes'],best_side_separation=r['advantage_over_best_control'],
       recovery_90pct_threshold=r['recovery_threshold'],near_known_threshold=r['near_known_threshold'],
       hard_only_and_equal_area_control_no_seed_pose_import=True,advance_to_production=False,all_pair_budget=r['budget'],
       result_widths={a:{k:v for k,v in m.items()if k in ('best_raw','final_minimum','median_final','reaches_near_known','recovered_90pct','topologies_at_near','best_seed')}for a,m in r['summary'].items()},
       comparable_identities_of_recovered_saved_bytes=checks,paired=r['paired'],topology=r['topology'],
       exclusive_rounded_seeds=[q0['seed']for q0 in r['qualifying_topology_seeds']if q0['passes_topology']],
       independent_exact_csv_count=len(q['csv']),main_sha=sha(D/'receipt.json'),verification_sha=sha(D/'four_route_audit.json')))
if __name__=='__main__':main()
