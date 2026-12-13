"""Smaller receipt for a sealed n19 comparison; no new model evaluations."""
import argparse,json,math
from pathlib import Path
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("run",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.run;r=json.loads((D/'receipt.json').read_text());q=json.loads((D/'four_route_audit.json').read_text())
    seeds={a:{int(n)for n,v in s['best_per_seed'].items()if v<=r['recovery_threshold']}for a,s in r['summary'].items()}
    assert len(q['csv'])==sum(s['verified_raw']+sum('exact'in j for j in s['tight_attempts'])for s in r['summary'].values())
    def match(a):
        u=len(seeds['rounded']-seeds[a]);v=len(seeds[a]-seeds['rounded']);n=u+v
        return dict(rounded_only=u,control_only=v,both=len(seeds['rounded']&seeds[a]),
             descriptive_two_sided_exact=min(1.,2.*sum(math.comb(n,i)for i in range(min(u,v)+1))/2**n))
    out=dict(holdout_n=19,reference_side=r['held_reference_only'],recovery_threshold=r['recovery_threshold'],
        budget=r['budget'],no_target_pose_reads=True,actual_production=False,preregistered_gate=r['passes'],
        rounded_best_side_advantage=r['advantage_over_best_control'],ending_shapes_all_full_unit=True,
        methods={a:{k:v for k,v in s.items()if k in ('verified_raw','best_raw','final_minimum','median_final','recovered_90pct','best_seed','sub_grid_seeds')}for a,s in r['summary'].items()},
        paired_effect=r['paired'],post_hoc_frequency_summary={a:match(a)for a in ('hard','equal_area_growth')},
        topology=r['topology'],rounded_passed_topology_only_on_recovered_seeds=r['qualifying_topology_seeds'],
        independent_saved_file_checks=len(q['csv']),main_sha=sha(D/'receipt.json'),verification_sha=sha(D/'four_route_audit.json'),
        verified_reference_delta_best_round=r['summary']['rounded']['final_minimum']-r['held_reference_only'])
    save(z.out,out)
if __name__=='__main__':main()
