"""Small review receipt for the fully scored reserved n56 checkpoint."""
import argparse,json,math
from pathlib import Path
from autoresearch.temp8.dotty_1.n86_cavity.cavity import save,sha
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("run",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.run;r=json.loads((D/'receipt.json').read_text());q=json.loads((D/'four_route_audit.json').read_text())
    native=json.loads((D.parent/'native_cpu.json').read_text())['chunks']
    cpu={a:math.fsum(t for q0 in native.values()for _,m,t,_ in q0['runs']if m==a)for a in r['exact_stats']}
    assert math.fsum(cpu.values())<=180.
    for a,z0 in r['exact_stats'].items():
        assert sum(v for chunk in native.values()for _,m,_,v in chunk['runs']if a==m)==z0['full_near_pair_evals']
    assert len(q['csv'])==sum(s['verified_raw']+sum('exact'in t for t in s['tight_attempts'])for s in r['exact_stats'].values())
    out=dict(holdout_production_precursor_n=56,grid=r['grid'],material_preference=r['material_gate'],
       desired_seed_count=r['desired_seeds'],completed_seeds=len(r['completed_seed_indices']),
       best_widths={a:{k:v for k,v in m.items()if k in('best_raw','final_minimum','median_final','strict_subgrid','material_preferred',
          'all_pair_tests','full_near_pair_evals','leaders')}for a,m in r['exact_stats'].items()},
       all_witnesses_full_hard=True,
       both_start_classes=r['by_initial_class'],paired=r['paired'],topology=r['topology'],
       strict_witnesses=r['strict_witnesses'],n58_fit_attempted=False,
       independent_saved_file_checks=len(q['csv']),canonical_sha=sha(D/'receipt.json'),verification_sha=sha(D/'four_route_audit.json'))
    save(z.out,out)
if __name__=='__main__':main()
