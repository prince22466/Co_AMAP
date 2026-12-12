"""Condense the final correspondence and disproof receipts for review."""
from argparse import ArgumentParser
import json
from pathlib import Path
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("run",type=Path);z=a.parse_args()
    Q=json.loads((z.run/'receipt.json').read_text())
    D=json.loads((z.run/'four_route_audit.json').read_text())
    S=Q['actual_static_attempts'];G=Q['array_of_frozen_exterior_disk_obstructions']
    fields=('source','destination','nominal_exact_side_gain','alpha','actual_shifted_post_alpha','max_center_component_residual',
        'max_bearing_mismatch','recombination_minimum_true_SAT_margin','retained_overlap_pair_count','most_penetrating_pair',
        'center_travel_lower_if_exterior_held','lower_bound_blocking_pair')
    def compact(x):return {k:x[k]for k in fields if k in x}
    R={k:Q[k]for k in ['spec','sources','source_rows','accumulated_fixed_cascade','open_alpha_count','interior_robust_count',
                      'strict_count','direct_measured_fractional_near_count','count_actual_four_route_winners',
                      'best_hypothetical_destination_ranking']}
    R['strict_attempt_audit']=dict(n=len(S),sources=sorted({x['n']for x in S}),reached_four_route=sum(x['four_route']is not None for x in S),
        maximum_angular_fractional_endpoint_distance=max(min(x['actual_shifted_post_alpha'],1.-x['actual_shifted_post_alpha'])for x in S),
        best_true_SAT_margin=max(x['static']['recombination_minimum_true_SAT_margin']for x in S))
    R['bounded_repair_audit']={k:v for k,v in G.items()if k!='least_blocked_examples'}
    R['bounded_repair_audit']['least_blocked']=[compact(x)for x in G['least_blocked_examples'][:5]]
    R['closest_fractional']=[compact(x)for x in Q['closest_actually_fractional_frames'][:6]]
    R['closest_open']=[compact(x)for x in Q['closest_open_measured_frames'][:4]]
    R['saved_exact_controls']=list(D['csv'])
    (z.run/'compact.json').write_text(json.dumps(R,indent=2)+'\n')
if __name__=='__main__':main()
