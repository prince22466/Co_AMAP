"""Condense the reproducible no-fit diagnostic without copying any coordinates."""
from argparse import ArgumentParser
import json
from pathlib import Path
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("run",type=Path);z=a.parse_args()
    def read(v):return json.loads((z.run/f"{v}.json").read_text())
    s,f,q=[read(v)for v in ('screen','frontier','anchor')]
    c=dict(hard_preflight={k:s[k]for k in ('spec','screened_owned_incumbents','two_dense_retained_source_pairs','passing_pairs','rejected')},
           sensitivity={k:f[k]for k in ('pairs_within_four_actual_missing','within_four_and_heterogeneous_with_contact_retention')},
           closest_exact=[{k:v for k,v in x.items()if k!='donor_detail'}for x in f['top_structural_alternates_exact_source_audits'][:8]],
           best_sensitivity={k:dict(pairs=t['pairs'],n_unique=t['n_unique'],examples=[dict(n=u['n'],sources=[g['n']for g in u['donor_pair']])for u in t['samples']])
                    for k,t in f['relaxed_width_sensitivity'].items()},
           exemplar={k:q[k]for k in ('n','W','incumbent','heterogeneity_near_width','low_source_fixed_static_aperture','higher_source_full_polygon_chord_after_best_single_deleted')},
           threshold_example_motion=[r for r in q['higher_source_min_motion_given_single_deletion']if r['angle_guard']in (0.,.05) and r['per_axis_center_guard']in (.005,.006)],
           decision='No new n recommended and no fitting, reservation, score gain or upload.')
    c['exemplar']['source_summary']=[dict(n=u['n'],crop_count=u['cropped_at_gate'],retained_edges=[x['retained_fraction']for x in u['retained_at_gate']],
       tight_n=u['shortest_retains_n'],tight_n_minus1=u['shortest_retains_n_minus_one'],cropped_fit_all_four=u['target_crop_saved_route_audit']['four_routes_fit_test'])for u in q['sources']]
    (z.run/'compact.json').write_text(json.dumps(c,indent=2)+'\n')
if __name__=='__main__':main()
