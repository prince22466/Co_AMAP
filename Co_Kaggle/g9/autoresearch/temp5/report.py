"""Audit and rank the complete layouts saved by Temp 5 experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from decimal import Decimal, localcontext
import json

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import spans
from autoresearch.common.score_official import file_hash
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.setup import ROOT, targets


def offers():
    main = ('composition30/offers.csv', 'composition32/offers.csv', 'crops/offers.csv',
            'interior/offers.csv', 'row_sweep/offers.csv', 'contact_switch/candidate.csv',
            'layers/exact.csv', 'layers/warm.csv',
            'insertion_refits/verified_improvements.csv', 'junction_scan/verified_improvements.csv',
            'shifted_donors/verified_improvements.csv', 'local_shift/verified_improvements.csv',
            'band_corridors/verified_improvements.csv', 'segmented_bands/verified_improvements.csv',
            'gpu_recombination/verified_improvements.csv', 'growth/verified_improvements.csv',
            'stress_release/verified_improvements.csv', 'joint_seams/verified_improvements.csv',
            'seam_exchange/verified_improvements.csv', 'joint_seeded/verified_improvements.csv',
            'seam_insertions/verified_improvements.csv', 'rotating_contacts/verified_improvements.csv',
            'contact_duals/verified_improvements.csv', 'angle_envelope/verified_improvements.csv',
            'contact_continuation/verified_improvements.csv', 'corner_rehardening/verified_improvements.csv',
            'upright_rehardening/verified_improvements.csv', 'two_lattice_joint/verified_improvements.csv',
            'two_lattice_rehardening/verified_improvements.csv', 'fault_rearrange/verified_improvements.csv',
            'fault_insertion/verified_improvements.csv', 'fault_chain_warm/verified_improvements.csv',
            'fractional_composition/verified_improvements.csv',
            'insertion_capacity/verified_improvements.csv', 'insertion_augmented/verified_improvements.csv',
            'incumbent_capacity/verified_improvements.csv', 'aspect_continuation/verified_improvements.csv',
            'contact_ejections/verified_improvements.csv', 'contact_ejections_pairs/verified_improvements.csv',
            'coupled_ejections/verified_improvements.csv', 'coupled_ejections_wide/verified_improvements.csv',
            'sparse_relief/verified_improvements.csv', 'public_refresh/hopper_verified_improvements.csv',
            'wade_hopper/verified_improvements.csv', 'wade_hopper_followup/verified_improvements.csv',
            'band_growth/verified_improvements.csv', 'band_growth_refits/verified_improvements.csv',
            'refreshed_fault/verified_improvements.csv', 'refreshed_fractional/verified_improvements.csv',
            'refreshed_ejections/verified_improvements.csv', 'rectangle_continuation/verified_improvements.csv',
            'rectangle_seed_refits/verified_improvements.csv', 'coupled_seats/verified_improvements.csv',
            'coupled_seats_sparse/verified_improvements.csv', 'coupled_seats_regional/verified_improvements.csv',
            'coupled_seats_soft/verified_improvements.csv', 'contact_mode_pilot/verified_improvements.csv',
            'contact_mode_near/verified_improvements.csv', 'weld_verification/verified_improvements.csv',
            'weld_warm_refits/verified_improvements.csv', 'weld_soft_refits/verified_improvements.csv',
            'weld_repaired_refits/verified_improvements.csv','weld_ejections/verified_improvements.csv',
            'weld_coupled_seats/verified_improvements.csv','weld_completion_pilot/verified_improvements.csv',
            'weld_completion_pairs/verified_improvements.csv','weld_completion_contacts/verified_improvements.csv',
            'alternate_hopper/verified_improvements.csv', 'adaptive_row_checks/verified_improvements.csv',
            'corners_633_ejections/verified_improvements.csv', 'corners_633_refits/verified_improvements.csv',
            'filled_band_checks/verified_improvements.csv', 'filled_band_hybrids/verified_improvements.csv',
            'filled_band_diverse_checks/verified_improvements.csv', 'balanced_size_pilot/verified_improvements.csv',
            'balanced_size_late/verified_improvements.csv','balanced_growth_pilot/verified_improvements.csv',
            'graft_strict_audit/verified_improvements.csv','graft_repairs/verified_improvements.csv',
            'graft_polished_repairs/verified_improvements.csv',
            'contact_removal_pilot/verified_improvements.csv',
            'rounded_pilot/verified_improvements.csv', 'rounded_late/verified_improvements.csv',
            'dec10_portfolio_checks/verified_improvements.csv', 'dec10_merged_checks/verified_improvements.csv',
            'dec10_family_growth/verified_improvements.csv',
            'dec10_family_insertions/verified_improvements.csv', 'dec10_family_refits/verified_improvements.csv',
            'perimeter_repairs/verified_improvements.csv', 'perimeter_polished_repairs/verified_improvements.csv',
            'shear_pilot/verified_improvements.csv', 'shear_late/verified_improvements.csv',
            'tile_shear_pilot/verified_improvements.csv', 'periodic_pilot/verified_improvements.csv',
            'periodic_hopper/verified_improvements.csv', 'periodic_contact_refits/verified_improvements.csv',
            'binary_splice_repairs/verified_improvements.csv', 'path_splice_repairs/verified_improvements.csv',
            'path_detour_repairs/verified_improvements.csv', 'path_reselected_repairs/verified_improvements.csv',
            'insertion_disjunction_pilot/verified_improvements.csv',
            'insertion_disjunction_angles/verified_improvements.csv',
            'insertion_disjunction_wide/verified_improvements.csv',
            'insertion_disjunction_shrink/verified_improvements.csv',
            'insertion_bands_pilot/verified_improvements.csv', 'insertion_bands_clearance/verified_improvements.csv',
            'insertion_bands_segmented/verified_improvements.csv', 'insertion_bands_more_donors/verified_improvements.csv',
            'insertion_tracks_pilot/verified_improvements.csv', 'insertion_tracks_growth_only/verified_improvements.csv',
            'insertion_transfer_pilot/verified_improvements.csv', 'insertion_transfer_local/verified_improvements.csv',
            'insertion_transfer_exact/verified_improvements.csv', 'insertion_transfer_followup/verified_improvements.csv',
            'insertion_transfer_relocated/verified_improvements.csv',
            'rigid_pressure_pilot/verified_improvements.csv', 'rigid_pressure_seams/verified_improvements.csv',
            'rigid_pressure_reflected/verified_improvements.csv', 'rigid_pressure_reflected_warm/verified_improvements.csv',
            'rigid_pressure_hopper/verified_improvements.csv', 'rigid_pressure_hopper_long/verified_improvements.csv',
            'junction_switches_738/verified_improvements.csv', 'junction_switches_warm/verified_improvements.csv',
            'junction_switches_fixed_frame/verified_improvements.csv', 'junction_switches_hopper/verified_improvements.csv',
            'junction_switches_final_angles/verified_improvements.csv',
            'long_rows_pilot/verified_improvements.csv', 'long_rows_full/verified_improvements.csv',
            'long_rows_crossed/verified_improvements.csv', 'long_rows_checkpoint_fixed/verified_improvements.csv',
            'long_rows_full_fixed/verified_improvements.csv', 'long_rows_far_pocket/verified_improvements.csv',
            'long_rows_box_warm/verified_improvements.csv', 'long_rows_n738_clearance/verified_improvements.csv',
            'long_rows_box_precise/verified_improvements.csv',
            'group_growth_pilot/verified_improvements.csv', 'group_growth_rebalance/verified_improvements.csv',
            'group_growth_small/verified_improvements.csv', 'group_growth_two_pockets/verified_improvements.csv',
            'group_growth_entering/verified_improvements.csv',
            'group_restore_pilot/verified_improvements.csv', 'group_restore_early/verified_improvements.csv',
            'group_restore_rotated/verified_improvements.csv',
            'pocket_full_pilot/verified_improvements.csv', 'pocket_partial_pilot/verified_improvements.csv',
            'pocket_adaptive_full/verified_improvements.csv', 'pocket_adaptive_partial/verified_improvements.csv',
            'pocket_open_shapes/verified_improvements.csv')
    return [*(ROOT/name for name in main), *sorted((ROOT/'row_sweep/families').glob('*.csv')),
            *sorted(ROOT.glob('seam_refill/*/offers.csv')),
            *sorted(ROOT.glob('seam_refill/*/families/*.csv')),
            *sorted(ROOT.glob('*/closest_*.csv'))]


def is_improvement(reference, candidate, goal):
    return candidate<reference and (float(candidate)<float(reference) or candidate<=goal<reference)


def verify_size(job):
    n,spec,reference,considered = job
    target = Decimal(spec['published_side'])
    source_side = Decimal(spec['incumbent_side'])
    controls = evaluate_transports(n,reference)
    assert controls['decimal']['side'] == spec['incumbent_side']
    assert controls['float64_round_trip']['side'] is not None, n
    incumbent_side = max(Decimal(controls[mode]['side']) for mode in ('decimal','float64_round_trip'))
    best, leader = None, None
    trials = []
    for _,path,coords in sorted(considered,key=lambda item:item[0]):
        verifications = evaluate_transports(n,coords)
        checks = [verifications[mode]['side'] for mode in ('decimal','float64_round_trip')]
        accepted = max(map(Decimal,checks)) if all(checks) else None
        trials.append({'n':n,'source':path.as_posix(),'sha256':file_hash(path),
                       'decimal':verifications['decimal'],'roundtrip':verifications['float64_round_trip']})
        if accepted is not None and (best is None or accepted<best):
            best, leader = accepted, (path,coords)
    improved = leader[1] if best is not None and is_improvement(incumbent_side,best,target) else None
    latest = min(incumbent_side,best) if best is not None else incumbent_side
    with localcontext() as ctx:
        ctx.prec = 70
        final = {'n':n,'published_side':str(target),'incumbent_side':str(source_side),
                 'best_accepted_side':str(latest),'remaining_gap':str(latest-target),
                 'closest_checked_alternate':str(best) if best is not None else '',
                 'alternate_source':leader[0].as_posix() if leader else '',
                 'verified_new_improvement':improved is not None, 'target_met':latest<=target}
    print(f'n={n}: checked {len(considered)} distinct alternatives, best side {latest}, target {target}',flush=True)
    return final, trials, improved


def audit(workers=1):
    specs = {int(row['n']):row for row in targets()}
    incumbent = dict(groups(ROOT/'incumbent.csv'))
    results = {n:[] for n in specs}
    seen = set()
    for path in offers():
        if not path.is_file():
            continue
        for n,coords in groups(path):
            if n not in specs or coords == incumbent[n]:
                continue
            key = n,tuple(coords)
            if key in seen:
                continue
            seen.add(key)
            length = float(max(spans(np.asarray(coords,dtype=float))))
            results[n].append((length,path,coords))

    out = ROOT/'audit'
    out.mkdir(exist_ok=True)
    jobs = [(n,spec,incumbent[n],results[n]) for n,spec in specs.items()]
    if workers==1:
        outcomes = list(map(verify_size,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(verify_size,jobs))
    final = [row for row,_,_ in outcomes]
    trials = [trial for _,checks,_ in outcomes for trial in checks]
    improved = {row['n']:pose for row,_,pose in outcomes if pose is not None}
    save_candidates(out/'verified_improvements.csv', improved)
    with (ROOT/'results.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,list(final[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(final)
    (out/'verifications.json').write_text(json.dumps(trials,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    if args.workers<1:
        parser.error('At least one audit worker is required')
    audit(args.workers)
