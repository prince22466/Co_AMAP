"""Small audit of the rectangle border separations and compact research receipt."""
import argparse,itertools,json
from pathlib import Path
from autoresearch.temp8.dotty_1.hetero_rectangles.pack import K,sha,save

def grid_geom(B,cut):
    E=[[round(r[k]*K)for k in ('x','y','w','h')]for r in B]
    for (a,b,w,h),(x,y,s,t) in itertools.combinations(E,2):
        assert a+w<=x or x+s<=a or b+h<=y or y+t<=b
    seams=[]
    for d in (0,1):
        for j in sorted({r[d]+r[d+2]for r in E}):
            L=[i for i,r in enumerate(E)if r[d]+r[d+2]<=j]
            R=[i for i,r in enumerate(E)if r[d]>=j]
            if L and R and len(L)+len(R)==len(E):seams.append((d,j,L,R))
    assert bool(seams)==cut
    return dict(block_count=len(E),integer_envelope_side=max(max(r[0]+r[2]for r in E),max(r[1]+r[3]for r in E)),
                admissible_first_guillotine_cuts=len(seams),pair_checks=len(E)*(len(E)-1)//2)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("run",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.run;r=json.loads((D/'receipt.json').read_text());g=r['full_preflight'];W=g['width_cases'];O=r['five_box_non_slicing']
    cases=[]
    for q in O:
        if 'non_slicing_assembly'in q:
            a=grid_geom(q['non_slicing_assembly']['blocks'],False)
            b=grid_geom(q['same_box_DP_guillotine']['blocks'],True)
            assert a['integer_envelope_side']==round(q['best_non_slicing_side']*K)
            assert b['integer_envelope_side']==round(q['best_guillotine_side']*K)
            cases.append(dict(n=q['n'],slicing=b,non_slicing=a))
    save(D/'block_audit.json',dict(checked_five_sets=cases,receipt_sha=sha(D/'receipt.json')))
    anchors=[min(W,key=lambda z:abs(z['wall']-x))for x in (22.98,29.98,29.995)]
    save(z.out,dict(source_ids=g['donors'],missing=g['missing_preregistered_donors'],modules=len(g['library']),
       physically_nonsquare_modules=sum(abs(v['w']-v['h'])>=K//20 for v in g['library']),
        ceiling_crop_tests=sum(x['rectangular_ceiling_cases']for x in g['harvest']),
        occupied_preprune_pairs=sum(x['raw_paired_cells']for x in g['harvest']),
        width_cases=len(W),mixed_tried=sum(q['mixed_slicing_placements']for q in W),
        anisotropic_tried=sum(q['anisotropic_placements']for q in W),
        wins_over_one=sum(q['mixed']['n']>q['one_module_n']for q in W),wins_over_grid=sum(q['mixed']['n']>q['grid_n']for q in W),
        five_tuple_tests=len(O)-1,real_assignments=sum(q['tested_order_and_bearing_assignments']for q in O[1:]),
        five_tuples_with_nonsquare_real_donor=sum(any(b['src'] and abs(b['w']-b['h'])>=.05 for b in q['same_box_DP_guillotine']['blocks'])for q in O[1:]),
        min_non_slicing_minus_equivalent_slicing=min(q['best_non_slicing_side']-q['best_guillotine_side']for q in O[1:]if q['best_non_slicing_side']),
        anchors=anchors,all_saved_physical=r['saved_physical'],
        actual_score_delta=r['dedup_direct_score_gain'],hypothetical_only=r['hypothetical_exact_witness_frame_score'],
        main_sha=sha(D/'receipt.json'),four_route_sha=sha(D/'four_route_audit.json'),block_audit_sha=sha(D/'block_audit.json')))
if __name__=='__main__':main()
