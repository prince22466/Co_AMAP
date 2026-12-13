"""Summarize bounded diagnostic, exact certificates and validated witnesses."""
from collections import Counter
import hashlib,json,sys
from pathlib import Path

def main(root):
    rd=lambda f: json.loads((root/f).read_text())
    trans=rd('transfer3.json');proof=rd('certificates.json');ctrl=rd('controls3.json');tested=trans['trials']
    assert len(tested)==len(proof['certificates'])==8
    assert hashlib.sha256((root/'normalized_donor.csv').read_bytes()).hexdigest()==proof['normalized_donor_sha256']
    assert all(t['deleted']==p['deleted'] for t,p in zip(tested,proof['certificates'],strict=True))
    outcomes=Counter();widths=Counter()
    for t,p in zip(tested,proof['certificates'],strict=True):
        outcomes.update(t['by_status']);last=p['bounds'][-1];assert last['status']=='no_triangle_proved';widths[str(last['W']/proof['units_per_length'])]+=1
    assert proof['known_three_fit_positive_control']['bound']['status']=='triangle_unresolved'
    for c in [trans['initial_full_donor_v20'],trans['matched_recovery']['result']['witness_v20'],ctrl['strictly_three_needed']['two_ejection_add_three']['witness_v20'],ctrl['hidden_mixed_bearing']['result']['witness_v20']]:
        assert set(c)=={'decimal','round_trip','default'} and all(x['reason']=='ok' for x in c.values())
    assert ctrl['strictly_three_needed']['zero_ejection_exact_disk_cells']['cells']==0
    assert all(t['disk_cell_proof']['edges']==0 for t in ctrl['strictly_three_needed']['one_ejection_add_two'])
    s={'target_n':trans['ranking_winner']['n'],'target_side':proof['box_rational'],'donor':241,'frozen':239,'eligible_screened_donors':len(rd('screen.json')),'examined_connected_pairs':len(tested),'angle_triples':sum(outcomes.values()),'numerical_status':dict(outcomes),'offers':sum('offer' in x for x in tested),'exact_all_bearing_conditional_exclusions':sum(widths.values()),'cell_width_to_exclusions':dict(widths),'normalized_donor_sha256':proof['normalized_donor_sha256'],'reference':(root/'reference.txt').read_text().strip()}
    tex=json.dumps(s,indent=2);(root/'summary.json').write_text(tex+'\n');print(tex)
if __name__=='__main__':main(Path(sys.argv[1]))
