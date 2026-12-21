"""Cross-check exact FeMoCo receipt identities and report candidate gates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from math import isclose

BASELINE = 3355599588.3155375
PINNED_OFFICIAL = 1812083141.9646595
RUNG = BASELINE/PINNED_OFFICIAL + 3.
GATE_HA = .020

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lookup',type=Path);p.add_argument('rotation',type=Path)
    p.add_argument('invariants',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    sha=lambda p:sha256(p.read_bytes()).hexdigest()
    read=lambda p:json.loads(p.read_text())
    e,l,s=map(read,(a.lookup,a.rotation,a.invariants))
    assert e['archive_sha256']==l['archive_sha256']==s['final_candidate_sha256']
    assert sha(a.lookup)==l['lookup_receipt_sha256']
    assert e['checks']>0 and s['need_unchanged_official_full_verifier_for_score']
    assert l['E1_E2_gap_preserved'] and l['unchanged_angle_words']
    R=e['exact_resource_api']
    assert (R['toffoli']*R['qubits']==l['billed_TQ'])
    m=l['exact_Word_metrics']['refined']
    assert max(abs(m[k]-l['exact_Word_metrics']['initial'][k]) for k in ('error_1','error_2','E_gap'))<3.e-9
    projected=R['toffoli']*R['qubits']*m['lambda_eff']
    assert isclose(l['pre_rejection_cost']['refined'],projected,rel_tol=1.e-13)
    record=dict(source_lookup_sha256=sha(a.lookup),source_rotation_sha256=sha(a.rotation),
                source_invariants_sha256=sha(a.invariants),final_archive_sha256=l['final_archive_sha256'],
                exact_resources=R,isolated_angle_checks=e['checks'],lambda_eff=m['lambda_eff'],
                E1_Ha=m['error_1'],E2_Ha=m['error_2'],raw_lambda=m['Lambda'],gap_Ha=m['E_gap'],
                pass_E1=m['error_1']<=GATE_HA,pass_E2=m['error_2']<=GATE_HA,
                pass_domain=m['gap_in_domain'] and m['Lambda']>49 and m['E_gap']>3.914898,
                pass_angle_width=R['angles_qubits']<=128,pre_rejection_cost=projected,
                conditional_speedup=BASELINE/projected,round_target=RUNG,
                round_cost_ceiling=BASELINE/RUNG,round_cost_headroom_fraction=1-projected/(BASELINE/RUNG),
                prior_official_best=BASELINE/PINNED_OFFICIAL,official_candidate_score=None,
                scope='Score is unset; these are unchanged word-kernel metrics and separate exact circuit checks, not full official acceptance.')
    a.output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in record.items() if not k.startswith('source') and k!='exact_resources'},flush=True)

if __name__=='__main__':main()
