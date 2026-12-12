"""Apply the held historical width gate only after saving selected geometry."""
from argparse import ArgumentParser
from decimal import Decimal
import json,math
from pathlib import Path
from autoresearch.common.geometry import grid_side
from autoresearch.common.score_official import load_sides,file_hash
from autoresearch.temp8.dotty_1.n318_campaign.projection import SIDES

def get(p):return json.loads(p.read_text())
def worst(m):return max(Decimal(x['side'])for x in m['verdict'].values())
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("sides",type=Path);z=a.parse_args()
    D=z.archive
    assert file_hash(z.sides)==SIDES
    base=load_sides(z.sides)
    H=get(D/'history/receipt.json');ha=get(D/'history/four_route_audit.json')['csv']
    bb=H['best']['csv'];base_f=H['matched_no_build']['exact_witness']['csv']
    w=worst(ha[bb]);b=worst(ha[base_f])
    assert b==Decimal('31.62000306')
    known=Decimal('31.56000306')
    gate=Decimal('31.56600306')
    collar=get(D/'collar/receipt.json');cp=get(D/'collar/four_route_audit.json')['csv']
    d=[]
    for f,m in sorted(cp.items()):
        n=m['n'];v=worst(m);ref=Decimal(base[n]) if base[n] else Decimal(grid_side(n))
        d.append(dict(n=n,file=f,four_route_side=str(v),true_S13_ref_side=str(ref),is_current_grid_fallback=base[n] is None,
              true_S13_delta_v20_points=float((ref-v)/Decimal(n).sqrt()),strict_real_S13_gain=v<ref))
    A=dict(history=dict(selected_root=H['selected_root'],ranked_roots=len(ha),strict_gate=str(gate),target_sealed_known_side=str(known),
       untreated_start=str(b),best_built=str(w),recovery_fraction=str((b-w)/(b-known)),
       historical_width_gate_pass=w<=gate,only_historical=True),
       collar=dict(exact_witness_count=len(cp),passed_true_plus2=sum(t['passes_true_plus2_gate']for t in collar['cases']),
           strict_S13_score_gains=sum(x['strict_real_S13_gain']for x in d),witnesses=d))
    (D/'outcome.json').write_text(json.dumps(A,indent=2)+'\n')
    print(A['history'], A['collar']['strict_S13_score_gains'])
if __name__=='__main__':main()
