"""Conservative chord-budget screen of frozen S13 bearings, not poses."""
from argparse import ArgumentParser
import json,math
from pathlib import Path
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import file_hash
from .projection import PIN
from ..ultra_transfer.line_budget import fold

def credit(angle,h):
    t=fold(angle)
    c=math.cos(t);s=math.sin(t)
    # Favor the candidate: never penalize a bearing and reserve a numeric
    # allowance per tile. The axis neighborhood receives trivial credit.
    # Since h<1, both terms in the chord lower bound are >=1 here.
    if s<1e-10:
        return 2e-8
    return max(0.,1.-min(1./c,(c+s-h)/(s*c)))+2e-8

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);z=a.parse_args()
    assert file_hash(z.baseline)==PIN
    n=318;L=17.9844;k=int(L);h=L/(k+1)
    needed=n-k*L
    max_per=1-(math.sqrt(2)-h)/.5+2e-8
    rows=[]
    for m,p in groups(z.baseline):
        if not 300<=m<=308:continue
        donated=math.fsum(credit(float(t),h) for x,y,t in p)
        upright=donated+(n-m)*credit(0.,h)
        optimistic=donated+(n-m)*max_per
        rows.append(dict(owned_n=m,new_tiles=n-m,donated_credit_upper=donated,
                         all_upright_entrants_margin=upright-needed,
                         best_entrant_bearings_margin=optimistic-needed,
                         minimum_best_credit_newcomers=max(0,math.ceil((needed-upright)/max_per-1e-8))))
    print(json.dumps(dict(scope="Necessary angle-only line-capacity bound. Independent phase per tile, all center locations allowed; not a packing result.",
                          baseline_sha256=PIN,target_count=n,target_width=L,needed=needed,
                          per_tile_credit_upper=max_per,donors=rows),indent=2))
if __name__=='__main__':main()
