"""Reproduce the historical G9 score attribution from scalar artifacts only."""
from argparse import ArgumentParser
import csv,hashlib,json,math
from decimal import Decimal,localcontext
from pathlib import Path

def pts(n,p,q):
    with localcontext()as z:
        z.prec=50
        return float((Decimal(str(p))-Decimal(str(q)))/Decimal(n).sqrt())

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("artifacts",type=Path);z=a.parse_args();D=z.artifacts
    M=json.loads((D/'manifest.json').read_text());A=json.loads((D/'ancestry.json').read_text())
    with (D/'baseline_sides.csv').open()as f:R={int(p['n']):p for p in csv.DictReader(f)}
    assert sorted(R)==list(range(1,1001))
    def width(n,v):return R[n][f's{v}']or R[n]['fallback']
    def geom(old,new):
        x=[(pts(n,width(n,old),width(n,new)),n)for n in R]
        winners=sorted((r,n)for r,n in x if r>0.)[::-1]
        big=[(p,n)for p,n in winners if p>1e-6]
        return dict(score_saving=math.fsum(t[0]for t in x),positive_cases=len(winners),over_one_micro_point=len(big),
            over_one_micro_point_savings=math.fsum(q for q,_ in big),only_reference_grid_to_full_owned=[n for n in R if not R[n][f's{old}'] and R[n][f's{new}']],
            top=[dict(n=n,start=width(n,old),end=width(n,new),gain=p)for p,n in winners[:15]])
    r3_4=geom(3,4);r5_6=geom(5,6);r6_7=geom(6,7)
    sums={}
    for x in A['target_checks']:
        if not x['frame_verified_geometrically']:continue
        n=x['descendant'];root=x['donor'];g=pts(n,width(n,3),width(n,4));assert g>0.
        sums.setdefault(root,[]).append(dict(n=n,score_gain=g,rings=x['rings']))
    flat=[q for u in sums.values()for q in u]
    assert len({q['n']for q in flat})==len(flat)
    dedup=dict(root_count=len(sums),verified_child_count=len(flat),verified_children_gains=math.fsum(q['score_gain']for q in flat),
        fraction_actual_s3_to_s4_score_gain=math.fsum(q['score_gain']for q in flat)/r3_4['score_saving'],
        root_breakdown=[dict(root=k,n_children=len(sums[k]),gain=math.fsum(v['score_gain']for v in sums[k]),children=sums[k])for k in
            sorted(sums,key=lambda i:-math.fsum(x['score_gain']for x in sums[i]))])
    T={}
    for n,v in M['s11_widths'].items():T[n]=dict(**v,gain=pts(int(n),v['s9'],v['s11']))
    V={}
    for n,v in M['s12_changes'].items():
        V[n]=dict(start=v['previous'],end=v['checks']['decimal']['side'],gain=pts(int(n),v['previous'],v['checks']['decimal']['side']))
    R0=[
        dict(step='S6→S7',evidence='historical geometry-only replays, matches Kaggle displayed scores; S7 provenance unlinked',gain=r6_7['score_saving']),
        dict(step='S7→S8',evidence='verified v20 final S8 vs geometric S7 anchor, mixed import dominated',gain=22.078727705344-M['s8_verified']),
        dict(step='S8→S9',evidence='v20, Boxed In imported n864', gain=M['s8_verified']-M['s9_verified'], per_n={864:pts(864,*M['exact_s8_s9_n864'])}),
        dict(step='S9→S10',evidence='reported score drop due parser regression, hold out of geometry delta sum',grid_damage=M['s10']['roundtrip_grid_replay']-M['s9_verified']),
        dict(step='S9→S11',evidence='v20, two external weld/Hopper layouts, shared n261 lineage; local n491 epsilon polish only',gain=M['s9_verified']-M['s11_verified'],per_n=T),
        dict(step='S11→S12',evidence='v20, archive imports n962 and rounding-scale n332',gain=M['s11_verified']-M['s12_verified'],per_n=V),
        dict(step='S12→S13 archive',evidence='v20, 44 Hopper archive substitutions, not independent construction events',
            gain=M['s13_import_arm']['gain'],top=sorted(M['s13_import_arm']['per_destination'],key=lambda x:-x['score_gain'])[:8]),
        dict(step='S13 archive→S13 final',evidence='v20, local center contraction + fixed bearing LP for 3 groups; not a new layout family',
            gain=M['s13_import_arm']['score']-M['s13_final'],unique_counts=M['s13_local_3'])]
    out=dict(evidence='Forensics only; no new fitter, target, offer or uploading.',
             comparison=r6_7,s5_s6_context=r5_6,s3_s4=r3_4,owned_s3_s4_ancestor_collapse=dedup,
             historical_steps=R0,s6_to_s13_score_saving=math.fsum(x['gain']for x in R0 if 'gain'in x),
             s6_s7_fraction_of_measured_total=r6_7['score_saving']/math.fsum(x['gain']for x in R0 if 'gain'in x))
    (D/'forensic.json').write_text(json.dumps(out,indent=2)+'\n')
    print(dedup['verified_children_gains'],dedup['fraction_actual_s3_to_s4_score_gain'])
    print([(a['step'],a.get('gain'),a.get('grid_damage'))for a in R0])
if __name__=='__main__':main()
