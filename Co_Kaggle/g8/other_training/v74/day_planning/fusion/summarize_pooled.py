"""One exact pooled fusion notebook: aggregate comparisons of nine known FIT cases."""
import argparse,json
from pathlib import Path
import numpy as np
from compare import pair,TERMS
from summarize_fusion import opening_metrics
import v73_metrics as M
CASES=tuple('tr-count%02d'%j for j in range(1,10))
PRIMARY=('tr-count01','tr-count04','tr-count05','tr-count07')
def summarize(rows):
 a={k:float(np.mean([r['baseline'][k] for r in rows])) for k in TERMS};b={k:float(np.mean([r['candidate'][k] for r in rows])) for k in TERMS}
 return dict(n=len(rows),baseline=a,candidate=b,relative_pct={k:100*(b[k]/a[k]-1) for k in TERMS},lower_loss_cases=sum(r['candidate']['loss']<r['baseline']['loss'] for r in rows),changed_actions=sum(r['changed'] for r in rows),qualified_cases=sum(r['passes_joint'] for r in rows),strict_tail_failures=sum(r['tail_failures'] for r in rows),new_gt2=sum(r['material_tails']['absolute']['new_crossing_gt_2_K'] for r in rows),new_gt5=sum(r['material_tails']['absolute']['new_crossing_gt_5_K'] for r in rows),max_pair_increase_K=max(r['material_tails']['absolute']['maximum_increase_K'] for r in rows),opening_person_degree_minutes={str(n):dict(native=sum(r['opening'][str(n)]['native_person_degree_minutes'] for r in rows),candidate=sum(r['opening'][str(n)]['candidate_person_degree_minutes'] for r in rows)) for n in (15,60)})
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',required=True,type=Path);p.add_argument('--primary',required=True,type=Path);p.add_argument('--remaining',required=True,type=Path);p.add_argument('--v73',required=True,type=Path);p.add_argument('--interval',required=True,type=Path);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 out={}
 for name in ('joint_r3','v73','crossfit_interval'):
    rows=[]
    for c in CASES:
        b=(a.primary if c in PRIMARY else a.remaining)/f'{c}.json' if name=='joint_r3' else a.v73/f'result-{c}-v73.json' if name=='v73' else a.interval/f'{c}.json'
        d=a.candidate/f'{c}.json';r=pair(b,d);assert r['candidate_sha256']=='57a6995178809bb1d23f026affe0fd085c44c878d02981ae35ae5fac6f7e6934'
        r['opening']=opening_metrics(b,d,a.index,c)
        z=M.read(d);r['diagnostics']={k:v for k,v in z['planner_diagnostics'].items() if k.startswith(('day_first','rx_'))}
        rows.append(r)
    out[name]=dict(all=summarize(rows),primary=summarize([r for r in rows if r['case'] in PRIMARY]),generated=summarize([r for r in rows if int(r['case'][-2:])%3!=0]),stock=summarize([r for r in rows if int(r['case'][-2:])%3==0]),pairs=rows)
 result=dict(scope="ONE pooled model + V72 room CDF/ETA notebook; nine known FIT plus calibration-role cases, no independent or hosted score",protocol_sha256=M.sha(Path(__file__).with_name('pooled_deadline_protocol.json')),comparisons=out);M.write(a.out,result);print(json.dumps({arm:{k:v for k,v in r.items() if k!='pairs'} for arm,r in out.items()},indent=2))
if __name__=='__main__':main()
