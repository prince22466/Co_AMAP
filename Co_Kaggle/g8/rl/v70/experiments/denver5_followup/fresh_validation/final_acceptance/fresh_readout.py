"""Summarize only a complete, independently audited fresh controller repair panel."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(root):
    complete=json.loads((root/'complete.json').read_text())
    plan=json.loads((root/'queue_plan.json').read_text())
    assert complete['complete_primary_and_stress'] and complete['candidate']==plan['freeze']['v70_sha256']
    out={'scope':'Local fresh public scenario pairs/dates; building and station identities reused. No Kaggle or globally unseen-site claim.',
         'completion':complete,'immutable_freeze':plan['freeze'],'primary':{},'stress':{}}
    for phase,key in [('holdout','primary'),('stress','stress')]:
        report=root/f'{phase}-comparison.json'
        assert sha(report)==complete[f'{phase}_comparison_sha256']
        q=json.loads(report.read_text())
        assert q['complete_locked_panel'] and q['elapsed_steps_per_episode']==8640 and q['v70_sha256']==complete['candidate']
        dest=out[key];dest.update(equal_case_means=q['equal_case_means'],aggregate=q['aggregate'],case_count=len(q['cases']),actual_episode_audits=len(q['independent_trace_audits']),cases={})
        for i,scenario in enumerate(q['cases'],1):
            d=root/f'{phase}-{i}'; stock=json.loads((d/'v68/receipt.json').read_text());new=json.loads((d/'v70/receipt.json').read_text())
            other_path=d/'v67/receipt.json';other=json.loads(other_path.read_text()) if other_path.exists() else stock
            assert scenario==stock['scenario']==new['scenario']==other['scenario']
            baseline={'67':other,'68':stock}; comparisons={}
            for v,b in baseline.items():
                c=q['case_deltas'][scenario]['vs'+v]
                thermal=json.loads((d/f'terminal-vs{v}.json').read_text())
                violations={}
                for period,rooms in c['room_peak_deltas'].items():
                    bad={room:m for room,m in rooms.items() if m['delta_worst_cold_K']>0. or m['delta_worst_hot_K']>0.}
                    violations[period]=bad
                comparisons['vs'+v]={'loss_baseline':b['loss'],'score_reduction':c['relative_loss_reduction'],'component_delta':{k:c['delta_'+k] for k in ('energy','carbon','comfort','total_raw_kwh')},
                  'raw_kwh_stock':b['kwh'],'raw_kwh_candidate':new['kwh'],'changed_gateway_actions':c['actions'],'global_room_tail_delta':c['room_deltas'],'room_specific_peak_regressions':violations,
                  'service':c['service'],'terminal':thermal}
            counters=new['rejoin_counters'];assert counters is not None
            dest['cases'][scenario]={'candidate_loss':new['loss'],'date_start':new['start'],'date_end':new['end'],'native_shadow_exact':stock['shadow_67']['all_steps_exact'],
                                    'candidate_rejoin_counters':{k:v for k,v in counters.items() if k!='join_events'},'comparisons':comparisons}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(read(a.root),indent=2,sort_keys=True,allow_nan=False)+'\n')
