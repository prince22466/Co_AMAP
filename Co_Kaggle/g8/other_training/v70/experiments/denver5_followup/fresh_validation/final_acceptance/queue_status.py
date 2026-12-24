"""Fresh queue heartbeat; does not emit any interim numerical score."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    plan=json.loads((a.root/'queue_plan.json').read_text()); now=datetime.now(timezone.utc)
    cells={}
    for phase,i,c in plan['fixed_cells']:
        d=a.root/f'{phase}-{i}';arms={}
        for ver in (68,67,70):
            q=d/f'v{ver}';pr=q/'progress.json';rp=q/'receipt.json'
            if not q.exists():arms[str(ver)]={'state':'not started' if ver!=67 else 'separate if native shadow differs'};continue
            if not pr.exists():arms[str(ver)]={'state':'loading'};continue
            r=json.loads(pr.read_text())
            arms[str(ver)]={'steps':r['completed_steps'],'elapsed_s':r['seconds'],'heartbeat_age_s':round(now.timestamp()-pr.stat().st_mtime),'state':'complete' if rp.exists() and (q/'terminal.json').exists() else 'running'}
            if ver==68 and rp.exists():arms[str(ver)]['v67_shadow_exact']=json.loads(rp.read_text())['shadow_67']['all_steps_exact']
        cells[c]={'phase':phase,'arms':arms,'paired_complete':all((d/f'terminal-vs{v}.json').is_file() for v in (67,68)),'infrastructure_error':(d/'infrastructure_error.json').exists()}
    print(json.dumps({'at_utc':now.isoformat(),'candidate':plan['freeze']['v70_sha256'],'cells':cells,'complete':(a.root/'complete.json').exists()},indent=2))
if __name__=='__main__':main()
