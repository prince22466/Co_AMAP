"""Report heartbeat, step counts and receipt presence only; hide interim numerical results."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('queue',type=Path); a=parser.parse_args()
    plan=json.loads((a.queue/'queue_plan.json').read_text()); now=datetime.now(timezone.utc)
    cells={}
    for i,c in enumerate(plan['cases_in_fixed_order'],1):
        f=a.queue/f'case{i}'; arms={}
        for ver in (68,67,70):
            d=f/f'v{ver}'
            if not d.exists():
                arms[str(ver)]={'state':'not started' if ver!=67 else 'separate run only if shadow diverges'}; continue
            p=d/'progress.json'
            if not p.exists():
                arms[str(ver)]={'state':'loading'}; continue
            j=json.loads(p.read_text()); n=j['completed_steps']
            arms[str(ver)]={'state':'complete' if (d/'receipt.json').exists() and (d/'terminal.json').exists() else 'running','completed_steps':n,
                            'heartbeat_age_s':round(now.timestamp()-p.stat().st_mtime),'elapsed_s':j['seconds']}
        cells[c]={'arms':arms,'paired_audits_done':(f/'terminal-vs68.json').exists() and (f/'terminal-vs67.json').exists(),
                  'infrastructure_error':(f/'infrastructure_error.json').exists()}
    print(json.dumps({'as_of_utc':now.isoformat(),'candidate':plan['frozen']['v70_sha256'],'panel':plan['frozen']['panel_sha256'],
                      'cells':cells,'complete':(a.queue/'complete.json').exists()},indent=2))


if __name__=='__main__':main()
