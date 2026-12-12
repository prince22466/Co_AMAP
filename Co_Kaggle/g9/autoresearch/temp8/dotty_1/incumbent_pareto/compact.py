"""Write a compact review receipt from the reproducible full receipts."""
from argparse import ArgumentParser
import json
from pathlib import Path

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("run",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    load=lambda f:json.loads((z.run/f'{f}.json').read_text())
    r=load('ranking');d={i['n']:i for i in r['rankings_and_ceiling']};a=load('donor_only');g=load('geometry')
    v={'spec':r['spec'],'eligible':r['eligible'],'pareto':r['ranking'],
       'selected':101,'shortlisted':{k:d[k] for k in [52,101,122,145,273,291]}}
    v['donor_only']={k:x for k,x in a.items()if k in ('delta','seed_goal','all_donor_only','minimax_safe','best_nonempty_declared')}
    v['source_geometry']={n:{k:v for k,v in x.items()if k not in ('routes','exact_support_bbox')}for n,x in g['source_geometry'].items()}
    v['recovery']=g['future_gate'].copy()
    v['recovery']['drops']=[{k:v for k,v in e.items()if k!='control_routes'}for e in v['recovery']['drops']]
    z.out.write_text(json.dumps(v,indent=2)+'\n')
if __name__=='__main__':main()
