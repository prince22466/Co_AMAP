"""Small reproducibility receipt from the two geometric ledgers and audit."""
import argparse,collections,hashlib,json
from pathlib import Path

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();p=args.run
    files=('report.json','outliers.json','references.json','audit.json')
    full,O,ref,audit=[json.loads((p/f).read_text()) for f in files]
    assert len(full['records'])==24 and len(O)==4 and audit['outlier_cover_count']==438
    rows=[{k:r[k] for k in ('width','donor','move','rotation','raw_cap','cells')} for r in full['records']]
    releases=[{k:r[k] for k in ('width','donor','move','rotation','max_cap')}|
              dict(tested=len(r['records']),hist=dict(sorted(collections.Counter(
                  rr['cap'] for rr in r['records']).items()))) for r in O]
    paths=files+(full['control']['witness']['file'],)+tuple(r['file'] for r in ref)
    SHA={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in paths}
    output=dict(sha=SHA,retained=rows,single_releases=releases,
                packed_controls=[dict(n=r['n'],side=r['side']) for r in ref+[full['control']['witness']]],
                continuous_arc_tests=audit['arcs_tested'],arc_margin=audit['arc_support_guard'],
                smallest_pair_cover_margin=min(audit['minimum_pair_cover_guard'],
                                               audit['outlier_minimum_pair_cover_guard']))
    (p/'summary.json').write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':main()
