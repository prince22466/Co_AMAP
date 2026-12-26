"""Combine frozen marginal-service and physical vacancy overlay; independent FIT diagnostic."""
import argparse,hashlib,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--service',type=Path,required=True);p.add_argument('--service-sha',required=True);p.add_argument('--vacancy-overlay',type=Path,required=True);p.add_argument('--vacancy-sha',required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert sha(args.service)==args.service_sha and sha(args.vacancy_overlay)==args.vacancy_sha
    nb=json.loads(args.service.read_text()); cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source'])]
    assert len(cells)==1
    old=''.join(cells[0]['source'])
    assert 'V74_SERVICE_ENABLED = True' in old and 'V74_VACANCY_ENABLED' not in old
    source=old+'\n\nV74_VACANCY_ENABLED=True\nV74_VACANCY_MODE="physical"\nV74_CORROBORATION_THRESHOLD=None\n'+args.vacancy_overlay.read_text()
    compile(source,'<v74-joint>','exec');cells[0]['source']=source.splitlines(keepends=True)
    nb['cells'][0]['source']=['# V74 joint development experiment\n','Physical vacancy guard plus marginal service selection. Not performance-qualified.\n']
    args.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
    args.out.with_suffix('.build.json').write_text(json.dumps(dict(parent_service_sha256=args.service_sha,overlay_sha256=args.vacancy_sha,notebook_sha256=sha(args.out)),indent=2)+'\n')
if __name__=='__main__':main()
