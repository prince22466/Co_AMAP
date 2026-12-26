"""Deterministic additive vacancy guard on exact merged V73."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PARENT='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'
PROTOCOL='075dfb23a436bd28f7efa4cf2e75c1bfbf39ef63a7796c416eeff77f33531a64'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def render(parent,mode):
    if sha(parent)!=PARENT or sha(HERE/'protocol_vacancy.json')!=PROTOCOL:
        raise ValueError('parent/protocol changed')
    if mode not in ('vacancy','physical','disabled'):raise ValueError('unknown mode')
    cal=None
    if mode=='vacancy':
        cal=json.loads((HERE/'calibration.json').read_text())
        if cal['protocol_sha256']!=PROTOCOL:raise ValueError('calibration protocol changed')
    threshold=cal['selected_threshold'] if cal else None
    enabled=mode!='disabled'
    nb=json.loads(parent.read_bytes())
    cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source'])]
    if len(cells)!=1:raise ValueError('controller cell changed')
    old=''.join(cells[0]['source'])
    src=old+'\n\n'+f'V74_VACANCY_ENABLED={enabled!r}\nV74_VACANCY_MODE={mode!r}\nV74_CORROBORATION_THRESHOLD={threshold!r}\n'+(HERE/'vacancy_overlay.py').read_text()
    compile(src,'<v74-service-gate>','exec')
    cells[0]['source']=src.splitlines(keepends=True)
    nb['cells'][0]['source']=('# V74 vacancy service-admission research candidate\n\nMode: '+mode+
      '\nNative occupancy inference remains unchanged; permission to widen comfort is screened. No claim of performance or safety qualification.\n').splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[]
    data=json.dumps(nb).encode()
    return data,dict(parent_sha256=PARENT,mode=mode,threshold=threshold,
        source_hashes={k:sha(HERE/k) for k in ('protocol_vacancy.json','vacancy_overlay.py','build_notebook.py')},
        calibration_sha256=sha(HERE/'calibration.json') if cal else None,notebook_sha256=hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True,type=Path);p.add_argument('--mode',choices=('vacancy','physical','disabled'),required=True);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    b,m=render(a.parent,a.mode);a.out.write_bytes(b);a.out.with_suffix('.build.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
