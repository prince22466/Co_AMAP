"""Rebuild V80 from the exact published V78 notebook."""
import argparse,hashlib,json
from pathlib import Path
from passive.patch_passive import patch_source as passive_patch
from equivalent.patch_equiv import patch_source as equivalent_patch

BASE_SHA256='f3dcc04e055b4e9ba49e3c33bddb82f20c9c8d0cfa6cf4acd6643c5a349f79cd'

def build(base,output):
    raw=Path(base).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BASE_SHA256:
        raise ValueError('Wrong V78 base notebook')
    nb=json.loads(raw)
    cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
    assert len(cells)==1
    old=''.join(cells[0]['source'])
    src=passive_patch(equivalent_patch(old))
    compile(src,'V80 controller','exec')
    cells[0]['source']=src.splitlines(keepends=True)
    cells[0]['outputs']=[]
    cells[0]['execution_count']=None
    nb['cells'][0]['source']=[
        '# Version 80: passive-first and equivalent-service candidate research\n',
        'Built on exact V78. Candidate generation is expanded without changing the existing score.\n',
        'New features are experimental; see the V80 research README and validation record.\n',
    ]
    Path(output).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    return hashlib.sha256(Path(output).read_bytes()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    print(build(a.base,a.output))
