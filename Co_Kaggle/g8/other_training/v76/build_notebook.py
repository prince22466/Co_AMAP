"""Reproducibly build V76 from the exact published V75 notebook."""
import argparse,hashlib,json
from pathlib import Path

from patch_snapshot import patch_source

PARENT_SHA = 'e30dc71595dc5bde54393805da4ecba9bed0ff68d9117ac6be37706a25f7416b'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def render(parent: Path, disabled=False):
    data=parent.read_bytes()
    if sha(data)!=PARENT_SHA:
        raise ValueError('Expected the exact published V75 artifact')
    n=json.loads(data)
    cells=[c for c in n['cells'] if c['cell_type']=='code'
           and 'V75_REVIEW_FIXES_ENABLED = True' in ''.join(c['source'])]
    if len(cells)!=1:
        raise ValueError('Unexpected V75 controller cell')
    cell=cells[0]
    src=patch_source(''.join(cell['source']))
    if disabled:
        src=src.replace('V76_SNAPSHOT_GUARD_ENABLED = True','V76_SNAPSHOT_GUARD_ENABLED = False',1)
    compile(src,'<V76 standalone controller>','exec')
    cell['source']=src.splitlines(keepends=True)
    n['cells'][0]['source']=[
        '# Version 76 · Tank snapshot allocation safeguard\n',
        'Built on exact Version 75; all healthy-path policy behavior and weights retained.\n',
        'See `other_training/v76/README.md` for the targeted fix and verification.\n']
    return json.dumps(n,ensure_ascii=True,separators=(',',':')).encode('utf-8')+b'\n'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--disabled',action='store_true')
    a=p.parse_args()
    if a.out.resolve()==a.parent.resolve() or a.out.exists():
        raise ValueError('Refuse to overwrite parent or existing output')
    data=render(a.parent,a.disabled)
    a.out.write_bytes(data)
    receipt={'parent_sha256':PARENT_SHA,'notebook_sha256':sha(data),'notebook_bytes':len(data),
             'snapshot_guard_enabled':not a.disabled,
             'source_sha256':{p.name:sha(p.read_bytes()) for p in (Path(__file__),Path(__file__).with_name('patch_snapshot.py'))}}
    a.out.with_suffix('.build.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,sort_keys=True))

if __name__=='__main__':
    main()
