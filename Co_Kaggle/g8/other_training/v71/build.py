"""Rebuild standalone V71 from the exact V68 notebook on current main."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASELINE_SHA256='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
TITLE=('# Version 71 · Review patch candidate: bounded standby storage with validated slew evidence\n\n'
       'Independent V68-based repair of V70 standby retention and late active gaps. '
       'Uses physically bounded small retained-heat surplus and a native-target nonexpansive rejoin and precommit same-interval coil transaction. '
       'Separate unpromoted review-only patch of published e119; no performance evaluation or change to V72/V73 dependencies.\n')


def render(source, overlay):
    if hashlib.sha256(source).hexdigest()!=BASELINE_SHA256:
        raise ValueError('V68 does not match the reviewed main-branch baseline')
    if not overlay.strip():raise ValueError('Missing safety implementation')
    doc=json.loads(source)
    matches=[c for c in doc['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
    if len(matches)!=1:raise ValueError('Unexpected controller cell')
    controller=matches[0]
    content=''.join(controller['source'])+'\n\n'+overlay
    compile(content,'V71:controller','exec')
    controller['source']=content.splitlines(keepends=True)
    doc['cells'][0]['source']=TITLE.splitlines(keepends=True)
    for c in doc['cells']:
        if c['cell_type']=='code':
            c['outputs']=[];c['execution_count']=None
    return (json.dumps(doc,ensure_ascii=False,indent=1)+'\n').encode()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    base=a.repo/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
    if a.out.resolve()==base.resolve():raise ValueError('Refuse to overwrite V68')
    data=render(base.read_bytes(),(HERE/'storage_optimizer.py').read_text())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('xb') as f:f.write(data)
    print(hashlib.sha256(data).hexdigest())

if __name__=='__main__':main()
