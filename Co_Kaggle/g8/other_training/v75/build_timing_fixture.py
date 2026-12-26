"""Prepare notebook fixture for timing-only adversarial tests."""
import argparse
import hashlib
import json
from pathlib import Path
from patch_timing import patch_source
PARENT = '89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536'

def build(parent, output):
    raw=Path(parent).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PARENT:
        raise ValueError('Expected the exact cleaned V74')
    nb=json.loads(raw)
    # The server call lives in its separate untouched final cell.
    src=''.join(nb['cells'][1]['source'])
    nb['cells'][1]['source']=patch_source(src).splitlines(keepends=True)
    Path(output).write_text(json.dumps(nb))
    return Path(output)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parent');p.add_argument('output')
    a=p.parse_args();build(a.parent,a.output)
