"""Append one research overlay to the exact V74 joint-R3 notebook from PR #310.
Usage: python portable_build.py path/to/joint.ipynb room-policy.py candidate.ipynb
This does not merge or submit a candidate."""
from pathlib import Path
import argparse,hashlib,json
def sha(data):return hashlib.sha256(data).hexdigest()
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('overlay',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 raw=a.parent.read_bytes()
 if sha(raw)!='9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee':raise SystemExit('Wrong parent; require exact pinned joint R3')
 d=json.loads(raw)
 code=''.join(d['cells'][1]['source'])+'\n\n'+a.overlay.read_text()
 compile(code,'candidate','exec')
 d['cells'][1]['source']=code.splitlines(keepends=True)
 output=(json.dumps(d,ensure_ascii=False)+'\n').encode()
 a.output.write_bytes(output);print(sha(output))
