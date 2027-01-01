"""Reproduce an attempt_3 notebook from the frozen V81 repo checkout."""
from pathlib import Path
import json,sys,subprocess,hashlib
p=Path(__file__).resolve().parent
m=json.loads((p/'build_manifest.json').read_text());name=sys.argv[1];r=m[name]
out=Path(sys.argv[2]).resolve();repo=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else Path.cwd().resolve()
subprocess.run([sys.executable,str(p/r['source']/'build.py'),r['mode'],str(out),str(repo)],check=True)
assert hashlib.sha256(out.read_bytes()).hexdigest()==r['sha256']
print('verified exact research notebook',name,out.stat().st_size)
