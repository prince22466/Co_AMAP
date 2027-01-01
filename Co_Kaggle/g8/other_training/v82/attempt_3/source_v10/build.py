"""Reproduce the exact V81-based attempt_3 experiment notebook."""
from pathlib import Path
import json,base64,lzma,hashlib,sys
from patch import patch
p=Path(__file__).resolve().parent
repo=p.parent/'repo'
if len(sys.argv)>3:repo=Path(sys.argv[3]).resolve()
source=repo/'Co_Kaggle/g8/other_training/v81/causal_service/compact_submission/controller.py'
nb_path=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb'
raw=nb_path.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='73869d11e0f1a60a673fa84204b0daa5470b3456f1f5b7b984aa314ada4ef1f4'
nb=json.loads(raw);src=source.read_text();boot=''.join(nb['cells'][1]['source']);orig=src.encode()
assert hashlib.sha256(orig).hexdigest() in boot
mode=sys.argv[1];new=patch(src,(p/'physics.py').read_text(),(p/'addon.py').read_text(),mode).encode()
compile(new,'v82_controller','exec')
e=base64.b85encode(lzma.compress(new,preset=9)).decode('ascii')
blob='(\n'+''.join('    '+repr(e[i:i+500])+'\n' for i in range(0,len(e),500))+')\n'
start=boot.index('_v81_source = (\n');end=boot.index('_v81_source = _v81_compact_lzma.decompress',start)
boot=boot[:start]+'_v81_source = '+blob+boot[end:]
boot=boot.replace(hashlib.sha256(orig).hexdigest(),hashlib.sha256(new).hexdigest())
compile(boot,'v82_loader','exec')
nb['cells'][0]['source'][0]='# Version 82: attempt_3 adaptive thermal identification\n';nb['cells'][1]['source']=boot.splitlines(keepends=True)
out=Path(sys.argv[2]) if len(sys.argv)>2 else p/f'V82_A3_{mode.replace("+","_")}.ipynb'
out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(mode,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
