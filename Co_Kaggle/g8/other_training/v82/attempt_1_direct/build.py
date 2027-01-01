"""Reproduce the exact V82 attempt_1 direct-action notebooks from merged V81.

Run from repository root: python Co_Kaggle/g8/other_training/v82/attempt_1_direct/build.py joint /tmp/V82_joint_v2.ipynb
The input is the immutable compact V81 notebook and reviewed source, not a simulator archive.
"""
import json,base64,lzma,hashlib,sys
from pathlib import Path
p=Path(__file__).resolve().parent
variants={
 'joint':('coordination.py','joint','6baaa28000d938cef887c02bdd3395da4dcd345ddeaf57244ef573c5341895b6'),
 'pulse_relaxed':('coordination.py','pulse_relaxed','a21afc9a1a445bc49e485a2c0d951f975df5cdfe34daa9d6bb43ba6c3340ac50'),
 'cycle_lp':('coordination.py','cycle_lp','17f712812743a6e6f758038162a24bcb8da293a91d6ab1ea4d385c9e84d03b6c'),
 'duty':('coordination.py','duty','94b81e2afe83abea6242844bdd41c2e1d06b0f54e0b7e1b3dce6c28b91ac820d'),
 'broad_continuous':('coordination_broad.py','broad_continuous','df1511fe4686bb3d72a3fb731aff6fab46111ba4625cbf4e1ab3e33e06153ef2'),
 'joint_dry':('coordination_dry.py','joint','0851790a308f96abf9513f82696b864ac748de54ef3a357b204174ce38c87fc5'),
 'broad_continuous_dry':('coordination_dry.py','broad_continuous','00bf79657a64a2b5ce3928999db9828be772764a1098024fe9024e178fcdf5c3'),
 'pulse_plant':('coordination_pulse_plant.py','pulse_relaxed','2e5c63b2ccfa4756a58aba8c694ed3e66ec4c0fad944b2218f44ddcf817da0ab'),
}
kind=sys.argv[1];out=Path(sys.argv[2])
source,mode,digest=variants[kind]
root=Path.cwd()
if len(sys.argv)>3:
    v81=Path(sys.argv[3])
    src_path=v81/'controller.py';nb_path=v81/'submission-nb - Version 81.ipynb'
else:
    src_path=root/'Co_Kaggle/g8/other_training/v81/causal_service/compact_submission/controller.py'
    nb_path=root/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb'
raw=nb_path.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='73869d11e0f1a60a673fa84204b0daa5470b3456f1f5b7b984aa314ada4ef1f4'
nb=json.loads(raw);src=src_path.read_text();boot=''.join(nb['cells'][1]['source']);orig=src.encode()
assert hashlib.sha256(orig).hexdigest() in boot
addon=(p/'source'/source).read_text().replace('V82_A1_MODE = "joint"',f'V82_A1_MODE = {mode!r}',1)
new=(src+'\n'+addon+'\n').encode()
compile(new,'v82_controller','exec')
e=base64.b85encode(lzma.compress(new,preset=9)).decode('ascii')
blob='(\n'+''.join('    '+repr(e[i:i+500])+'\n' for i in range(0,len(e),500))+')\n'
start=boot.index('_v81_source = (\n');end=boot.index('_v81_source = _v81_compact_lzma.decompress',start)
boot=boot[:start]+'_v81_source = '+blob+boot[end:]
boot=boot.replace(hashlib.sha256(orig).hexdigest(),hashlib.sha256(new).hexdigest())
compile(boot,'v82_loader','exec')
nb['cells'][0]['source'][0]='# Version 82: attempt_1 coordinated AHU service\n'
nb['cells'][1]['source']=boot.splitlines(keepends=True)
b=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode()
assert len(b)<1_000_000 and hashlib.sha256(b).hexdigest()==digest,(kind,len(b),hashlib.sha256(b).hexdigest())
out.write_bytes(b);print(kind,len(b),digest)
