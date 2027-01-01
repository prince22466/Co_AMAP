"""Reproduce the exact V82 attempt_1 tested notebooks from merged V81.

Run from repository root: python Co_Kaggle/g8/other_training/v82/attempt_1/build.py joint /tmp/V82_joint_v2.ipynb
The input is the immutable compact V81 notebook and reviewed source, not a simulator archive.
"""
import json,base64,lzma,hashlib,sys
from pathlib import Path
p=Path(__file__).resolve().parent
variants={
 'joint':('coordination_v2.py','joint','d0cda8f5c7cad9ee0026f88f3e02eb22aeb364c18b6f15393f26b528af8b450b'),
 'coast':('coordination_v2.py','coast','fc96bd711c1793391107fd190c8c4563cd81daedf766d220801dee3c9e036bcc'),
 'continuous':('coordination_v2.py','continuous','02794e3e181c224d932bdec2fe10aaeb305081d29cfb563026b7ee74e9410609'),
 'pulse':('coordination_v3.py','pulse','195de4e610bb728dd36a1bcfef4f411e48b6e51474fc11bec4f313ab52495087'),
 'pulse_relaxed':('coordination_v4.py','pulse_relaxed','b95962ce0b8fdc0d4e343c031f1056a0b03bd3386509505a4c094762ac8db746'),
 'cycle_lp':('coordination_v5.py','cycle_lp','7f4915204b45297c5b71755d28e95baed5786cc47fdb942dfd22e4a7dacae525'),
 'pulse_probe':('coordination_probe.py','pulse_relaxed','b9a8a55c84600c9015c7b7f745537ecac3be16188b7945db70d54b53b39b2f33'),
 'direct_off_probe':('coordination_direct_off_probe.py','direct_off_probe','b161009d07360bb5e58e36401b6ad2ba467cd9d0c040805d5772eae5f861fe9a'),
 'direct_off_wide_probe':('coordination_direct_off_wide_probe.py','direct_off_probe','6c5bb049e448153fbe38a364573d5c2c95772e0432642ed8e6d8f7e544bd4ebc'),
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
