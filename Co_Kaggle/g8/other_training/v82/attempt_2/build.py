"""Reproduce the exact V82 attempt_2 opening and closing LP notebooks from merged V81.

Run from repository root: python Co_Kaggle/g8/other_training/v82/attempt_2/build.py late /tmp/V82_A2_late.ipynb
The input is the immutable compact V81 notebook and reviewed source, not a simulator archive.
"""
import json,base64,lzma,hashlib,sys
from pathlib import Path
p=Path(__file__).resolve().parent
variants={'close': ('attempt2_v1.py', 'patch_v1', 'b946fb42a835cdbeb6fb9c3b6ac580de8b324837193292bc2f46450397e3f6fd'), 'close_adaptive': ('attempt2_v2.py', 'patch_v2', 'a48f373701ddbb0522577463cf58151440c0e8f46be8fa02f56adc3d75afc67b'), 'close_direct': ('attempt2_v2_pre_forecast.py', 'patch_v2', 'b72a51d37fd0d709eb41ac73c136e13112e84af6fb2f4cd59685ccbde106d276'), 'combined': ('attempt2_v1.py', 'patch_v1', 'f59032733e2f30961daa3924656acceff919def06d2d932b340eeb363594db05'), 'history_late': ('attempt2_v3.py', 'patch_v3', 'd97cef59ae7ba427a96657b6e853e807fc0ccb7e71d58b11c5ce12cff549119e'), 'history_risk': ('attempt2_v3.py', 'patch_v3', '2e92d3c4bb423eb9af9577fad1f32a37cafd25b7134a23cbd13efadf9c1155b5'), 'late': ('attempt2_v1.py', 'patch_v1', '2316d1ae589452fbc685f7cb09075f3fcec557faaaad5e28c66e86c90a80acee'), 'late_known': ('attempt2_v2_pre_forecast.py', 'patch_v2', 'a1c6871a46da5dbf13da18a86b719034b239a9d9074396520a31ca0fe295e069'), 'late_known_risk': ('attempt2_v3.py', 'patch_v3', 'ec1eb4ce45c48321ebdfccd17dc24eb58e74bd558f30ec4fb47b3a7cdfc52b4b'), 'risk': ('attempt2_v1.py', 'patch_v1', '21e0250ea60d72f8d7442e531191651268dabf9f9254e1aa0c992ff77db14337'), 'risk_balanced': ('attempt2_v2_pre_forecast.py', 'patch_v2', 'd40584f575ba033df780a090a23550c4d383d1c9a7098fcb8785a746f5d28cd5'), 'close_guard': ('attempt2_v4.py', 'patch_v4', '850caaca715593775d2a282f9c75f612aecdb16a868d27c393c30ab31875655f'), 'close_guard_wide': ('attempt2_v5.py', 'patch_v5', '0a44709909d5be0022880d8afe2937c3979221c47255e84bde4a304537782137'), 'close_guard_direct': ('attempt2_v5.py', 'patch_v5', 'c1ad2618babdfae715bb74a48cef2f53aad5fa6532f2ae385b368734d2e24659'), 'close_guard_norisk': ('attempt2_v5.py', 'patch_v5', 'ea8dcb10673f98cfbb5f9bd482eb83442c74dcdf5ed8c17e662dffc2c8de30a0'), 'close_guard_cap': ('attempt2_v5.py', 'patch_v5', 'b5052c8dd4e9994a2724096cd3b362a86621d763e55b7ca50c7d562c83bca787')}
kind=sys.argv[1];out=Path(sys.argv[2])
source,patch_module,digest=variants[kind]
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
import importlib,sys
sys.path.insert(0,str(p/'source'))
patch=importlib.import_module(patch_module).patch
new=patch(src,(p/'source'/source).read_text(),kind).encode()
compile(new,'v82_controller','exec')
e=base64.b85encode(lzma.compress(new,preset=9)).decode('ascii')
blob='(\n'+''.join('    '+repr(e[i:i+500])+'\n' for i in range(0,len(e),500))+')\n'
start=boot.index('_v81_source = (\n');end=boot.index('_v81_source = _v81_compact_lzma.decompress',start)
boot=boot[:start]+'_v81_source = '+blob+boot[end:]
boot=boot.replace(hashlib.sha256(orig).hexdigest(),hashlib.sha256(new).hexdigest())
compile(boot,'v82_loader','exec')
nb['cells'][0]['source'][0]='# Version 82: attempt_2 opening and closing LP\n'
nb['cells'][1]['source']=boot.splitlines(keepends=True)
b=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode()
assert len(b)<1_000_000 and hashlib.sha256(b).hexdigest()==digest,(kind,len(b),hashlib.sha256(b).hexdigest())
out.write_bytes(b);print(kind,len(b),digest)
