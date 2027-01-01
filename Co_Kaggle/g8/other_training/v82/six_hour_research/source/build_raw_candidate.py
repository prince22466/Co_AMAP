"""Lossless stand-alone packaging of the tested raw-heat-only arm.
Replace unused original heat trees, not add all A3 research assets.
Retain the exact A3 runtime source, public-only feature contract and mode.
"""
import argparse,ast,base64,hashlib,json,lzma,re,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--tuning',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
R=Path(__file__).parent.resolve();sys.path.insert(0,str(R.parent/'repo/Co_Kaggle/g8/other_training/v81/causal_service/compact_submission'))
from compact_models import pack,unpack
def sha(x):return hashlib.sha256(x).hexdigest()
nb=json.loads(a.base.read_bytes());boot=''.join(nb['cells'][1]['source'])
v={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(boot).body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ('_v81_packed','_v81_spec','_v81_source') and isinstance(x.value,(ast.Constant,ast.List))}
oldraw=lzma.decompress(base64.b85decode(v['_v81_packed']));f=unpack(oldraw,v['_v81_spec']);m=json.loads(f['metadata'].tobytes())
src=lzma.decompress(base64.b85decode(v['_v81_source'])).decode();assert "A3_MODE = 'raw_heat'" in src
with np.load(a.model,allow_pickle=False) as z:
 md=json.loads(z['metadata'].tobytes())
 for dest in ('heat_clf','heat_reg'):
  srcname='raw_'+dest;assert md[srcname]==m[dest]
  for k in ('offset','feature','threshold','left','right','leaf','missing','value','baseline'):
   f[dest+'_'+k]=z[srcname+'_'+k].copy()
 for k in ('x','y'):f['iso_'+k]=z['raw_heat_iso_'+k].copy()
 # Verify every active heat field survives the existing lossless packer.
 raw,spec=pack(f);restored=unpack(raw,spec)
 for k,x in f.items():
  y=restored[k];assert x.dtype==y.dtype and x.shape==y.shape,k
  prefix=k.rsplit('_',1)[0]
  if prefix in ('heat_clf','heat_reg','pulse','prior'):
   leaf=f[prefix+'_leaf'].astype(bool)
   if k.endswith('_value'):x,y=x[leaf],y[leaf]
   elif k.rsplit('_',1)[1] in ('feature','threshold','left','right','missing'):x,y=x[~leaf],y[~leaf]
  assert x.tobytes()==y.tobytes(),k
# The raw_heat-only branch never accesses heat_base for blending or uses
# the alternate feature-normalized/conditional models. Keep the same class,
# feature extraction and public online state, but no external file access.
start=src.index('# Optional model weights for research are numeric arrays')
assert src[start:].count("    _v81_asset_module.load=_a3_assets.__getitem__")==1
src=src[:start]+"""# Embedded raw-heat model replaces the original heat model exactly.
assert A3_MODE == 'raw_heat'
_v81_asset_module.load={'pulse':_v81_pulse_model,'heat':_v81_heat_model,'opening_prior':_v81_prior_model}.__getitem__
"""
cfg=json.loads(a.tuning.read_text());assert set(cfg)<= {'v83','actor','fusion','streak'}
if 'streak' in cfg:
 # Original physical release wrapper remains identical except for
 # additional confirmed-vacancy admission and stricter slack for new rooms.
 anchor='    confirmed=np.full(len(prob),False)'
 assert src.count(anchor)==1
 src=src.replace(anchor,anchor+'\n    history_only=np.full(len(prob),False)',1)
 anchor="        eligible &= confirmed | (prob<=float(cfg.get('flow_unconfirmed_p',.025)))"
 assert src.count(anchor)==1
 src=src.replace(anchor,'''        sh=np.asarray(getattr(a,'_v82_streak_conf',None))
        if sh.shape==(a.total_zones,):
            history_only=sh[sl].astype(bool)&~confirmed
            confirmed |= history_only
            V82_COUNTER['streak_admitted']+=int(history_only.sum())
'''+anchor,1)
 anchor="        slack=np.where(confirmed,slack,np.minimum(slack,float(cfg.get('flow_unconfirmed_K',.08))))"
 assert src.count(anchor)==1
 src=src.replace(anchor,anchor+"\n        slack=np.where(history_only,np.minimum(slack,float(globals().get('V82_STREAK_CONFIG',{}).get('max_K',.20))),slack)",1)
 src+='\n'+(R/'streak_release.py').read_text()+'\nV82_STREAK_CONFIG='+repr(cfg['streak'])+'\ninstall_streak(CountContext)\n'
if cfg.get('fusion'):
 src+='\n'+(R/'fusion_policy.py').read_text()+'\ninstall_fusion(HybridContext,'+repr(cfg['fusion'])+')\n'
src+='\nV83_CONFIG.update('+repr(cfg.get('v83',{}))+')\n'
if cfg.get('actor'):
 src+='_V82_ACTOR_TUNING='+repr(cfg['actor'])+'''
class TransferPolicy(TransferPolicy):
 def __init__(self,building_meta_data,action_spec):
  super().__init__(building_meta_data,action_spec)
  for k,v in _V82_ACTOR_TUNING.items():setattr(self.actor,k,v)
'''
compile(src,'V82-raw-candidate','exec')
def encode(b):
 e=base64.b85encode(lzma.compress(b,preset=9|lzma.PRESET_EXTREME)).decode('ascii')
 return '(\n'+''.join('    '+repr(e[i:i+500])+'\n'for i in range(0,len(e),500))+')\n'
start=boot.index('_v81_packed = (\n');end=boot.index('_v81_raw = _v81_compact_lzma.decompress',start)
boot=boot[:start]+'_v81_packed = '+encode(raw)+'\n_v81_spec = '+repr(spec)+'\n'+boot[end:]
boot=boot.replace(sha(oldraw),sha(raw));start=boot.index('_v81_source = (\n');end=boot.index('_v81_source = _v81_compact_lzma.decompress',start)
boot=boot[:start]+'_v81_source = '+encode(src.encode())+boot[end:]
boot=boot.replace(sha(lzma.decompress(base64.b85decode(v['_v81_source']))),sha(src.encode()))
compile(boot,'V82-raw-loader','exec');nb['cells'][1]['source']=boot.splitlines(keepends=True)
nb['cells'][0]['source'][0]='# V82 experimental raw heat controller (not promoted)\n'
for c in nb['cells']:
 if c.get('cell_type')=='code':c['execution_count']=None;c['outputs']=[]
data=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(data)<1_000_000,len(data);assert not a.out.exists();a.out.write_bytes(data)
a.out.with_suffix('.source.py').write_text(src)
receipt=dict(size_bytes=len(data),notebook_sha256=sha(data),source_sha256=sha(src.encode()),packed_models_sha256=sha(raw),input_notebook_sha256=sha(a.base.read_bytes()),input_model_sha256=sha(a.model.read_bytes()),tuning=cfg,active_model_bits_verified=True,closed_loop_parity='pending')
a.out.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
