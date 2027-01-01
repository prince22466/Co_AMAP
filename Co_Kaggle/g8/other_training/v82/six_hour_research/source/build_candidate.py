"""Reproducibly package an actually evaluated tuning arm into a standalone
Kaggle notebook, using the exact same overlay order as run_tune.py.
Compressed overlay only to satisfy existing notebook source-size limit.
Never overwrites the baseline, and does not submit or promote.
"""
import argparse,json,hashlib,lzma,base64,textwrap
import numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--tuning',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
R=Path(__file__).parent.resolve()
cfg=json.loads(a.tuning.read_text());assert set(cfg)<= {'v83','actor','daily','branch','hazard','teacher','opening'}
chunks=['# V82 research overlay: exact evaluated configuration, source retained in PR.']
def source(name):chunks.append((R/name).read_text())
def assignment(name,value):chunks.append(f'{name} = '+repr(value))
if cfg.get('daily'):
 source('daily_belief.py');assignment('DAILY_BELIEF_CONFIG',cfg['daily']);source('belief_hook.py')
if cfg.get('branch') or cfg.get('hazard') or cfg.get('teacher') or cfg.get('opening'):
 source('branch_policy.py')
 if cfg.get('branch',{}).get('model'):
  source('branch_selector.py')
  b=cfg['branch'];md=json.loads((R/b['model']).read_text())
  if b.get('min_gain')is not None:md['min_gain']=float(b['min_gain'])
  if b.get('cooldown')is not None:md['cooldown']=int(b['cooldown'])
  assignment('_v82_branch_asset',md);chunks.append("BRANCH_CONTROL['selector']=BranchSelector(_v82_branch_asset)\ndel _v82_branch_asset")
 else:chunks.append("BRANCH_CONTROL['mode']="+repr(cfg.get('branch',{}).get('fixed')))
if cfg.get('hazard'):
 source('hazard_history.py');assignment('HAZARD_CONFIG',cfg['hazard']);source('hazard_service.py')
if cfg.get('teacher'):
 source('teacher_features.py');source('teacher_model.py')
 tc=cfg['teacher'];md=json.loads((R/tc['model']).read_text())
 assignment('TEACHER_CONFIG',{k:v for k,v in tc.items()if k!='model'})
 # Store only topology and active feature/threshold/leaf-value data.
 # ExtraTrees is depth-first: left child is next node. Values were
 # rounded to seven decimals during training and integer representation
 # preserves their exact IEEE decoding (asserted).
 raw=bytearray();lens=[]
 for key in ('room','ahu'):
  lengths=[]
  for t in md[key]:
   f=np.asarray(t['feature']);n=len(f);lengths.append(n);leaf=f<0;ix=np.flatnonzero(~leaf)
   assert n<32767 and np.all(np.asarray(t['left'])[ix]==ix+1) and np.max(f,initial=0)<255
   vals=np.asarray(t['value'],float)[leaf];v=np.rint(vals*1e7).astype('<i4');assert np.array_equal(v.astype(float)/1e7,vals)
   raw.extend(np.packbits(leaf,bitorder='little').tobytes());raw.extend(np.asarray(f[ix],dtype='u1').tobytes());raw.extend(np.asarray(t['threshold'],dtype='<f8')[ix].tobytes());raw.extend(np.asarray(np.asarray(t['right'])[ix]-ix,dtype='<u2').tobytes());raw.extend(v.tobytes())
  lens.append(lengths)
 assignment('_v82_teacher_binary',base64.b85encode(lzma.compress(raw,preset=9|lzma.PRESET_EXTREME)).decode('ascii'))
 assignment('_v82_teacher_lengths',lens)
 assignment('_v82_teacher_meta',{k:v for k,v in md.items()if k not in ('room','ahu')})
 source('teacher_asset_unpack.py')
 source('teacher_policy.py')
if cfg.get('opening'):
 assignment('OPENING_CORRIDOR_CONFIG',cfg['opening']);source('opening_corridor.py')
if cfg.get('v83'):chunks.append('V83_CONFIG.update('+repr(cfg['v83'])+')')
if cfg.get('actor'):
 assignment('_V82_ACTOR_TUNING',cfg['actor'])
 chunks.append("""class TransferPolicy(TransferPolicy):
 def __init__(self,building_meta_data,action_spec):
  super().__init__(building_meta_data,action_spec)
  for k,v in _V82_ACTOR_TUNING.items():setattr(self.actor,k,v)
""")
source_text='\n\n'.join(chunks)+'\n';compile(source_text,'V82-research-overlay','exec')
raw=source_text.encode('utf-8');packed=base64.b85encode(lzma.compress(raw,preset=9|lzma.PRESET_EXTREME)).decode('ascii');sha=hashlib.sha256(raw).hexdigest()
overlay='\n# V82 tested research overlay (source in PR, compressed for 1 MB cap).\nimport base64 as _v82_b64, lzma as _v82_lzma, hashlib as _v82_hash\n_v82_overlay = (\n'+''.join(repr(x)+'\n'for x in textwrap.wrap(packed,1200)) +f")\n_v82_overlay = _v82_lzma.decompress(_v82_b64.b85decode(_v82_overlay))\nassert _v82_hash.sha256(_v82_overlay).hexdigest()=={sha!r}\nexec(compile(_v82_overlay,'V82-research-overlay','exec',dont_inherit=True),globals())\ndel _v82_overlay\n"
nb=json.loads(a.base.read_text());idx=[i for i,c in enumerate(nb['cells'])if c['cell_type']=='code'and 'class TransferPolicy('in ''.join(c['source'])];assert len(idx)==1
cell=nb['cells'][idx[0]];s=''.join(cell['source'])+overlay;compile(s,'V82-candidate-notebook','exec');cell['source']=s.splitlines(keepends=True)
for c in nb['cells']:
 if c.get('cell_type')=='markdown' and 'Version 81'in ''.join(c['source']):c['source']=''.join(c['source']).replace('Version 81','Version 82 experimental candidate').splitlines(keepends=True)
 if c.get('cell_type')=='code':c['execution_count']=None;c['outputs']=[]
data=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode('utf-8')
if len(data)>=1_000_000:raise RuntimeError(('Kaggle source cap',len(data),'keep V82 unchanged'))
assert not a.out.exists();a.out.write_bytes(data)
a.out.with_suffix('.overlay.py').write_text(source_text)
print(json.dumps(dict(path=str(a.out),size_bytes=len(data),overlay_source_bytes=len(raw),overlay_sha256=sha,notebook_sha256=hashlib.sha256(data).hexdigest(),base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),tuning=cfg)))
