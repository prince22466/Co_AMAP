"""Build standalone V81 from the exact tested risk-aware opening LP controller.
The only adaptation to research code is import relocation, numeric model loading,
and the frozen winning runtime configuration. No oracle/teacher assets.
"""
import base64,hashlib,json,re
from review_fixes import patch_helper, patch_actor
from pathlib import Path
r=Path(__file__).resolve().parent.parent;p=r/'v81_review';root=r.parent.parent
nb_path=r/'V85_open_risk.ipynb';assert hashlib.sha256(nb_path.read_bytes()).hexdigest()=='0f7a78a8b8d3c16ba79140cb276d2a61f3d30c2a2b887bb40cc8e9ddbeb179ba'
nb=json.loads(nb_path.read_text());src=patch_actor(''.join(nb['cells'][1]['source']));cfg=json.loads((r/'round4/lp_open_risk.json').read_text());receipt=json.loads((r/'round4/lp_open_risk_4109/summary.json').read_text());assert cfg==receipt['v83_config']
# Dependency order. Use private aliases so normal installed module names remain untouched.
paths=[('portable_hgb',p/'portable_hgb.py'),('pulse_features',r/'pulse_features.py'),('flow_occupancy',r/'flow_occupancy.py'),('pulse_filter',r/'pulse_filter.py'),('rom_highpass',r/'rom_highpass.py'),('heat_signature',r/'heat_signature.py'),('stream_features',root/'occupancy_return/stream_features.py'),('portable_inference',root/'occupancy_return/portable_inference.py'),('v82_runtime',root/'occupancy_integration/v82_runtime.py'),('diff_observer',r/'diff_observer.py'),('rom_context',r/'rom_context.py'),('rom_live',r/'rom_live.py'),('opening_prior_features',r/'opening_prior_features.py'),('pulse_context',r/'pulse_context.py'),('count_runtime',r/'count_runtime.py'),('hybrid_context',r/'hybrid_context.py'),('opening_prior_runtime',r/'opening_prior_runtime.py'),('round4.lp_thermal',r/'round4/lp_thermal.py'),('round4.lp_soft',r/'round4/lp_soft.py')]
rename={name:'_g8v81_adaptive_'+name.replace('.','_') for name,_ in paths};rename['joblib']='_g8v81_adaptive_assets'
def relocate(s):
 for old,new in rename.items():s=re.sub(r'(?m)^from '+re.escape(old)+r'(?= import )','from '+new,s)
 # Replace only the joblib import, preserving the local alias and tested calls.
 s=re.sub(r'(?m)^import ([^\n]*?)(,\s*joblib)(?=,|$)',r'import \1\nimport _g8v81_adaptive_assets as joblib',s)
 # The count runtime imports `numpy as np, joblib,copy`: normalize this exact case.
 s=s.replace('import _g8v81_adaptive_assets as joblib,copy','import _g8v81_adaptive_assets as joblib\nimport copy')
 return s
boot='''# Standalone, embedded numeric model parameters and helper modules.
import sys as _v81_sys, types as _v81_types, base64 as _v81_b64, io as _v81_io, json as _v81_json
import numpy as _v81_np

def _v81_install_helper(name, source):
    module = _v81_types.ModuleType(name)
    _v81_sys.modules[name] = module
    exec(compile(source, '<embedded '+name+'>', 'exec', dont_inherit=True), module.__dict__)
    return module
'''
name,loc=paths[0];boot+=f'\n_v81_install_helper({rename[name]!r}, {relocate(patch_helper(name,loc.read_text()))!r})\n'
b=base64.b64encode((p/'frozen_models.npz').read_bytes()).decode();boot+='\n_v81_model_blob = (\n'+''.join('    '+repr(b[i:i+100])+'\n' for i in range(0,len(b),100))+')\n'
boot+='''
from _g8v81_adaptive_portable_hgb import load_frozen_models as _v81_load_frozen_models
with _v81_np.load(_v81_io.BytesIO(_v81_b64.b64decode(_v81_model_blob)), allow_pickle=False) as _v81_model_data:
    _v81_metadata = _v81_json.loads(_v81_model_data['metadata'].tobytes())
    _v81_pulse_model, _v81_heat_model, _v81_prior_model = _v81_load_frozen_models(_v81_model_data, _v81_metadata)
del _v81_model_blob
_v81_asset_module = _v81_types.ModuleType('_g8v81_adaptive_assets')
_v81_asset_module.load = {'pulse': _v81_pulse_model, 'heat': _v81_heat_model, 'opening_prior': _v81_prior_model}.__getitem__
_v81_sys.modules[_v81_asset_module.__name__] = _v81_asset_module
'''
for name,loc in paths[1:]:boot+=f'\n_v81_install_helper({rename[name]!r}, {relocate(patch_helper(name,loc.read_text()))!r})\n'
src=boot+'\n'+relocate(src)+'\n# Freeze EXACT winning configuration (no teacher, no ROM or oracle).\nV82_MODE = "v83"\nV83_CONFIG = '+repr(cfg)+'\nV83_COUNT_MODEL = "pulse"\nV84_HEAT_MODEL = "heat"\nV83_PRIOR_MODEL = "opening_prior"\nV84_ROM_MODEL = None\nV83_TARGET_MODEL = None\nV82_TEACHER_FACTORY = None\n'
compile(src,'V81-adaptive','exec');nb['cells'][0]['source']=['# Version 81: building-adaptive room/AHU controller\n','Retains online thermal experience, adds causal occupancy-event/heat inference, selective room service release and risk-aware multi-step opening LP.\n','Frozen from the best measured causal research candidate (Singapore 7: 4,109 steps, loss 0.0053576652 vs original V81 0.0055113012). Other climate coverage remains limited.\n','Self-contained numeric model parameters; no teacher actions, raw historical observation bank, future occupancy or evaluation loss at runtime.\n'];nb['cells'][1]['source']=src.splitlines(keepends=True)
for cell in nb['cells']:
 if cell['cell_type']=='code':cell['outputs']=[];cell['execution_count']=None
out=p/'submission-nb - Version 81.ipynb';out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n');print(out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
