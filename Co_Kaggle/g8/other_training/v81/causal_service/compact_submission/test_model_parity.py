"""Model parity across split boundaries, NaNs, and randomized observations."""
import json, hashlib, sys, ast, base64, io
from pathlib import Path
import numpy as np
from compact_models import pack, unpack
p=Path(__file__).resolve().parent
r=p.parent/'v81_review'
sys.path.insert(0,str(r if (r/'portable_hgb.py').exists() else p.parent/'promotion'))
from portable_hgb import load_frozen_models
old=Path(sys.argv[1]) if len(sys.argv)>1 else r/'submission-nb - Version 81.ipynb'
src=''.join(json.loads(old.read_bytes())['cells'][1]['source'])
start=src.index('\n_v81_model_blob = (')
end=src.index('\nfrom _g8v81_adaptive_portable_hgb import load_frozen_models',start)
raw=base64.b64decode(ast.literal_eval(ast.parse(src[start:end]).body[0].value))
with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
    raw,spec=pack(arrays); decoded=unpack(raw,spec)
    meta=json.loads(arrays['metadata'].tobytes())
    oldmodels=load_frozen_models(arrays,meta)
    models=load_frozen_models(decoded,meta)
rng=np.random.default_rng(42);report={}
def flatten(t):return [t[0],t[1]['clf'],t[1]['reg'],t[2]['model']]
for label,a,b in zip(('pulse','heat_clf','heat_reg','prior'),flatten(oldmodels),flatten(models)):
    x=rng.normal(size=(512,a.n_features_in_));x[:64]*=100;x[rng.random(x.shape)<.12]=np.nan
    active=np.flatnonzero(~a.arrays['leaf'].astype(bool))
    for j,k in enumerate(rng.choice(active,128,replace=False)):
        f=a.arrays['feature'][k];t=a.arrays['threshold'][k]
        x[j,f]=(t,np.nextafter(t,-np.inf),np.nextafter(t,np.inf))[j%3]
    for native in (True,False):
        assert np.array_equal(a._raw(x,native),b._raw(x,native)),label
    report[label]={'rows':len(x),'raw_exact_native':True,'raw_exact_numpy':True}
assert np.array_equal(oldmodels[1]['iso'].predict(np.linspace(0,1,1000)),models[1]['iso'].predict(np.linspace(0,1,1000)))
report['isotonic_exact']=True
(p/'model_parity.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
