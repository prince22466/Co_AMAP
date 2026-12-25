"""Deterministically add trajectory prior to exact historical corrected V72.

Historical evidence package, old builder/receipts and all original notebook
code remain intact; this builder only appends additive research runtime.
"""
import argparse,hashlib,json
from pathlib import Path
from generate_capture import render

HERE=Path(__file__).resolve().parent
BASE_SHA='4ce210457acdbc8d4f7fa502818e47f989853ce62a15c8c0937c62b52e6195cb'
WEIGHT_SHA='8926add646e87ad1b9a0db275e1952453e3952c3faa25b4db5988aa5b723098f'
NOMINATION_SHA='eb1683251279e064b14b3eadc7c0b1693817bfa840c49d4f2195e6ed10feb4ec'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(s):return hashlib.sha256(s).hexdigest()

def strip_source(path,prefixes):
    return ''.join(line for line in Path(path).read_text().splitlines(keepends=True)
                   if not line.startswith(prefixes))

def render_notebook(base):
    if sha(base)!=BASE_SHA:raise ValueError('Exact pre-trajectory V72 notebook required')
    if sha(HERE/'weights.json')!=WEIGHT_SHA or sha(HERE/'nomination.json')!=NOMINATION_SHA:
        raise ValueError('Frozen trajectory fit digests mismatch')
    if (HERE/'capture_runtime.py').read_text()!=render(HERE.parent/'source/occupancy_model_v72_filter.py'):
        raise ValueError('Generated factor capture differs')
    weights=json.loads((HERE/'weights.json').read_text())['clock10']
    # Artifact is the exact OOF-selected clock10; no test-selected rule change.
    if [v for i,v in enumerate(weights) if i not in (2,3)]!=[0.]*10 or tuple(weights[2:4])!=(0.37844951428912793,1.0):
        raise ValueError('Wrong frozen clock10 weights')
    srcs=('capture_runtime.py','frozen_config.py','streaming.py','runtime.py')
    addon='\n\n'.join([
        strip_source(HERE/srcs[0],('from occupancy_model_v72_filter import',)),
        (HERE/srcs[1]).read_text(),
        strip_source(HERE/srcs[2],('from .frozen_config import',)),
        strip_source(HERE/srcs[3],('from occupancy_model_v72_final_guarded import','from .capture_runtime import','from .streaming import')),
        '''# V72 count-first research output; keep old target projection fields.
V72Backend = V72TrajectoryBackend

class TransferPolicy(TransferPolicy):
    def get_occupancy_prediction(self):
        """Last selected actor count prediction; not an HVAC action or admission."""
        last=getattr(self.actor,'_v72_last',None)
        pred=last.get('prediction') if last else None
        return copy.deepcopy(pred.get('count_prediction')) if pred else None
'''
    ])
    nb=json.loads(Path(base).read_bytes())
    cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V72WholeRoomBackend' in ''.join(c['source'])]
    if len(cells)!=1:raise ValueError('Unexpected base notebook')
    cell=cells[0];old=''.join(cell['source']);new=old+'\n\n'+addon
    compile(new,'<trajectory V72>','exec')
    cell['source']=new.splitlines(keepends=True)
    md=''.join(nb['cells'][0]['source'])
    nb['cells'][0]['source']=(md+'''\n## Count-first trajectory research (prediction only)
The original controller/admission path and sequential filter state are unchanged.
The additive count_prediction field provides clock10 corrected current count
distribution, expectation and total-consistent MAP, plus trajectory10 60-minute
future count distribution and per-room marginal mode when history supports it.
Future forecast uses no realized future headcount. Get the last prediction with
TransferPolicy.get_occupancy_prediction(). No new controller-performance claim;
not qualified for submission. See [V72 trajectory research](../other_training/v72/trajectory_prior/README.md).\n''').splitlines(keepends=True)
    output=json.dumps(nb).encode()
    receipt={'scope':'Prediction-only append to pinned V72; original code prefix and controller/admission unchanged. No refit or controller score claim.',
             'base_notebook_sha256':BASE_SHA,'base_code_sha256':digest(old.encode()),
             'appended_code_sha256':digest(addon.encode()),'notebook_sha256':digest(output),
             'weights_sha256':WEIGHT_SHA,'nomination_sha256':NOMINATION_SHA,
             'source_sha256':{n:sha(HERE/n) for n in srcs},'builder_sha256':sha(__file__)}
    return output,receipt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    receipt=a.out.with_suffix('.build.json')
    if a.out.exists() or receipt.exists() or a.out.resolve()==a.base.resolve():
        raise ValueError('Refuse to overwrite any existing artifact')
    result,metadata=render_notebook(a.base)
    a.out.write_bytes(result)
    receipt.write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
