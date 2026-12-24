"""Preserve published V71 bytes/source prefix; create a separately named research notebook.

The no-artifact/no-inference build is an exact native fallback and is only
used for organizer smoke or injected test predictor. Learned deployment must
supply an independently frozen predictor and learned weights source.
"""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
FACTORY_DEFAULT='\n\n_TANK_LEARNED_FACTORY = None\n_TANK_LEARNED_MODE = "one-shot-utility"\n'
WRAPPER='''

class TransferPolicy(TransferPolicy):
    """Research wrapper; no trained model means bit-exact published V71 fallback."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        if _TANK_LEARNED_FACTORY is not None:
            predictor=_TANK_LEARNED_FACTORY()
            if not (callable(getattr(predictor,'predict',None)) and callable(getattr(predictor,'commit',None))):
                raise ValueError("stateful deployed tank predictor must implement pure predict and final commit")
            if _TANK_LEARNED_MODE=="one-shot-utility":
                self.storage_safety=LearnedTankSafety(predictor)
            elif _TANK_LEARNED_MODE=="admission-only":
                self.storage_safety=LearnedAdmissionSafety(predictor)
            else:
                raise ValueError("unknown separately frozen learned tank experiment mode")
            self.storage_safety._tank_model_ready=False

    def get_action(self,obs):
        result=super().get_action(obs)
        if isinstance(self.storage_safety,LearnedTankSafety):
            self.storage_safety.commit_final_observation(self.baseline,obs,self.actor)
        return result
'''

def render(base_bytes,optimizer_src,predictor_src=None):
    if hashlib.sha256(base_bytes).hexdigest()!=BASE_SHA:
        raise ValueError('Unexpected published V71 hash')
    nb=json.loads(base_bytes)
    cell=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V71TankSafety:' in ''.join(c['source'])]
    if len(cell)!=1:raise ValueError('Unexpected V71 controller cell')
    old=''.join(cell[0]['source'])
    extension=FACTORY_DEFAULT if predictor_src is None else FACTORY_DEFAULT+'\n\n'+predictor_src
    src=old+'\n\n'+optimizer_src+'\n\n'+(HERE/'admission_only.py').read_text()+'\n\n'+extension+'\n\n'+WRAPPER
    compile(src,'learned tank research controller','exec')
    cell[0]['source']=src.splitlines(keepends=True)
    nb['cells'][0]['source']=('# V71 research experiment: learned standby-tank retention\n\n'
      'Pinned published V71 native controller and separate model-based physical retention selector. '
      'Experimental only; no promotion or leaderboard claim. No learned artifact means exact V71 fallback.\n').splitlines(keepends=True)
    return (json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--predictor',type=Path);a=p.parse_args()
    raw=render(a.base.read_bytes(),(HERE/'tank_optimizer.py').read_text(),None if not a.predictor else a.predictor.read_text())
    with a.out.open('xb') as f:f.write(raw)
    print(hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
