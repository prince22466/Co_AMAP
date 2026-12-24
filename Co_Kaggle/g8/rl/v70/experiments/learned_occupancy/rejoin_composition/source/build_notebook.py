"""Append trained model to a pinned controller; no imports from the simulator."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path
PINS={'69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1','88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e','1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path);p.add_argument('--mode',choices=['shadow','veto'],default='shadow');p.add_argument('--family',choices=['x','event']);p.add_argument('--allow-pilot',action='store_true');a=p.parse_args()
 assert a.output.resolve()!=a.base.resolve() and sha(a.base) in PINS
 model=json.loads(a.model.read_text());assert model['format']=='causal-room-count-probability-v1'
 if model.get('pilot') and not a.allow_pilot:raise ValueError('Pilot models are diagnostic only')
 here=Path(__file__).parent
 assert all(model['source_hashes'][k]==sha(here/k) for k in ('occupancy_model.py','spec.py','features.py'))
 # Data/metrics excluded from deployment, only learned model, metadata and
 # calibrated parameters. Keep same feature runtime by embedding source.
 family=a.family or model.get('preferred_learned_family','x');assert family in model['models']
 if family=='event':assert model['source_hashes']['event_filter.py']==sha(here/'event_filter.py')
 chosen={'x':model['models']['x']}
 if family=='event':chosen['event']=model['models']['event']
 m={'models':chosen,'family':family,'feature_contract':{'room':model['room_features'],'global':model['global_features']},'source_model_sha256':sha(a.model)}
 payload=base64.b85encode(gzip.compress(json.dumps(m,separators=(',',':'),allow_nan=False).encode(),mtime=0)).decode()
 snippets=[(here/'spec.py').read_text(),(here/'features.py').read_text().replace('from spec import ROOM_FEATURES, GLOBAL_FEATURES',''),
           (here/'occupancy_model.py').read_text(),
           (here/'event_filter.py').read_text().replace('from occupancy_model import CountEstimator,condition_counts,softmax,normalized',''),
           '\nimport json,gzip,base64\nOCCUPANCY_ARTIFACT=json.loads(gzip.decompress(base64.b85decode('+repr(payload)+')))\nOCCUPANCY_MODE='+repr(a.mode)+'\n',
           (here/'controller_overlay.py').read_text()]
 nb=json.loads(a.base.read_text());cells=[c for c in nb['cells'] if c.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
 assert len(cells)==1
 src=''.join(cells[0]['source']);assert 'OCCUPANCY_ARTIFACT' not in src
 src=src+'\n\n'+'\n\n'.join(snippets);compile(src,str(a.output),'exec')
 cells[0]['source']=src.splitlines(keepends=True)
 a.output.write_text(json.dumps(nb))
 print(json.dumps({'base_sha256':sha(a.base),'artifact_sha256':sha(a.model),'notebook_sha256':sha(a.output),'mode':a.mode,'family':family}))
if __name__=='__main__':main()
