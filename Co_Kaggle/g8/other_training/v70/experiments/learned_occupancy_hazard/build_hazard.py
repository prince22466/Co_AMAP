"""Build exact frozen hazard artifact on native V68 or approved safe rejoin."""
import argparse,base64,gzip,hashlib,json,re
from pathlib import Path
PINS={'88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e','69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--base',type=Path,required=True);a.add_argument('--model',type=Path,required=True)
 a.add_argument('--prior-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--mode',choices=['shadow','veto'],default='shadow');x=a.parse_args()
 assert sha(x.base) in PINS and x.base.resolve()!=x.out.resolve()
 m=json.loads(x.model.read_text());assert m['format']=='native-conditioned-false-vacancy-hazard-v1'
 here=Path(__file__).parent;assert m['source_hashes']['hazard_features.py']==sha(here/'hazard_features.py')
 assert sha(x.prior_dir/'spec.py')=='9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334'
 assert sha(x.prior_dir/'features.py')=='f610cd4ae35c7c400c6ad6004154804eea81dd5aafed654794aed8e40465835f'
 art={'model':m['model'],'calibration':{'hazard':m['calibration']['hazard']},'source_model_sha256':sha(x.model),'variant':m['variant']}
 payload=base64.b85encode(gzip.compress(json.dumps(art,separators=(',',':'),allow_nan=False).encode(),mtime=0)).decode()
 snippets=[(x.prior_dir/'spec.py').read_text(),(x.prior_dir/'features.py').read_text().replace('from spec import ROOM_FEATURES, GLOBAL_FEATURES',''),
           re.sub(r'\bFEATURES\b','_OCC_HAZARD_FEATURE_NAMES',(here/'hazard_features.py').read_text()),'\nimport json,gzip,base64\nHAZARD_ARTIFACT=json.loads(gzip.decompress(base64.b85decode('+repr(payload)+')))\nHAZARD_MODE='+repr(x.mode)+'\n',(here/'hazard_overlay.py').read_text()]
 nb=json.loads(x.base.read_text());cells=[c for c in nb['cells'] if c.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
 assert len(cells)==1
 s=''.join(cells[0]['source']);assert 'HAZARD_ARTIFACT' not in s
 s=s+'\n\n'+'\n\n'.join(snippets);compile(s,str(x.out),'exec');cells[0]['source']=s.splitlines(keepends=True)
 x.out.write_text(json.dumps(nb));print(json.dumps({'base_sha256':sha(x.base),'model_sha256':sha(x.model),'notebook_sha256':sha(x.out),'mode':x.mode,'variant':m['variant']}))
if __name__=='__main__':main()
