import os,json,hashlib
from pathlib import Path
w=Path(__file__).parent
repo=Path(os.environ.get('CO_AMAP_ROOT','/tmp/v68-value-repo'))
native=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
src=(w/'original_hold.py').read_text()
assert hashlib.sha256(src.encode()).hexdigest()=='441fbdb5daff8b122c37f61a40d978d7dc39c3810070d7d8175c8cda88e10e10'
src=src.replace('self.tank_hold_steps = 0','self.tank_hold_steps = 0\n        self.precharge = NativePrechargeEvidence()\n        self.precharge_denied_steps = 0')
src=src.replace('self._tank_hold_rates.clear()\n            self._tank_hold_abs','self._tank_hold_rates.clear()\n            self.precharge = NativePrechargeEvidence()\n            self._tank_hold_abs')
src=src.replace('native=super()._water_supply_command(b,peak,outdoor,temperature,tank,now,soon)','native=super()._water_supply_command(b,peak,outdoor,temperature,tank,now,soon)\n        self.precharge.observe(self._tank_hold_abs if self._tank_hold_tick is not None else None,\n                               330.+20.*native,tank,peak)')
src=src.replace('self.tank_hold_steps+=1','if not self.precharge.authorize():\n            self.precharge_denied_steps += 1\n            return native\n        self.precharge.mark_hold()\n        self.tank_hold_steps+=1')
src=(w/'evidence_gate.py').read_text()+'\n'+src
(w/'guarded_hold.py').write_text(src)
b=native.read_bytes();assert hashlib.sha256(b).hexdigest()=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
d=json.loads(b);p=d['cells'][1];p['source']=(''.join(p['source'])+'\n\n'+src).splitlines(keepends=True)
compile(''.join(p['source']),'<v70-precharge>','exec')
nb=w/'guarded_hold.ipynb';nb.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
print('candidate',hashlib.sha256(nb.read_bytes()).hexdigest())
