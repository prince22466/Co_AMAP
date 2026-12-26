from pathlib import Path
import json,hashlib
here=Path(__file__).parent
import argparse
p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('out',type=Path);p.add_argument('--no-value',action='store_true');a=p.parse_args()
assert hashlib.sha256(a.parent.read_bytes()).hexdigest()=='fc9c3764d29e400d46b7c1b93d84b92e0323c19497baf16eab2b4bd9efb90fe9'
j=json.loads(a.parent.read_bytes());c=j['cells'][1];s=''.join(c['source']);k='        temperature = np.array([s["temperature_k"] for s in states], dtype=float)\n        # Latch deep drift'
assert s.count(k)==1;s=s.replace(k,k[:k.index('        # Latch')]+'        day_update(self,temperature,dow,self.ctx_hod)\n        # Latch deep drift')
k='        cost_mat = total_cost.reshape(n_cand, 2)'
assert s.count(k)==2
block="""        _grad_day=day_grad(self,real_low,real_high,sl)
        if _grad_day is not None and np.any(_grad_day!=0.):
            self._v73_note('day_value_supported_menu')
            _delta=(x.reshape(n_cand,2,n_z)-x.reshape(n_cand,2,n_z)[0:1])@_grad_day
            if np.isfinite(_delta).all():
                self._v73_note('day_value_nontrivial_menu',int(np.any(np.abs(_delta)>1.e-8)))
                total_cost += _delta.reshape(n_rows)
"""
if not a.no_value:s=s.replace(k,block+k)
s+='\n'+(here/'value.py').read_text()+'\n'
compile(s,'notebook','exec');c['source']=s.splitlines(keepends=True)
a.out.write_text(json.dumps(j,indent=1,ensure_ascii=False)+'\n')
