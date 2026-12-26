from pathlib import Path
import json,sys,hashlib
source=Path(sys.argv[1]);out=Path(sys.argv[2]);assert hashlib.sha256(source.read_bytes()).hexdigest()=='8670584232b35d2b1e05a9503d2c9a1eb069a9677a8c0eb9ef24994afe7428fe'
j=json.loads(source.read_bytes());c=j['cells'][1];s=''.join(c['source']);k='        temperature = np.array([s["temperature_k"] for s in states], dtype=float)\n        # Latch deep drift';assert s.count(k)==1;s=s.replace(k,k[:k.index('        # Latch')]+'        day_update(self,temperature,dow,self.ctx_hod)\n        # Latch deep drift')
# _day_first is provided by opener only when public headcount has not yet been positive.
k='        cost_mat = total_cost.reshape(n_cand, 2)'
assert s.count(k)==2
block="""        _grad_day=(day_grad(self,real_low,real_high,sl)
                    if getattr(self,'_day_first',None) is not None
                    and getattr(self,'_dose_day',None) is not None and not getattr(self,'_dose_closed',False) else None)
        if _grad_day is not None and np.any(_grad_day!=0.):
            self._v73_note('matched_opening_value_supported')
            _delta=(x.reshape(n_cand,2,n_z)-x.reshape(n_cand,2,n_z)[0:1])@_grad_day
            if np.isfinite(_delta).all():
                self._v73_note('matched_opening_value_nontrivial',int(np.any(np.abs(_delta)>1.e-8)))
                total_cost += _delta.reshape(n_rows)
"""
s=s.replace(k,block+k);v=(Path(__file__).parent/'value.py').read_text()
k="if d is None or not d['watch'] or getattr(actor,'_v73_planner_blocked',True):return None";assert v.count(k)==1
s+='\n'+v.replace(k,"if d is None or getattr(actor,'_v73_planner_blocked',True):return None")+'\n'
compile(s,'integrated','exec');c['source']=s.splitlines(keepends=True)
out.write_text(json.dumps(j,indent=1,ensure_ascii=False)+'\n')
