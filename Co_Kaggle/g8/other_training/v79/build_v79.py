"""Rebuild standalone V79 from exact V78 notebook plus one reviewed overlay."""
import argparse,hashlib,json
from pathlib import Path
SHA='f3dcc04e055b4e9ba49e3c33bddb82f20c9c8d0cfa6cf4acd6643c5a349f79cd'
def build(parent, overlay):
    raw=Path(parent).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA: raise ValueError('wrong V78 notebook')
    nb=json.loads(raw)
    cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
    assert len(cells)==1
    cell=cells[0];s=''.join(cell['source'])
    def inject(before,after,count=1):
        nonlocal s
        assert s.count(before)==count,(before,s.count(before),count)
        s=s.replace(before,after)
    inject('        self._v77_history.begin(dow, self.ctx_hod, readings[2], temperature, zone_outdoor, baseline.morning)\n','        self._v77_history.begin(dow, self.ctx_hod, readings[2], temperature, zone_outdoor, baseline.morning)\n        _v79_begin(self, dow, self.ctx_hod, temperature, zone_outdoor, readings[2], now)\n')
    inject('            low, high = self._v73_plan_targets(baseline, now, soon, readings[2], low, high, current, idle)\n','            low, high = self._v73_plan_targets(baseline, now, soon, readings[2], low, high, current, idle)\n        if _v79_enabled():\n            low, high = _v79_tune_bands(self, low, high, idle, *baseline.comfort)\n')
    inject('        self._v77_history.commit(idle, self.response.gain, air, intercept, valves, zone_outdoor)\n','        self._v77_history.commit(idle, self.response.gain, air, intercept, valves, zone_outdoor)\n        _v79_stage(self, baseline, current, idle, air, intercept, valves, zone_outdoor, readings[2], continuous, discrete)\n')
    inject('        safe_margin = np.clip(self.base_margin + self.sigma_mult * sig, 0.015, 0.095)\n','        safe_margin = np.clip(self.base_margin + self.sigma_mult * sig, 0.015, 0.095)\n        safe_margin = _v79_safe_margin(self, safe_margin, sl, real_high-real_low)\n')
    inject('        safe_margin=np.clip(self.base_margin+self.sigma_mult*sigma,.015,.095)\n','        safe_margin=np.clip(self.base_margin+self.sigma_mult*sigma,.015,.095)\n        safe_margin=_v79_safe_margin(self,safe_margin,sl,real_high-real_low)\n')
    inject('                    total_cost += w_comf * shortfall.sum(axis=1)\n','                    total_cost += w_comf * shortfall.sum(axis=1)\n                    total_cost += _v79_extra_risk(self,x_next,h,sl,real_low,real_high,vacant,w_comf)\n',count=2)
    inject('                step_loss += w_comf * shortfall.sum(axis=1)\n','                step_loss += w_comf * shortfall.sum(axis=1)\n                step_loss += _v79_extra_risk(self,x_next,h,sl,real_low,real_high,vacant,w_comf)\n',count=2)
    s=s.rstrip()+'\n\n# --- V79 feedback.py ---\n'+Path(overlay).read_text().rstrip()+'\n'
    compile(s,'V79 controller','exec')
    cell['source']=s.splitlines(keepends=True)
    titles=[c for c in nb['cells'] if c['cell_type']=='markdown' and ''.join(c['source']).startswith('# Version 78:')]
    assert len(titles)==1
    titles[0]['source']=[
        '# Version 79: causal selected-action feedback\n',
        'Experimental V78-derived controller. Adaptive dry-coil cooling residuals and bounded comfort risk.\n',
        'The notebook is self-contained; physical closed-loop improvement is not yet established.\n',
    ]
    # Clear stale execution outputs; preserve the actual V78 submission interface.
    for c in nb['cells']:
        if c['cell_type']=='code':
            c['execution_count']=None;c['outputs']=[]
    return json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('parent');p.add_argument('output');p.add_argument('--overlay',default=str(Path(__file__).with_name('feedback.py')))
    a=p.parse_args();Path(a.output).write_text(build(a.parent,a.overlay),encoding='utf-8')
