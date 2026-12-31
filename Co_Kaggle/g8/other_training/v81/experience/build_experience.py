"""Rebuild from the exact published one-change V81 notebook."""
import argparse, hashlib, json
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace_once(s,a,b):
    if s.count(a)!=1:raise ValueError(f'anchor count {s.count(a)}: {a[:80]}')
    return s.replace(a,b,1)

def from_v80(src):
    # This first commit is exactly PR #319's initial V81.
    s=Path(src).read_text()
    s=replace_once(s,'# Version 80: passive-first and equivalent-service candidate research\\n','# Version 81: remove additional discomfort weighting\\n')
    s=replace_once(s,'Built on exact V78. Candidate generation is expanded without changing the existing score.\\n','Built on exact tested V80. Set comfort_risk_mult to 1.00 instead of 1.08.\\n')
    s=replace_once(s,'New features are experimental; see the V80 research README and validation record.\\n','All other executable source remains identical to V80; experimental, pending comparative validation.\\n')
    return replace_once(s,'comfort_risk_mult=1.08,','comfort_risk_mult=1.00,')

def build(base,extension):
    nb=json.loads(base);cell=nb['cells'][1];src=''.join(cell['source'])
    start=src.index('    def _rollout_score(')
    end=src.index('    def _v76_project_rows(',start)
    core=src[start:end]
    core=replace_once(core,'        forecast_risk,\n    ):','        forecast_risk,\n        experience_delta=None,\n    ):')
    core=replace_once(core,'            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)\n','''            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)
            if h == 0 and experience_delta is not None:
                # The learned residual is a one-step outcome correction, not
                # a permanent heat source or a change to identified physics.
                correction = np.repeat(experience_delta, 2, axis=0)
                x_next = x_next + correction
                free_next = free_next + m * correction
''')
    src=src[:start]+core+src[end:]
    src=replace_once(src,'        best_idx = int(np.argmin(costs))\n        ref_cost = costs[0]', '''        # Run the exact native score first. Only a trusted, same-state
        # interpolation may add a second rollout; native invalid rows stay invalid.
        try:
            _delta81 = _v81_rank_delta(self,current,idle,outside,sl,returning,run0,sat0,recirc0,air0,valve0,costs,forecast_risk)
            if _delta81 is not None:
                _local81 = self._rollout_score(
                    run0,sat0,recirc0,peak0,air0,valve0,
                    outside,w_area,current,idle,gain,mem,
                    real_low,real_high,roll_low,roll_high,safe_margin,vacant,
                    w_elec,w_gas,occ,term_elec,term_gas,term_scale,sl,forecast_risk,
                    experience_delta=_delta81)
                _local81 = np.where(np.isfinite(costs),_local81,np.inf)
                if np.isfinite(_local81[0]) and np.isfinite(_local81).any():
                    costs = _local81
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError):
            pass  # Optional learned model cannot take down native dispatch.
        best_idx = int(np.argmin(costs))
        ref_cost = costs[0]''')
    src += '\n\n# --- V81 online transition memory ---\n'+extension.rstrip()+'\n'
    cell['source']=src.splitlines(keepends=True)
    nb['cells'][0]['source']=[
        '# Version 81: online experience-based thermal transition model\n',
        'Built on initial V81 (exact tested V80 with comfort_risk_mult=1.00).\n',
        'Learn room transition residuals from causal public observations and final commands; use supported interpolation in the primary scorer.\n',
        'Experimental: the native thermal model handles unsupported states, and existing hard safety paths remain in force.\n',
    ]
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),'<v81>', 'exec')
    return json.dumps(nb,ensure_ascii=False,indent=1)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--from-v80',action='store_true');p.add_argument('--base-out',type=Path)
    a=p.parse_args()
    base=from_v80(a.base) if a.from_v80 else a.base.read_text()
    if a.base_out:a.base_out.write_text(base)
    output=build(base,Path(__file__).with_name('experience.py').read_text())
    a.output.write_text(output)
    print('base SHA256',hashlib.sha256(base.encode()).hexdigest(),'output SHA256',sha(a.output))
