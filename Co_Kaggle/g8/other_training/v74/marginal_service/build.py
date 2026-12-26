"""Generate V74 service-only experiment from exact reviewed V73 notebook."""
import argparse, json, hashlib, re
from pathlib import Path
V73='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'
P=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def patch_once(s,a,b):
    if s.count(a)!=1:raise ValueError(f'anchor mismatch: {a}')
    return s.replace(a,b)
def build(base,out,enabled=True):
    if sha(base)!=V73:raise ValueError('wrong reviewed V73 parent')
    nb=json.loads(base.read_text())
    c=nb['cells'][1];s=''.join(c['source'])
    start=s.index('    def _rollout_score(');end=s.index('    def _running_limits(',start)
    score=s[start:end].replace('def _rollout_score(', 'def _v74_rollout_score(',1)
    score=patch_once(score,'drift_off = np.tile(np.array([-0.02, 0.02]), n_cand)[:, None]',
         'drift_off = np.tile(np.array([-1., 1.]), n_cand)[:, None] * np.maximum(.02, self.response.sigma[sl])[None,:]')
    score=patch_once(score,'        first_true_dev = np.zeros(n_rows, dtype=float)',
         '''        first_true_dev = np.zeros(n_rows, dtype=float)
        resource = np.zeros((n_rows,2))
        cold_path = np.zeros((n_rows,self.horizon,n_z))
        hot_path = np.zeros_like(cold_path)
        # Cold tank bound for the first candidate step; retain native modeled
        # command-temperature for subsequent shared target continuation.
        first_tank = np.tile([min(350.,self.ctx_tank),350.],n_cand)[:,None]
        if self.instant_boiler is True:
            first_tank[:] = 350.''')
    score=patch_once(score,'                    total_cost += w_comf * shortfall.sum(axis=1)\n                    x, free',
         '''                    total_cost += w_comf * shortfall.sum(axis=1)
                    cold_path[:,h,:] = np.maximum(0.,real_low-x_next)
                    hot_path[:,h,:] = np.maximum(0.,x_next-real_high)
                    x, free''')
    score=patch_once(score,'valve_s * (self.WATER * np.maximum(0.0, 350.0 - supply_col)),',
         'valve_s * (self.WATER * np.maximum(0.0, (first_tank if h==0 else 350.) - supply_col)),')
    score=patch_once(score,'            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw',
         '''            resource[:,0] += w_elec[h] * (fan_kw + chill_kw + pump_kw)
            resource[:,1] += w_gas[h] * gas_kw
            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw''')
    score=patch_once(score,'            if occ[h]:\n                dev =',
         '''            if occ[h]:
                cold_path[:,h,:] = np.maximum(0.,real_low-x_next)
                hot_path[:,h,:] = np.maximum(0.,x_next-real_high)
                dev =''')
    score=patch_once(score,'        return np.where(valid_cand, worst_cost, np.inf)',
         '''        return (np.where(valid_cand, worst_cost, np.inf),
                resource.reshape(n_cand,2,2).max(axis=1),
                cold_path.reshape(n_cand,2,self.horizon,n_z),
                hot_path.reshape(n_cand,2,self.horizon,n_z))''')
    overlay=(P/'marginal_overlay.py').read_text()
    if not enabled:overlay=overlay.replace('V74_SERVICE_ENABLED = True','V74_SERVICE_ENABLED = False')
    # Place scorer in newly derived actor, before final TransferPolicy class.
    overlay=patch_once(overlay,'\nclass TransferPolicy(TransferPolicy):','\n'+score+'\nclass TransferPolicy(TransferPolicy):')
    s+='\n\n'+overlay
    compile(s,str(out),'exec')
    c['source']=s.splitlines(keepends=True)
    for c in nb['cells']:
        if c.get('cell_type')=='code':c['execution_count']=None;c['outputs']=[]
    out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
    out.with_suffix('.build.json').write_text(json.dumps({'notebook_sha256':sha(out),'parent_sha256':V73,'enabled':enabled,'overlay_sha256':sha(P/'marginal_overlay.py'),'builder_sha256':sha(P/'build.py')},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--disabled',action='store_true')
    a=p.parse_args();build(a.parent,a.out,not a.disabled)
