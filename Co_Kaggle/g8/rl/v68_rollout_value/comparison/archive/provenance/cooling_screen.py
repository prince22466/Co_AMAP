"""One step counterfactuals on the stock V68 gateway. Offline diagnostics only.
Fork *inside* the existing MPC before chosen action is applied or reported. This
copies the exact preceding AHUs, simulator, policy state and both simulator RNGs.
Child trajectories resume unmodified V68 on every subsequent tick.
"""
import argparse, os, sys, json, random, struct, hashlib, traceback, time, signal
from pathlib import Path
from unittest.mock import patch
import numpy as np
work=Path('/tmp/g8-v68-study'); repo=work/'repo'; sys.path.insert(0,str(repo))
from Co_Kaggle.g8.rl.common.simulator import load_controller, validate_action, default_data_root, weighted_losses
def sig(action):return hashlib.sha256(b''.join(np.asarray(action[k]).tobytes() for k in ('continuous_action','discrete_action'))).hexdigest()
def digestobs(o):
    if isinstance(o,dict): return b''.join(k.encode()+digestobs(o[k]) for k in sorted(o))
    a=np.asarray(o);return a.dtype.str.encode()+repr(a.shape).encode()+a.tobytes()
def action_tuple(d,i):return b''.join(np.asarray(d[k][i]).tobytes() for k in ('run0','sat0','recirc0','peak0','dampers','valve0'))
def sv(x):return float(x) if np.isfinite(x) else None
class Runner:
    def __init__(self,a):
        self.a=a;self.children=[];self.pending={};self.selected=[];self.scanned=0;self.distinct=0
        self.raw=[];self.branch=None;self.tick=-1;self.last=-1000
    def hook(self,d):
        idx=int(d['best_idx'])
        if self.branch or self.tick<self.a.warm or self.tick-self.last<self.a.spacing or len(self.selected)>=self.a.snapshots or d['forecast_risk']:return idx
        self.scanned+=1
        ranked=sorted((int(i) for i in np.flatnonzero(np.isfinite(d['costs'])) if i!=idx),key=lambda i:(d['costs'][i],i))
        ranked=[i for i in ranked if action_tuple(d,i)!=action_tuple(d,idx)]
        # Predeclared: only actual V68 normal MPC cooling decisions. This is
        # not a new action grid and does not tune on any counterfactual labels.
        if float(np.min(d['demand']))>=-.02:return idx
        ranked=[i for i in ranked if d['labels'][i].startswith('sat_') and abs(d['sat0'][i]-d['sat0'][idx])>1e-6]
        if not ranked:return idx
        rank_key=lambda i:(abs(d['sat0'][i]-d['sat0'][idx]),d['costs'][i],i)
        down=sorted((i for i in ranked if d['sat0'][i]<d['sat0'][idx]),key=rank_key)
        up=sorted((i for i in ranked if d['sat0'][i]>d['sat0'][idx]),key=rank_key)
        ranked=(down or up) if len(self.selected)%2==0 else (up or down)
        self.distinct+=1
        actor=d['self']; self.last=self.tick; ahu=int(actor._cur_ahu_idx)
        # Compare the nearest competing candidate (counterfactual; not a new policy).
        alt=ranked[0]
        def feat(j):
            return [float(d['sat0'][j]),float(d['recirc0'][j]),float(d['peak0'][j]),float(np.sum(d['air0'][j])),float(np.sum(d['valve0'][j])),float(np.max(d['valve0'][j])),int(d['run0'][j]),float(np.mean(d['dampers'][j])),float(d['costs'][j])]
        ctx=[float(d['outside']),float(d['returning']),float(np.min(d['current'])-d['real_low']),float(d['real_high']-np.max(d['current'])),float(np.mean(d['idle']-d['current'])),float(actor.ctx_hod),sv(actor.ctx_tank),int(actor.ctx_now),int(actor.ctx_soon),sv(actor.ctx_people)]
        rec=dict(tick=self.tick,ahu=ahu,n_finite=int(np.isfinite(d['costs']).sum()),idx=idx,alt=alt,inc_label=d['labels'][idx],alt_label=d['labels'][alt],base=feat(idx),alternative=feat(alt),context=ctx)
        rec['mixed_load']=bool(np.max(d['demand'])>.02);rec['cool_demand']=float(-np.min(d['demand']));rec['heat_demand']=float(np.max(d['demand']));rec['supplies_available']=[float(d['sat0'][i]) for i in sorted(up+down)];self.selected.append(rec)
        # Preserve Python RNG explicitly: os.fork normally reseeds module random.
        from numba import _helperlib
        state=random.getstate();nstate=np.random.get_state()
        # Official convection uses a separate jitted MT19937 stream which Numba
        # deliberately reseeds in a fork child. Restore its exact cursor + keys.
        getptr=(_helperlib.rnd_get_np_state_ptr,_helperlib.rnd_get_py_state_ptr)
        kernels=[_helperlib.rnd_get_state(f()) for f in getptr]
        for kind,j in [('same',idx),('alt',alt)]:
            p=os.fork()
            if p==0:
                random.setstate(state);np.random.set_state(nstate)
                for f,k in zip(getptr,kernels):_helperlib.rnd_set_state(f(),k)
                self.branch=(self.tick,kind);self.raw=[];self.children=[]
                return j
            # Limit memory/CPU use: wait for each counterfactual before continuing the real environment.
            pid,status=os.waitpid(p,0)
            assert os.waitstatus_to_exitcode(status)==0,(pid,status)
        return idx
    def report(self,env,obs,action,tick):
        ob,rew,done,trunc,_=env.step(action)
        assert not(done or trunc)
        info,r=env.get_reward_info_and_response()
        v=weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
        parts=[v[k] for k in ('energy','carbon','comfort')]
        assert np.isclose(-float(rew),sum(parts),rtol=1e-7,atol=1e-8)
        occ=hashlib.sha256(); cold=hot=0
        for z,room in sorted(info.zone_reward_infos.items()):
            o=room.average_occupancy; occ.update(z.encode()+struct.pack('!d',o))
            if o>0: cold+=room.zone_air_temperature<room.heating_setpoint_temperature;hot+=room.zone_air_temperature>room.cooling_setpoint_temperature
        self.raw.append((sig(action),hashlib.sha256(digestobs(ob)).hexdigest(),occ.hexdigest(),parts,cold,hot))
        return ob
    def run(self):
        a=self.a;root=default_data_root();sys.path.insert(0,str(root));os.chdir(root)
        from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
        from contextlib import nullcontext
        nb=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
        orig=Path.read_text; doc=json.loads(nb.read_text()); code=[c for c in doc['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source'])][0]
        s=''.join(code['source']);needle='        label = labels[best_idx]\n'; assert s.count(needle)==1
        code['source']=s.replace(needle,'        best_idx = self._pilot_hook(locals())\n'+needle).splitlines(keepends=True)
        def read(p,*args,**kwargs):return json.dumps(doc) if p==nb else orig(p,*args,**kwargs)
        with patch.object(Path,'read_text',read):
            controller=load_controller(68,path=nb)
        cfg=root/'smart_buildings/training_scenarios'/a.case/'config.gin'
        import re
        def startread(p,*args,**kwargs):
            s=orig(p,*args,**kwargs)
            if p==cfg:
                s,n=re.subn(r"(?m)^start_timestamp = '[^']+'",f"start_timestamp = '{a.start}'",s);assert n==1
            return s
        random.seed(a.seed);np.random.seed(a.seed)
        # Parse a diagnostic copy, not a monkeypatch of Path.read_text; gin reads via open().
        cfgtext=startread(cfg)
        cfgtext,n=re.subn(r'(?m)^StochasticConvectionSimulator.seed = [0-9]+$',f'StochasticConvectionSimulator.seed = {a.seed+1}',cfgtext)
        assert n==1 and 'randomized_occupancy/RandomizedArrivalDepartureOccupancy:' in cfgtext
        cfgtext += f'\nrandomized_occupancy/RandomizedArrivalDepartureOccupancy.seed = {a.seed}\n'
        cfgcopy=a.dir/'case.gin';cfgcopy.write_text(cfgtext)
        with nullcontext():
            env=load_hybrid_environment(cfgcopy);env.metrics_path=None;env._occupancy_normalization_constant=125.
            spec=env.action_spec(); meta=create_building_meta_data(env,cfg.parent)
            policy=controller(meta,spec);policy.actor._pilot_hook=self.hook
            original=load_controller(68,path=nb)(meta,spec)
            ob,_=env.reset()
            actual_start=env.building.current_timestamp.isoformat()
            assert env.building.current_timestamp.strftime('%Y-%m-%d %H:%M')==a.start,(actual_start,a.start)
            for tick in range(a.steps+a.horizon):
                self.tick=tick
                if tick>=a.steps and not self.branch:self.last=tick # forbid interventions during follow-through
                action=validate_action(policy.get_action(ob),spec)
                if self.branch is None:
                    assert sig(action)==sig(validate_action(original.get_action(ob),spec)), ('instrumentation altered stock action',tick)
                ob=self.report(env,ob,action,tick)
                if self.branch and tick+1==self.branch[0]+a.horizon:
                    path=a.dir/f'{self.branch[0]}-{self.branch[1]}.json'
                    path.write_text(json.dumps(self.raw,allow_nan=False));os._exit(0)
            for pid in self.children:
                _,st=os.waitpid(pid,0)
                assert os.waitstatus_to_exitcode(st)==0,(pid,st)
            env.close()
        pairs=[]
        for rec in self.selected:
            t=rec['tick'];base=self.raw[t:t+a.horizon]
            same=json.loads((a.dir/f'{t}-same.json').read_text());alt=json.loads((a.dir/f'{t}-alt.json').read_text());
            (a.dir/f'{t}-parent.json').write_text(json.dumps(base));
            assert json.loads(json.dumps(base))==same,('counterfactual fork parity failed',t)
            assert all(x[2]==y[2] for x,y in zip(base,alt)),('unpaired occupancy',t)
            if base[0][0]==alt[0][0]:continue
            def summary(rows):
                return np.sum([r[3]+[r[4],r[5]] for r in rows],axis=0)
            result=dict(rec,**{f'baseline_{h}':summary(base[:h]).tolist() for h in sorted({10,min(48,a.horizon),a.horizon})},**{f'delta_{h}':(summary(alt[:h])-summary(base[:h])).tolist() for h in sorted({10,min(48,a.horizon),a.horizon})})
            pairs.append(result)
        output=dict(case=a.case,start=a.start,actual_start=actual_start,seed=a.seed,steps=a.steps,followthrough=a.horizon,stock_controller_matched=len(self.raw),clone_checks=len(self.selected),columns=['energy','carbon','discomfort','cold_room_steps','hot_room_steps'],feature_columns=['SAT','recirc','peak','total_air','sum_valve','max_valve','run','damper_mean','proxy_cost'],context_columns=['outside','return','cold_margin','hot_margin','mean_drift','hour','tank','now','soon','people'],candidate_scans=self.scanned,pairs=pairs,notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())
        (a.dir/'results.json').write_text(json.dumps(output,indent=2,allow_nan=False))
        print('finished',a.case,'pairs',len(pairs),'fork controls',len(self.selected),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--start',default='2023-02-07 06:00');p.add_argument('--seed',type=int,default=184271);p.add_argument('--steps',type=int,default=64);p.add_argument('--warm',type=int,default=4);p.add_argument('--spacing',type=int,default=12);p.add_argument('--horizon',type=int,default=48);p.add_argument('--snapshots',type=int,default=4);p.add_argument('--dir',required=True,type=Path)
    a=p.parse_args(); assert a.horizon>=10;a.dir=a.dir.resolve();a.dir.mkdir(parents=True,exist_ok=True)
    r=Runner(a)
    try:r.run()
    except BaseException:
        if r.branch:traceback.print_exc();os._exit(2)
        raise
