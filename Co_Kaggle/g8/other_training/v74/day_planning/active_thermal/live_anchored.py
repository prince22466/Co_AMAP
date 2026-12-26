"""Known FIT actual notebook gateway shadow + identical-state two-step actuator forks."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,json,random,hashlib,copy
from pathlib import Path
import numpy as np
from evaluate import D,IDX,score
from predictor import design,std
def run(cid,steps):
    repo=Path(os.environ.get('V74_REPO','/tmp/v72-adaptive-sim/repo'));data=repo/'Co_Kaggle/g8/competition_material/Data'
    nb=Path(os.environ.get('V74_REFERENCE_NB','/tmp/v74-partial/hurdle/partial.ipynb'));pin='fc9c3764d29e400d46b7c1b93d84b92e0323c19497baf16eab2b4bd9efb90fe9'
    sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(nb)==pin
    meta=next(r['scenario'] for r in json.loads(IDX.read_text())['records'] if r['scenario']['id']==cid)
    assert meta['split']=='train' and sha(meta['config_path'])==meta['config_sha256']
    ref=json.loads((Path(os.environ.get('V74_REFERENCE_RECEIPTS',str(nb.parent)))/(cid+'.json')).read_text());assert ref['notebook_sha256']==pin
    ck=json.loads((D/('anchored-'+meta['climate_group']+'.json')).read_text());assert cid not in ck['train']+ck['calibration']
    mu=np.array(ck['mu']);sd=np.array(ck['sd']);w0=np.array(ck['w']);n=meta['num_rooms'];k=len(w0)
    W=np.zeros((n,len(w0)));P=np.tile(np.eye(k)[None,:,:]/65.,(n,1,1))
    sys.path[:0]=[str(data),str(repo)]
    if meta['generator_module_dir']:sys.path.insert(0,meta['generator_module_dir'])
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    def actual_command_hash(action):
        return hashlib.sha256(action['continuous_action'].astype('<f4',copy=False).tobytes()+action['discrete_action'].astype('<i4',copy=False).tobytes()).hexdigest()
    cls=sim.load_controller(74,path=nb);ns=cls.get_action.__globals__;old=ns['features_from_actor'];dc={}
    def capture(*args,**kwargs):
        X,G=old(*args,**kwargs);dc['who']=args[0];dc['X']=X;dc['G']=G;return X,G
    ns['features_from_actor']=capture
    random.seed(meta['seed']);np.random.seed(meta['seed'])
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(meta['config_path']);env.metrics_path=None
        try:
            bm=create_building_meta_data(env,Path(meta['building_metadata_dir']));spec=env.action_spec();policy=cls(bm,spec);b=policy.baseline
            zones=[z for u in b.ahus for z in u['zones']];ahu=np.concatenate([np.full(len(u['zones']),i,int) for i,u in enumerate(b.ahus)]);assert len(zones)==n
            def decode(obs):
                return np.array([b._value(obs,z['temperature'])*b.zone_std+b.zone_mean for z in zones])
            def action(a):
                return np.asarray(ns['previous_commands'](b,[(a['continuous_action'],a['discrete_action'])],1)).T
            def fork(a,nxta):
                # Linux copy-on-write copies simulator and all RNG state; parent is never mutated.
                rd,wr=os.pipe();pid=os.fork()
                if pid==0:
                    try:
                        os.close(rd);o1=env.step(a)[0];o2=env.step(nxta)[0];ts=np.stack([decode(o1),decode(o2)]).astype('<f8');data=ts.tobytes();assert os.write(wr,data)==len(data);os._exit(0)
                    except BaseException:os._exit(1)
                os.close(wr);buf=os.read(rd,65536);os.close(rd);_,st=os.waitpid(pid,0);assert st==0 and len(buf)==16*n
                return np.frombuffer(buf,dtype='<f8').reshape(2,n)
            def predict(X,G,a):
                Z,base,mode=design(X[None],G[None],action(a)[None],ahu);anchorZ,_,_=design(X[None],G[None],X[None,: ,25:34],ahu);z=std(anchorZ[0],mu,sd);base=base[0];p=base+(z*W).sum(1);return z,base,p,mode[0]
            obs,_=env.reset();past={};obs_n=0;rows=[];branches=[];open_age=999;opened=False;date=None;branch_day={};verify={};checked=0
            for t in range(steps):
                clock=env.building.current_timestamp;T=decode(obs);head=b._value(obs,b.fields['num_occupants'])
                if t in verify:
                    assert np.max(np.abs(T-verify.pop(t)))<1.e-7;checked+=1
                if date!=clock.date():date=clock.date();opened=False;open_age=999
                if head>0 and not opened:open_age=0;opened=True
                if t-2 in past:
                    st=past.pop(t-2);valid=np.isfinite(st['z']).all(axis=1)&np.isfinite(T)&np.isfinite(st['base']);r=np.where(valid)[0];z=st['z'][r];pq=(P[r]@z[:,:,None]).squeeze(-1);den=.9988+(z*pq).sum(1);err=T[r]-st['base'][r]-(z*W[r]).sum(1);W[r]+=np.clip(err,-2.,2.)[:,None]*pq/den[:,None];P[r]=(P[r]-pq[:,:,None]*pq[:,None,:]/den[:,None,None])/.9988
                    rows.append((T[r],st['native'][r],st['base'][r],st['p'][r],st['m'][r],np.full(len(r),open_age<3)))
                dc.clear();a=sim.validate_action(policy.get_action(obs),spec);h=actual_command_hash(a);assert h==ref['local_step_receipts'][t]['action']
                if 'who' in dc and dc['who'] is policy.actor:
                    X=dc['X'];G=dc['G'];act=policy.actor;z,base,p,mode=predict(X,G,a)
                    ic,air=act.response.pending;nat=(X[:,9]+X[:,5]*ic)/(1+X[:,5]*air)
                    assert np.max(np.abs(T-X[:,0]))<5e-5
                    past[t]=dict(z=z,base=base,p=p,m=mode,native=nat)
                    # Only public conditions and issued command for selecting branches.
                    phase='occupied' if open_age<12 else 'pre'
                    if np.isfinite(z).all() and ((G[3]>.5 and G[2]<.5) or (head>0 and open_age<12) or (not opened and G[2]>.5)) and (t%2==0) and branch_day.get((date,phase),0)<4 and t<steps-2:
                        rr=np.where((mode==2)|(mode==3))[0]
                        if len(rr):
                            alt={k:v.copy() for k,v in a.items()};typ='reheat' if (mode==2).any() else 'cool'
                            if typ=='reheat':
                                best=max(np.where(mode==2)[0],key=lambda j:float(a['continuous_action'][zones[j]['valve']]))
                                v=zones[best]['valve'];alt['continuous_action'][v]=.75*(float(a['continuous_action'][v])+1.)-1.
                                targets=np.array([best])
                            else:
                                best=int(rr[0]);i=ahu[best];v=b.ahus[i]['supply'];o=float(a['continuous_action'][v]);alt['continuous_action'][v]=np.clip(o+(0.10 if o<.9 else -.1),-1,1);targets=np.where(ahu==i)[0]
                            za,ba,pa,ma=predict(X,G,alt);sim.validate_action(alt,spec)
                            fac=fork(a,a);inter=fork(alt,a);assert np.array_equal(fac[0],inter[0])
                            verify[t+2]=fac[1];branch_day[(date,phase)]=branch_day.get((date,phase),0)+1
                            ii=targets;dy=(inter[1]-fac[1])[ii];dif_base=(ba-base)[ii];dif_est=(pa-p)[ii]
                            assert np.allclose(dif_est,dif_base,atol=1.e-10)
                            branches.append(dict(kind=typ,dy=dy,dp=dif_est,db=dif_base))
                newobs=env.step(a)[0];obs_n+=1;obs=newobs;open_age+=1
                if t and t%288==0:print('step',t,'pairs',len(branches),flush=True)
            out=dict(case=cid,nb_sha256=pin,steps=steps,source_hash_match=obs_n,confirmed_future_fork_matches=checked,forecasts={},paired={})
            y,na,ba,p,mo,op=map(np.concatenate,zip(*rows))
            for s,sel in [('all',np.ones(len(y),bool)),('heat',mo==2),('cool',mo==3),('opening15',op),('opening15_heat',op&(mo==2))]:
                out['forecasts'][s]={k:score(y[sel],v[sel]) for k,v in [('issued_native',na),('physics_proxy',ba),('adaptive',p)]}
            for kind in ['reheat','cool']:
                br=[v for v in branches if v['kind']==kind]
                if not br:continue
                dx=np.concatenate([v['dy'] for v in br]);base=np.concatenate([v['db'] for v in br]);pred=np.concatenate([v['dp'] for v in br]);idx=np.abs(dx)>.01
                out['paired'][kind]=dict(pairs=len(br),n=len(dx),actual_abs_mean=float(np.abs(dx).mean()),actual_abs_gt_0p01=int(idx.sum()),physics=score(dx,base),adaptive=score(dx,pred),sign_physics=float(np.mean(np.sign(dx[idx])==np.sign(base[idx]))) if idx.any() else None,sign_adaptive=float(np.mean(np.sign(dx[idx])==np.sign(pred[idx]))) if idx.any() else None)
            (D/(cid+'-anchored-live.json')).write_text(json.dumps(out,indent=2,allow_nan=False))
        finally:env.close()
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
