import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import json,sys,hashlib
from pathlib import Path
import numpy as np
from predictor import *
D=Path(__file__).resolve().parent
IDX=Path(os.environ.get('V74_FIT_INDEX','/tmp/v72-count-long/development/training_data_index.json'))
def load_cases():
    out=[]
    for reg in json.loads(IDX.read_text())['records']:
        m=reg['scenario'];path=IDX.parent/reg['relative_npz'];assert m['split']=='train' and len(m['climate_group'])>0 and hashlib.sha256(path.read_bytes()).hexdigest()==reg['data_sha256']
        with np.load(path,allow_pickle=False) as f:
            X=f['X'];G=f['global_X'];assert list(f['feature_names'][[0,8,9,17,20,25,26,27,42]])==['measured_K','current_pred_K','idle_pred_K','observed_net_kW','pending_net_kW','previous1_damper_cmd','previous1_valve_cmd','previous1_ahu_run','previous2_water_pressure_cmd'];assert np.array_equal(X[1:-1,:,25:34],X[2:,:,34:43],equal_nan=True)
            a=X[1:-1,:,25:34];T=X[:,:,0].astype(float);z,b,mo=design(X[:-2],G[:-2],a,f['ahu_index']);meas=T[:-2];tar=T[2:];day=f['decision_time'].astype('datetime64[D]');early=np.zeros(len(T),bool)
            for d in np.unique(day):
                pos=np.where((day==d)&(G[:,17]>0))[0]
                if pos.size:early[pos[0]:pos[0]+3]=True
            assert np.all(np.diff(f['decision_time'].astype('datetime64[m]'))==np.timedelta64(5,'m'))
            valid=np.isfinite(z).all(axis=2)&np.isfinite(b)&np.isfinite(tar)
            out.append(dict(id=m['id'],climate=m['climate_group'],Z=z,base=b,T=meas,Y=tar,mode=mo,opening=np.broadcast_to(early[2:,None],meas.shape),on=(a[:,:,2]==1)&(X[:-2,:,27]==0),valid=valid))
    return out
def score(y,p,q=None):
    e=p-y;d=np.abs(e)
    if not len(y):return {'n':0}
    o=dict(n=len(y),mae=float(d.mean()),bias=float(e.mean()),p90=float(np.quantile(d,.90)),p99=float(np.quantile(d,.99)),max=float(d.max()),over_half=int((d>.5).sum()))
    if q is not None:o.update(coverage=float((d<=q).mean()),mean_halfwidth=float(np.mean(q)))
    return o
def fit(rows):
    X=np.concatenate([v['Z'][v['valid']] for v in rows]); y=np.concatenate([(v['Y']-v['base'])[v['valid']] for v in rows]);mu=X.mean(0);sd=np.maximum(X.std(0),.001);mu[0]=0.;sd[0]=1.;X=std(X,mu,sd);k=X.shape[1];pen=np.eye(k)*.0001;pen[0,0]=0.
    w=np.linalg.solve(X.T@X/len(X)+pen,X.T@y/len(X))
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=w.tolist(),features=list(FEATURES))
def evaluate(rows):
    result={};pool=[]
    for cl in sorted(set(r['climate'] for r in rows)):
        src=[r for r in rows if r['climate']!=cl];train=[r for r in src if int(r['id'][-2:])%3];cal=[r for r in src if not int(r['id'][-2:])%3];ev=[r for r in rows if r['climate']==cl];ck=fit(train);w=np.asarray(ck['w']);mu=np.array(ck['mu']);sd=np.array(ck['sd'])
        def preds(r):
            z=std(r['Z'],mu,sd);return np.stack((r['T'],r['base'],r['base']+z@w,stream(z,r['base'],r['T'],w)),-1)
        calerr=[];calmode=[]
        for r in cal:
            p=preds(r);idx=r['valid'];calerr.append(np.abs(r['Y'][idx]-p[:,:,-1][idx]));calmode.append(r['mode'][idx])
        err=np.concatenate(calerr);cm=np.concatenate(calmode);qs=[max(float(np.quantile(err[cm==mode],.90)) if (cm==mode).sum()>=100 else np.inf,float(np.quantile(err,.90))) for mode in range(4)]
        ck.update(qs=qs,train=[v['id'] for v in train],calibration=[v['id'] for v in cal])
        (D/(cl+'.json')).write_text(json.dumps(ck));print(cl,qs,flush=True)
        rec=[]
        for r in ev:
            p=preds(r);idx=r['valid'];q=np.asarray(qs)[r['mode']];rec.append(dict(P=p[idx],y=r['Y'][idx],mode=r['mode'][idx],op=r['opening'][idx],on=r['on'][idx],q=q[idx]))
        for grp,parts in [(cl,rec)]:result[grp]=metrics(parts)
        pool.extend(rec)
    result['all']=metrics(pool);return result
def metrics(rows):
    a={k:np.concatenate([v[k] for v in rows]) for k in rows[0]};p=a['P'];y=a['y'];m=a['mode'];op=a['op'];on=a['on'];out={}
    for s,sel in [('all',np.ones(len(m),bool)),('off',m==0),('airflow',m>0),('heat',m==2),('cool',m==3),('opening15',op),('opening15_heat',op&(m==2)),('new_service',on)]:
        out[s]={k:score(y[sel],p[sel,i],a['q'][sel] if i==3 else None) for i,k in enumerate(['persist','physics_proxy','frozen','adaptive'])}
    return out
if __name__=='__main__':
    result=evaluate(load_cases());(D/'oof.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('DONE')
