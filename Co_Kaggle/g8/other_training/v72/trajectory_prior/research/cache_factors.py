"""Lossless frozen original current posterior cache, no label arrays opened."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent.parent.parent
for src in (here/'source',here/'integration',here):sys.path.insert(0,str(src))
from occupancy_model_v72_final_guarded import V72FinalReliabilityInference,guarded_reliability_step
from trajectory_prior.capture_runtime import V72TrajectoryStateFilter
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 root,name,model,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4])
 r=next(r for r in json.load(open(root/'training_data_index.json'))['records'] if r['scenario']['id']==name)
 p0=root/r['relative_npz'];assert r['data_sha256']==sha(p0)
 assert sha(model)=='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
 artifact=json.load(open(model));m=V72FinalReliabilityInference(artifact)
 m.base=V72TrajectoryStateFilter(artifact['base_filter'])
 with np.load(p0,allow_pickle=False) as z:
  X,G,Xv,Gv,raw=z['X'],z['global_X'],z['X_valid'],z['global_valid'],z['raw_schedule'];dt=z['decision_time'];room_names=z['room_names']
 # Pad only for serialization, support at decision t determined solely by current head[t].
 T,R=X.shape[:2];head=G[:,0].copy();K=int(head[np.isfinite(head)].max())+1
 P=np.zeros((T,R,K),np.float64);raw_factor=np.zeros_like(P);factor_valid=np.zeros(T,bool);supported=np.zeros((T,R),bool);room_supported=np.zeros((T,R),bool);mean=np.zeros((T,R));reason={}
 st=time.monotonic()
 for i in range(T):
  e,es,c,N,ok=m.base.features.step(X[i],G[i],Xv[i],Gv[i],raw[i]);v,F,res=guarded_reliability_step(m.base,m.rf,e,es,c,N,ok)
  if F is None:reason[res['reason']]=reason.get(res['reason'],0)+1;continue
  p=v['posterior'];assert p.shape==(R,int(round(N))+1) and np.isfinite(p).all() and np.allclose(p.sum(1),1)
  P[i,:,:p.shape[1]]=p;mean[i]=v['count_now'];supported[i]=True;room_supported[i]=es
  frame=m.base._trajectory_raw_frame
  if frame is not None:
   q,a=frame
   if a is not None and q.shape==a.shape==p.shape and np.array_equal(q,p):
    raw_factor[i,:,:a.shape[1]]=a;factor_valid[i]=True
 out.mkdir(parents=True,exist_ok=True)
 if (out/(name+'.npz')).exists() or (out/(name+'.json')).exists():raise ValueError('Refuse to replace an existing cache')
 np.savez_compressed(out/(name+'.npz'),p=P,raw_factor=raw_factor,factor_valid=factor_valid,supported=supported,room_supported=room_supported,head=head,decision_time=dt,room_names=room_names,expected_count=mean,source_data_sha=np.asarray(r['data_sha256']),model_sha=np.asarray(sha(model)))
 receipt={'scenario':r['scenario'],'data_sha256':r['data_sha256'],'cache_sha256':sha(out/(name+'.npz')),'model_sha256':sha(model),'code_sha256':sha(__file__),'factor_valid_ticks':int(factor_valid.sum()),'support':int(supported.sum()),'room_ticks':T*R,'reason':reason,'elapsed_s':time.monotonic()-st,'scope':'causal frozen original posterior and verified preconditioning factors captured read-only; padded serialization, no label arrays opened; restrict both to head[t]+1; absent factor forces no tilt'}
 (out/(name+'.json')).write_text(json.dumps(receipt,indent=2)+'\n');print(name,'cached',round(receipt['elapsed_s'],1),flush=True)
if __name__=='__main__':main()
