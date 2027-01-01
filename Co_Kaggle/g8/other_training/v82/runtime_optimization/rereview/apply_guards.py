"""Reproduce the narrow defensive changes from the previous promoted V82."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
raw=a.base.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='ba47ad75981bc155127c601777c15f465b86845be6545ec9b37ea14f1ab809de'
n=json.loads(raw);s=''.join(n['cells'][1]['source'])
def patch(old,new):
 global s
 assert s.count(old)==1,old
 s=s.replace(old,new)
patch('    _v82_thread_limit = _v82_threadpool_limits(limits=1)\nexcept ImportError:\n    pass','    _v82_thread_limit = _v82_threadpool_limits(limits=1)\nexcept Exception:\n    # Optional thread limiting must not block notebook startup.\n    pass')
patch("""if not ok or not np.isfinite(x).all() or np.any(x<0) or np.any(x>upper) or not np.array_equal(A@x,bal):return None
        reduced=cost+pot[u]-pot[v]
        if np.any(reduced[x<upper]<-1.e-7) or np.any(reduced[x>0]>1.e-7):return None""","""if not ok or np.shape(x)!=np.shape(upper) or np.shape(pot)!=(nodes,):return None
        if not np.isfinite(x).all() or not np.isfinite(pot).all() or not np.array_equal(x,np.rint(x)):return None
        if np.any(x<0) or np.any(x>upper) or not np.array_equal(A@x,bal):return None
        reduced=cost+pot[u]-pot[v]
        if not np.isfinite(reduced).all() or np.any(reduced[x<upper]<-1.e-7) or np.any(reduced[x>0]>1.e-7):return None""")
patch("cost[:,-1]=extra;cost=cost.ravel()\n    bal=","cost[:,-1]=extra;cost=cost.ravel()\n    # Malformed evidence must abstain before either solver sees an invalid objective.\n    if not np.isfinite(cost).all():return None\n    bal=")
n['cells'][1]['source']=s.splitlines(keepends=True)
n['cells'][0]['source'].append('Runtime re-review: reject malformed/nonfinite or nonintegral network certificates, abstain on nonfinite occupancy objectives, and handle optional thread-pool setup failures. The previous optimized executable matched 13,613 physical decisions exactly; this narrow guard update passed valid-solve parity and fault-injection tests. No new full physical episode or hosted Kaggle run.\n')
for c in n['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'V82 submitted cell','exec')
assert len(n['cells'])==3 and ''.join(n['cells'][-1]['source']).count('SmartBuildingsInferenceServer(TransferPolicy).run()')==1
data=json.dumps(n,ensure_ascii=False,indent=1).encode();assert len(data)<1_000_000 and not a.out.exists();a.out.write_bytes(data);print(len(data),hashlib.sha256(data).hexdigest())
