"""Append audited lossless runtime optimizations to exact V82 package."""
from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--base',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--parts',nargs='+',required=True)
a=p.parse_args();R=Path(__file__).parent.resolve()
base=a.base or R.parent/'long_research/promotion_v82/submission-nb - Version 82.ipynb'
raw=base.read_bytes();assert hashlib.sha256(raw).hexdigest()=='e0cbfc1e7e7f74a551a0820e1da9decd113016c19f769b7ee30c25ba682a073d'
n=json.loads(raw);s=''.join(n['cells'][1]['source'])
if 'threads' in a.parts:
    prefix='''# Local workloads consist of many small numeric operations. Avoid nested worker pools.
import os as _v82_runtime_os
for _v82_thread_var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    _v82_runtime_os.environ[_v82_thread_var] = '1'
'''
    s=prefix+s
    s+='''
# Also constrain libraries imported earlier by the hosted notebook.
try:
    from threadpoolctl import threadpool_limits as _v82_threadpool_limits
    _v82_thread_limit = _v82_threadpool_limits(limits=1)
except Exception:
    # Optional thread limiting must not block notebook startup.
    pass
'''
if 'flow' in a.parts or 'network' in a.parts:
    if 'network' in a.parts:
        s+='\ntry:\n    exec(compile('+repr((R/'mincost.py').read_text())+', "V82 optional network solver", "exec"), globals())\nexcept Exception:\n    network_ssap=None\n'
        s+='\n'+(R/'network_gate.py').read_text()
    s+='\n'+(R/('fast_flow_network.py' if 'network' in a.parts else 'fast_flow.py')).read_text()+'\nfrom _g8v81_adaptive_flow_occupancy import FlowOccupancy as _v82_flow\n_v82_flow._solve = fast_solve\n'
if 'rank' in a.parts:
    s+='\n'+(R/'fast_rank.py').read_text()+'\nV81Experience.rank_delta = fast_rank\n'
if 'tree' in a.parts:
    s+='\n'+(R/'fast_tree.py').read_text()
if 'copy' in a.parts:
    s+='\n'+(R/'fast_copy.py').read_text()
if 'raw' in a.parts:
    s+='\n'+(R/'raw_only.py').read_text()
if 'cond' in a.parts:
    s+='\n'+(R/'fast_cond.py').read_text()+'\nfrom _g8v81_adaptive_pulse_filter import PulseFilter as _v82_pulse\n_v82_pulse.cond = fast_cond\n'
compile(s,'V82 runtime','exec');n['cells'][1]['source']=s.splitlines(keepends=True)
n['cells'][0]['source'].append('Runtime experiment: '+', '.join(a.parts)+'; not promoted pending verification.\n')
data=json.dumps(n,ensure_ascii=False,indent=1).encode();assert len(data)<1_000_000 and not a.out.exists();a.out.write_bytes(data);print(len(data),hashlib.sha256(data).hexdigest())
