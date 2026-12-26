import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
from census import Census
from types import SimpleNamespace
import argparse
pp=argparse.ArgumentParser()
for fld in ['benchmark','repo','fit-index','notebook','reference','out','private-dir']:pp.add_argument('--'+fld,type=Path,required=True)
pp.add_argument('--case',required=True)
q=pp.parse_args();sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest();source=q.benchmark.read_text()
pin='9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee'
BENCH_PIN='9a788de699f9d3a468fd02eab82e7d9c9299b9b2d61bc870f8a379f708cc2970'
assert sha(q.benchmark)==BENCH_PIN
sys.path.insert(0,str(q.benchmark.parent));out=q.private_dir/(q.case+'.json');out.parent.mkdir(parents=True,exist_ok=True)
def insert(txt,key,new):
    assert txt.count(key)==1;return txt.replace(key,key+new)
source=source.replace("CASES=('tr-count01','tr-count04','tr-count05','tr-count07')","CASES=tuple('tr-count%02d'%j for j in range(1,10))")
source=insert(source,'obs,_=env.reset();buffer.clear()',';census=Census(env,names)')
source=insert(source,'for k,v in meter(info).items():meters[k]+=v','\n                census.add(info,terms,meter(info))')
source=insert(source,'report=stats.report(N)','\n    archive_tmp["result"]=census.report()')
st={'__file__':str(q.benchmark),'__name__':'post_action_census','Census':Census,'archive_tmp':{}}
exec(compile(source,str(q.benchmark),'exec'),st);st['main'](SimpleNamespace(case=q.case,arm='v74',repo=q.repo,fit_index=q.fit_index,notebook=q.notebook,pin=pin,out=out))
got=json.loads(out.read_text());ref=json.loads(q.reference.read_text()); assert got['metrics']==ref['metrics'] and got['meters']==ref['meters'] and got['observation_sha256']==ref['observation_sha256'] and got['local_step_receipts']==ref['local_step_receipts']
z=st['archive_tmp']['result'];z.update(case=q.case,notebook_sha256=pin,archive_metrics_identical=True,archive_observation_sha256=got['observation_sha256'],archive_action_sha256=got['metrics']['action_sha256'],archive_reward_sha256=got['metrics']['reward_sha256'])
q.out.parent.mkdir(parents=True,exist_ok=True);q.out.write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
