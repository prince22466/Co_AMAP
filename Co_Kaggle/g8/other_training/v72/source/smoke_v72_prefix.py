"""One 144-step known-FIT tr04 integration smoke, never acceptance.

Uses the identical final evaluator run_case instrumentation with an explicit
nonacceptance plan and horizon, but does not open either held-out role view.
Models/thresholds are fixed; only implementation defects may be diagnosed.
"""
import argparse
from pathlib import Path
import paired_prefix_eval_v72 as E
import train_v72_final as D
from paired_eval import sha,read,write,ensure
CASE='tr04';STEPS=144

def approved_plan(manifest):
    # Read only the registered FIT role view, not a parent manifest which
    # also contains protected evaluation plans.
    ensure(sha(manifest)==D.T.VIEW_SHA['train'],'unapproved FIT view');m=read(manifest)
    ensure(m['split']=='train' and m['parent_manifest_sha256']==D.PRIMARY_PANEL_SHA and {x['id'] for x in m['plans']}==D.T.TRAIN_IDS and all(x['split']=='train' for x in m['plans']),'not a FIT-only register')
    p=next(x for x in m['plans'] if x['id']==CASE);ensure(p['split']=='train' and p['steps']>=STEPS,'not known FIT smoke');return p

def inputs(a):
    ensure(sha(a.v71)==D.V71_SHA,'wrong e119 version');m=E.check_model_model_sources(a.model,a.features);E.verify_runtime_correction(a,m);b=read(a.v72_build)
    ensure(b['base_v71_sha256']==sha(a.v71) and b['model_sha256']==sha(a.model) and b['notebook_sha256']==sha(a.v72) and b['source_hashes']['features_physical.py']==sha(a.features) and b['source_hashes']['projection.py']==sha(a.projection) and b['training_final_runtime_sha256']==D.sources()['occupancy_model_v72_final.py'] and b['final_runtime_sha256']==E.CORRECTED_RUNTIME_SHA and b['corrected_runtime_receipt_sha256']==E.CORRECTION_RECEIPT_SHA,'smoke build receipt mismatch');return m,{'scope':'known FIT integration smoke only, no evaluation or model selection','case':CASE,'steps':STEPS,'ordinary_fit_view_sha256':sha(a.manifest),'notebook_sha256':{'v71':sha(a.v71),'v72':sha(a.v72)},'model_sha256':sha(a.model),'build_receipt_sha256':sha(a.v72_build),'sources':E.source_hashes(a.features,a.projection,a.deployed_runtime,a.runtime_correction,a.corrected_resource_audit),'smoke_runner_sha256':sha(__file__),'calibration_threshold':m['admission_threshold']}

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);f=sub.add_parser('freeze');r=sub.add_parser('run')
 for q in (f,r):
  for k in ('manifest','v71','v72','v72-build','model','features','projection','deployed-runtime','runtime-correction','corrected-resource-audit'):q.add_argument('--'+k,type=Path,required=True)
  q.add_argument('--out',type=Path,required=True);q.add_argument('--root-approved-smoke',action='store_true')
 r.add_argument('--freeze',type=Path,required=True);r.add_argument('--approved-freeze-sha',required=True);r.add_argument('--repo',type=Path,required=True);r.add_argument('--variant',choices=('v71','v72'),required=True);a=p.parse_args();ensure(a.root_approved_smoke,'smoke approval required');plan=approved_plan(a.manifest);m,z=inputs(a)
 if a.command=='freeze':write(a.out,z);print('smoke freeze',sha(a.out));return
 ensure(sha(a.freeze)==a.approved_freeze_sha and read(a.freeze)==z,'unapproved smoke freeze');a.case=CASE;E.run_case(a,z,plan,m,STEPS,'known FIT integration smoke')
if __name__=='__main__':main()
