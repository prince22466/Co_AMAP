"""Engineering correction audit only; public G/validity/schedule, no labels.
Compare exact original all-supported numerical audit to new guard. Training
source, selected model weights and frozen CAL threshold are unchanged.
"""
import argparse,importlib.util
from pathlib import Path
import audit_v72_final_resources as A
import train_v72_final as D
from occupancy_model_v72_final import FINAL_RESOURCE_LIMITS

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('manifest','transfer-fit-view','collector-lock','data-root','data-lock','original-audit','corrected-runtime','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--approved-runtime-sha256',required=True);a=p.parse_args();D.T.ensure(D.T.sha(a.corrected_runtime)==a.approved_runtime_sha256,'unapproved correction bytes');s=importlib.util.spec_from_file_location('v72_corrected_guard',a.corrected_runtime);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);D.T.ensure(m.FINAL_RESOURCE_LIMITS==FINAL_RESOURCE_LIMITS,'unexpected resource limit change');A.resource_envelope=m.resource_envelope
 D.verify_collector_lock(a.collector_lock);fp,cp=D.plans(a.manifest,a.transfer_fit_view);a.approved_data_lock_sha256=D.T.sha(a.data_lock);lock=D.read_data_lock(a,fp,cp);prior=D.T.read(a.original_audit);D.T.ensure(prior['data_lock_sha256']==D.T.sha(a.data_lock) and prior['supported']==prior['total_steps'],'original audit scope mismatch')
 rows=[A.episode(a.data_root,q,lock['data_pins'][q['id']]) for q in fp+cp];n=sum(x['steps'] for x in rows);supported=sum(x['projected_supported_ticks'] for x in rows);positive=sum(x['public_positive_headcount_ticks'] for x in rows);p_s=sum(x['projected_supported_positive_ticks'] for x in rows);same=supported==n==prior['supported'] and positive==p_s==prior['positive_supported']
 z={'scope':'Deployment-only engineering guard correction; exact frozen FIT/CAL public aggregate shapes only, no labels, model inference, training, calibration, acceptance access or threshold changes.','data_lock_sha256':D.T.sha(a.data_lock),'original_audit_sha256':D.T.sha(a.original_audit),'corrected_runtime_sha256':a.approved_runtime_sha256,'audit_source_sha256':D.T.sha(Path(__file__)),'source_original_audit_code_sha256':D.T.sha(A.__file__),'resource_limits':FINAL_RESOURCE_LIMITS,'total_steps':n,'supported':supported,'positive_steps':positive,'positive_supported':p_s,'identical_all_supported_FIT_CAL_projection':same,'max_estimated_peak_bytes':max(x['estimated_working_bytes']['100'] for x in rows),'max_estimated_work':max(x['estimated_signed_conditioning_work']['100'] for x in rows),'rows':rows};D.T.write(a.out,z);print('corrected projected support',supported,'/',n,'positive',p_s,'/',positive,'identical',same,'sha',D.T.sha(a.out))
if __name__=='__main__':main()
