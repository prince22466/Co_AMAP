"""Prepare immutable research prefix freeze without touching held-out view files.

Only role-view SHA256 strings and known registered identities are accepted.
The real view files are not even parameters to this preparation command.
Existing evaluator load_frozen verifies actual view bytes/roles after root
explicit one-use authorization. No training/calibration/acceptance labels.
"""
import argparse,re
from pathlib import Path
import paired_prefix_eval_v72 as E
import train_v72_final as D
from paired_eval import sha,read,write,ensure

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('v71','v72','v72-build','model','features','projection','deployed-runtime','runtime-correction','corrected-resource-audit','smoke-comparison','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--ordinary-view-sha256',required=True);p.add_argument('--transfer-view-sha256',required=True);p.add_argument('--root-approved-metadata-preparation',action='store_true');a=p.parse_args();ensure(a.root_approved_metadata_preparation,'metadata preparation not approved')
 ensure(all(re.fullmatch('[0-9a-f]{64}',v) for v in (a.ordinary_view_sha256,a.transfer_view_sha256)) and a.ordinary_view_sha256!=a.transfer_view_sha256,'view hashes invalid')
 ensure(sha(a.v71)==D.V71_SHA,'wrong e119 parent');m=E.check_model_model_sources(a.model,a.features);E.verify_runtime_correction(a,m);b=read(a.v72_build)
 ensure(b['base_v71_sha256']==sha(a.v71) and b['model_sha256']==sha(a.model) and b['notebook_sha256']==sha(a.v72) and b['source_hashes']['features_physical.py']==sha(a.features) and b['source_hashes']['projection.py']==sha(a.projection) and b['training_final_runtime_sha256']==D.sources()['occupancy_model_v72_final.py'] and b['final_runtime_sha256']==E.CORRECTED_RUNTIME_SHA and b['corrected_runtime_receipt_sha256']==E.CORRECTION_RECEIPT_SHA,'build provenance mismatch')
 smoke=read(a.smoke_comparison);ensure(sha(a.smoke_comparison)=='347b3c0ac9b324912b316a56ccc8198a50f7c6ab7370d6dce370c5995e84c2c9' and smoke['archive_V71_exact_first_144_action_and_count_labels'] and smoke['actual_paired_room_occupancy_time_hashes_match'],'wrong known FIT smoke comparator')
 z={'format':'v72-paired-prefix-research-freeze-v1','ordinary_view_sha256':a.ordinary_view_sha256,'transfer_view_sha256':a.transfer_view_sha256,'case_ids':sorted(E.ORDINARY_IDS|E.TRANSFER_IDS),'notebook_sha256':{'v71':sha(a.v71),'v72':sha(a.v72)},'model_sha256':sha(a.model),'build_receipt_sha256':sha(a.v72_build),'sources':E.source_hashes(a.features,a.projection,a.deployed_runtime,a.runtime_correction,a.corrected_resource_audit),'selected_primary':m['selected_primary_variant'],'selected_admission':m['selected_admission'],'admission_threshold':m['admission_threshold'],'calibration_summary':m['calibration_admission_summary'],'steps':E.PREFIX_STEPS,'scope':'864-step paired research prefix only; separate ordinary and transfer panels, no 30-day claim or promotion. CAL gate failed and known FIT smoke loss worsened. Model/threshold fixed; no retuning or rerolls.','smoke_comparison_sha256':sha(a.smoke_comparison),'metadata_preparer_sha256':sha(__file__),'prepared_without_opening_or_hashing_role_views':True,'launch_prerequisites':'Root reviews full e119 independent V71 benchmark receipt and approves exact freeze SHA and available serial rollout capacity before any role view read/one-use independent evaluation; no launch authorized by this JSON itself.'}
 write(a.out,z);print('metadata-only research prefix freeze',sha(a.out),flush=True)
if __name__=='__main__':main()
