"""Metadata-only preparation for root-approved paired evaluation after model freeze.
Never run independent merely because a file was created: the runner requires
the exact post-review SHA plus artifact-qualified flag and candidate hash.
"""
from pathlib import Path
import argparse,hashlib,json
from importlib.metadata import version

PARENT_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
HERE=Path(__file__).resolve().parent

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path);p.add_argument('--view',required=True,type=Path)
    p.add_argument('--approved-view-sha',required=True);p.add_argument('--case-id',action='append',required=True)
    p.add_argument('--v71',required=True,type=Path);p.add_argument('--learned',required=True,type=Path)
    p.add_argument('--approved-learned-sha',required=True);p.add_argument('--qualified-artifact',required=True,type=Path)
    p.add_argument('--qualified-artifact-sha',required=True);p.add_argument('--physical-helper',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    assert sha(a.view)==a.approved_view_sha and sha(a.v71)==PARENT_SHA and sha(a.learned)==a.approved_learned_sha
    assert sha(a.qualified_artifact)==a.qualified_artifact_sha
    artifact=json.loads(a.qualified_artifact.read_bytes())
    # No exploratory artifact / missing calibrated utility model can authorize
    # control. Model owner and root must explicitly freeze qualified artifact.
    assert artifact.get('qualified_for_control') is True
    v=json.loads(a.view.read_bytes());ids=a.case_id
    assert len(set(ids))==len(ids)
    plans=[next(p for p in v['plans'] if p['id']==i) for i in ids]
    assert len({p['split'] for p in plans})==1
    D=a.repo/'Co_Kaggle/g8/competition_material/Data'
    for plan in plans:
        assert Path(plan['data_root']).resolve()==D.resolve()
        for path,h in plan['input_hashes'].items():assert sha(path)==h
    core={str(p.relative_to(D)):sha(p) for p in sorted((D/'smart_buildings').rglob('*.py'))}
    helper_paths=('Co_Kaggle/g8/rl/common/simulator.py','Co_Kaggle/g8/rl/p24/energy_meter.py',
                  'Co_Kaggle/g8/rl/p24/research/shared_plant/inventory.py')
    lock=dict(format='v71-tank-learned-paired-v1',qualified_for_closed_loop=True,
              qualified_artifact_sha256=a.qualified_artifact_sha,arm_hashes={'v71':PARENT_SHA,'learned':a.approved_learned_sha},
              view_path=str(a.view.resolve()),view_sha256=a.approved_view_sha,parent_manifest_lock=v['parent_manifest_lock'],
              split=plans[0]['split'],case_ids=ids,horizons={p['id']:p['steps'] for p in plans},
              source_hashes={'paired_tank_eval.py':sha(HERE/'paired_tank_eval.py'),'compare_tank_pairs.py':sha(HERE/'compare_tank_pairs.py'),
                'tank_physical_capture.py':sha(a.physical_helper)},
              simulator_source_tree_sha256=hashlib.sha256(json.dumps(core,sort_keys=True).encode()).hexdigest(),
              historical_helper_hashes={rel:sha(a.repo/rel) for rel in helper_paths},
              versions={k:version(k) for k in ('numpy','numba','pandas','gin-config','gymnasium','protobuf','holidays','scipy')},
              gate='Predeclared exact each case no penalty/strict all room + every opening regression/zero storage or cumulative risk failure, physical terminal depletion adjusted heat not higher; aggregate weighted E/C/loss and adjusted physical heat strictly lower with actual learned retention action. Research prefixes only, no promotion or algorithm tuning after independent.')
    with a.out.open('x') as f:f.write(json.dumps(lock,indent=2,sort_keys=True)+'\n')
    print(sha(a.out))

if __name__=='__main__':main()
