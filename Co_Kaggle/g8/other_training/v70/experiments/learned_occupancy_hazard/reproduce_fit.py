"""Optional H1-only fit reproduction on the predecessor fit/cal archive.
Never locates or reads either independent test. Does not overwrite artifacts.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,tempfile,subprocess,sys
W=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def get(p):return json.loads(Path(p).read_text())
a=argparse.ArgumentParser(description=__doc__);a.add_argument('--data',type=Path,required=True);a.add_argument('--prior-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);x=a.parse_args()
assert not x.out.exists()
p=get(W/'provenance.json');public=W/'approved_new_test_manifest.portable.json';assert sha(public)==p['portable_manifest_sha256']
# The exact executed source remains archived. Only its path-sensitive manifest
# hash assertion is adapted, so refit provenance differs; compare weights and
# calibration to recorded H1 rather than claim byte-identical model artifact.
with tempfile.TemporaryDirectory() as d:
 q=Path(d);src=W/'H1-source';f=q/'fit_hazard.py';s=(src/'fit_hazard.py').read_text();target="sha(Path(__file__).with_name('approved_new_test_manifest.json'))==APPROVED_TEST_SHA";assert s.count(target)==1
 f.write_text(s.replace(target,"sha(Path(__file__).with_name('approved_new_test_manifest.json'))=="+repr(p['portable_manifest_sha256'])))
 for k in ('hazard_features.py','protocol.md'):shutil.copy2(src/k,q/k)
 shutil.copy2(public,q/'approved_new_test_manifest.json')
 subprocess.run([sys.executable,str(f),'--data',str(x.data.resolve()),'--prior-dir',str(x.prior_dir.resolve()),'--out',str(x.out.resolve())],check=True)
old=get(W/'H1/model.json');new=get(x.out/'model.json');assert old['fit_plan']==new['fit_plan'] and old['calibration_plan']==new['calibration_plan']
print(json.dumps({'recorded_h1_sha256':sha(W/'H1/model.json'),'reproduced_h1_sha256':sha(x.out/'model.json'),'same_learned_parameters':old['model']==new['model'],'same_calibration':old['calibration']==new['calibration'],'same_matched_metrics':old['calibration_totals']==new['calibration_totals'],'note':'Path-portable reproduction is not a new held-out evaluation. No test read; historical frozen model remains unchanged.'},indent=2))
