"""Optional local-only acquisition of exact research-use ROBOD source blobs.
Do not commit, share or publish raw or derived records. Run only after checking
and accepting source terms for your local research use. This was not executed
while packaging; no simulator, model inference, or evaluation is performed.
"""
import argparse,base64,hashlib,json,urllib.request
from pathlib import Path
from audit_source import ROBOD_BLOBS,audit_robod,hash_blob,sha256
EXPECTED_PANEL='3a296aebbb263459c6c3c134c21b573ae87691a9502cce1550f7a53e96bf7a0e'
a=argparse.ArgumentParser(description=__doc__);a.add_argument('--private-output-root',type=Path,required=True);a.add_argument('--research-use-confirmed',action='store_true');a.add_argument('--local-robod-data-dir',type=Path);x=a.parse_args()
if not x.research_use_confirmed:a.error('First confirm the dataset source terms and authorized private/local research use. Raw redistribution permission is unverified.')
root=x.private_output_root.resolve();assert not root.exists(),'Use a new private directory outside the repository; never overwrite existing source.';root.mkdir(mode=0o700,parents=True)
if x.local_robod_data_dir is None:
 data=root/'Data';data.mkdir(mode=0o700)
 for i,digest in enumerate(ROBOD_BLOBS,1):
  # Git object URL pinned to public original repository, not a mutable branch.
  url=f'https://api.github.com/repos/ideas-lab-nus/robod/git/blobs/{digest}'
  req=urllib.request.Request(url,headers={'Accept':'application/vnd.github+json','User-Agent':'ROBOD-research-provenance-local-only'})
  with urllib.request.urlopen(req,timeout=60) as f:j=json.load(f)
  assert j['sha']==digest and j['encoding']=='base64';b=base64.b64decode(j['content']);assert len(b)==j['size'] and hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==digest
  p=data/f'combined_Room{i}.csv';p.write_bytes(b);p.chmod(0o600)
else:
 data=x.local_robod_data_dir.resolve()
 for i,digest in enumerate(ROBOD_BLOBS,1):assert hash_blob(data/f'combined_Room{i}.csv')==digest
out=root/'derived';out.mkdir(mode=0o700);metadata=audit_robod(data,out)
for p in out.glob('*.csv'):p.chmod(0o600)
assert sha256(out/'robod_all5_count_panel.csv')==EXPECTED_PANEL,'Observed source panel differs from previously registered exact sequence; stop without evaluating.'
print(json.dumps({'source_git_blobs_verified':list(ROBOD_BLOBS),'aligned_private_panel_sha256':EXPECTED_PANEL,'n_rows':metadata['all5']['rows'],'no_inference_no_evaluation':True,'warning':'Raw/source/derived data kept only in the explicitly chosen private local directory; do not commit or publish.'},indent=2))
