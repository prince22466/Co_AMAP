"""Re-register exact FIT assets at a new path; metadata only, never runs simulation.

Historical sources/locks remain untouched. Relocation changes only roots in
data paths and exact FIT manifest pins in isolated source copies. No CAL or
acceptance artifact is supplied. Inspect resulting hashes before any launch.
"""
from __future__ import annotations
import argparse,hashlib,json,shutil,subprocess,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ASSET_ARCHIVE_SHA='8d0cee75be7c42bbd12cbd7db4e2b48e15e87c9668eac5d844c353fa3b0dc1c7'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def ensure(ok,why):
    if not ok:raise ValueError(why)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--repo',type=Path,required=True);a.add_argument('--parent',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a=a.parse_args()
    repo=a.repo.resolve();parent=a.parent.resolve();out=a.out.resolve();protocol=load(HERE/'locks/fit-protocol.json');old=load(HERE/'locks/fit-run-lock.json')
    ensure(sha(parent)==protocol['parent_sha256'],'wrong exact V71 parent')
    ensure(sha(HERE/'v73-template.ipynb')==protocol['template_sha256'],'changed zero-head template')
    ensure(sha(HERE/'checkpoints/zero.json')==protocol['zero_checkpoint_sha256'],'changed zero checkpoint')
    ensure(sha(HERE/'locks/fit-run-lock.json')==protocol['fit_run_lock_sha256'],'changed historical lock')
    ensure(sha(HERE/'data/fit-assets.tar.gz')==ASSET_ARCHIVE_SHA,'changed asset archive')
    for n,h in protocol['source_sha256'].items():ensure(sha(HERE/n)==h,'changed historical source '+n)
    out.mkdir(parents=True,exist_ok=False);assets=out/'fit-assets';assets.mkdir()
    with tarfile.open(HERE/'data/fit-assets.tar.gz','r:gz') as f:f.extractall(assets,filter='data')
    mapping=load(HERE/'results/portable-digest-map.json')
    view=load(assets/'train-view.json');ensure(sha(assets/'train-view.json')==mapping['fit-data/train-view.json']['portable_sha256'] and mapping['fit-data/train-view.json']['historical_sha256']==protocol['train_view_sha256'],'wrong FIT-only manifest')
    ensure(view['split']=='train' and sorted(p['id'] for p in view['plans'])==sorted(protocol['long_fit_cases']),'mixed FIT role')
    # Only the two documented alias roots are materialized. Any other path
    # fails closed rather than discovering or touching a new source.
    def replace_paths(s):
        return s.replace('repository/Co_Kaggle/g8/competition_material/Data',(repo/'Co_Kaggle/g8/competition_material/Data').as_posix()).replace('fit-assets/',assets.as_posix()+'/')
    def rel(x):
        if isinstance(x,str):return replace_paths(x) if x!='fit-assets/modules' else (assets/'modules').as_posix()
        if isinstance(x,list):return [rel(v) for v in x]
        if isinstance(x,dict):return {rel(k):rel(v) for k,v in x.items()}
        return x
    # Validate all archived bytes BEFORE writing any substitutions. Public
    # weather remains in caller's authorized repository; exact hash enforced.
    for p in view['plans']:
        for alias,expected in p['input_hashes'].items():
            f=Path(replace_paths(alias))
            if alias.startswith('fit-assets/'):
                q=mapping['fit-data/'+alias.removeprefix('fit-assets/')]
                ensure(q['historical_sha256']==expected and sha(f)==q['portable_sha256'],'asset hash mismatch '+alias)
            else:
                ensure(alias.startswith('repository/Co_Kaggle/g8/competition_material/Data/') and sha(f)==expected,'public weather hash mismatch '+alias)
    for p in assets.rglob('*'):
        if p.suffix in ('.gin','.yaml'):
            b=p.read_text();p.write_text(replace_paths(b))
    view=rel(view)
    for p in view['plans']:
        p['input_hashes']={k:sha(k) for k in p['input_hashes']}
        p['input_sha256']=dict(p['input_hashes']);p['config_sha256']=sha(p['config_path'])
    old_view_lock=view.pop('view_lock_sha256');view['view_lock_sha256']=canonical(view)
    target=out/'train-view.json';write(target,view);view_sha=sha(target);new_lock=view['view_lock_sha256']
    # Preserve exact historical source files; only copy and replace the
    # expected path-dependent FIT digest/lock strings, never scoring or gates.
    for n in protocol['source_sha256']:
        b=(HERE/n).read_text()
        if n=='v73_eval.py':
            ensure(b.count(old['view_sha256'])==1 and b.count(old_view_lock)==1,'unexpected evaluator pin structure')
            b=b.replace(old['view_sha256'],view_sha).replace(old_view_lock,new_lock)
        if n=='v73_train.py':
            ensure(b.count(old['view_sha256'])==1,'unexpected trainer pin structure')
            b=b.replace(old['view_sha256'],view_sha)
        (out/n).write_text(b)
    shutil.copyfile(HERE/'v73-template.ipynb',out/'v73-template.ipynb');shutil.copyfile(HERE/'checkpoints/zero.json',out/'zero.json');shutil.copyfile(HERE/'v73_continue_guard.py',out/'v73_continue_guard.py')
    # Metadata functions only; no V73Evaluator instance, no simulator import.
    sys.path.insert(0,str(out))
    import v73_eval as E
    import v73_train as T
    E.create_run_lock(target,view_sha,'train',parent,out/'v73-template.ipynb',out/'fit-run-lock.json',max_steps=1152,explicit_metadata_authorization=True)
    T.make_protocol(target,out/'fit-run-lock.json',out/'v73-template.ipynb',out/'zero.json',out/'fit-protocol.json')
    pnew=load(out/'fit-protocol.json')
    for k in protocol:
        if k not in ('source_sha256','train_view_sha256','fit_run_lock_sha256'):ensure(protocol[k]==pnew[k],'non-path protocol difference '+k)
    receipt={'scope':'metadata-only mechanical FIT relocation; no label queries, no simulation, no launch authorization','historical_train_view_sha256':protocol['train_view_sha256'],'historical_run_lock_sha256':protocol['fit_run_lock_sha256'],'relocated_train_view_sha256':view_sha,'relocated_run_lock_sha256':sha(out/'fit-run-lock.json'),'relocated_fit_protocol_sha256':sha(out/'fit-protocol.json'),'relocated_source_sha256':pnew['source_sha256']}
    write(out/'relocation-receipt.json',receipt);print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
