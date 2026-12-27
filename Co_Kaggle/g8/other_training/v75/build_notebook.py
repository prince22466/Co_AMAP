"""Deterministically build V75 from exact V74 bytes, no notebook execution."""
from pathlib import Path
import argparse, hashlib, json
from patch_timing import patch_source as timing
from review_fixes import patch_source as review
from occ_speed import patch_source as occ_speed
from patch_speed import patch_source as mpc_speed
from day_prefix import patch_source as day_prefix

HERE=Path(__file__).resolve().parent
PARENT_SHA='89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536'

def sha(data): return hashlib.sha256(data).hexdigest()

def render(parent: Path, disabled=False, native_only=False, legacy_eod=False, no_speed=False):
    data=parent.read_bytes()
    if sha(data)!=PARENT_SHA:raise ValueError('Not the exact cleaned V74 submission artifact')
    n=json.loads(data)
    cells=[c for c in n['cells'] if c['cell_type']=='code' and 'V74_VACANCY_ENABLED=True' in ''.join(c['source'])]
    if len(cells)!=1:raise ValueError('Unexpected V74 notebook source cell')
    cell=cells[0];src=''.join(cell['source'])
    src=timing(src)
    # Scaling and hybrid integrations are separate, auditable source files.
    src=integrate_scaling(src)
    src=integrate_hybrid(src)
    src=review(src)
    src=occ_speed(src)
    src=mpc_speed(src)
    src=day_prefix(src)
    src=configure(src, disabled, native_only, legacy_eod, no_speed)
    compile(src,'<V75 standalone controller>','exec')
    cell['source']=src.splitlines(keepends=True)
    n['cells'][0]['source']=['# Version 75 · Hybrid vacancy authorization and robust V74 recovery\n',
                         'Reviewed experimental controller built on the exact cleaned Version 74.\n',
                         'See `other_training/v75/README.md` for source, validation and limitations.\n']
    return json.dumps(n,ensure_ascii=True,separators=(',',':')).encode('utf-8')+b'\n'

def integrate_scaling(src):
    return src+'\n\n'+(HERE/'scaling.py').read_text()+'\n\n'+(HERE/'feedback_guard.py').read_text()

def integrate_hybrid(src):
    return src+'\n\n'+(HERE/'hybrid.py').read_text()

def configure(src,disabled,native_only,legacy_eod,no_speed):
    values={}
    if disabled:
        values.update(V75_RESTORE_NATIVE_CLOSURE=False,V75_STREAM_ENABLED=False,
                      V75_FEEDBACK_GUARD=False,V75_HYBRID_ENABLED=False,V75_REVIEW_FIXES_ENABLED=False)
    if disabled or no_speed:
        values.update(V75_OCC_SPEED_ENABLED=False,V75_MPC_SPEED_ENABLED=False,V75_DAY_PREFIX_ENABLED=False)
    if native_only:values['V75_ADVISORY_ENABLED']=False
    if legacy_eod:values['V75_LEGACY_EOD']=True
    import re
    for flag,value in values.items():
        pattern=r'^'+flag+r'\s*=\s*(True|False)\s*$'
        src,count=re.subn(pattern,f'{flag} = {value}',src,flags=re.M)
        if count!=1:raise ValueError(f'Expected unique flag {flag}, found {count}')
    return src

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--disabled',action='store_true');p.add_argument('--native-only',action='store_true');p.add_argument('--legacy-eod',action='store_true');p.add_argument('--no-speed',action='store_true');a=p.parse_args()
    if a.out.resolve()==a.parent.resolve() or a.out.exists():raise ValueError('Refuse to overwrite parent or existing output')
    if a.disabled and (a.native_only or a.legacy_eod):raise ValueError('Disabled parity arm must not include ablations')
    b=render(a.parent,a.disabled,a.native_only,a.legacy_eod,a.no_speed);a.out.write_bytes(b)
    receipt={'parent_sha256':PARENT_SHA,'notebook_sha256':sha(b),'notebook_bytes':len(b),'disabled':a.disabled,'native_only':a.native_only,'legacy_eod':a.legacy_eod,'no_speed':a.no_speed,'source_sha256':{f.name:sha(f.read_bytes()) for f in sorted(HERE.glob('*.py')) if not f.name.startswith('test_') and f.name!='gateway_fixture.py'}}
    a.out.with_suffix('.build.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,sort_keys=True))

if __name__=='__main__':main()
