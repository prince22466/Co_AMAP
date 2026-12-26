"""Conservative cleanup of exact reviewed V74. Historical builders/artifacts stay pinned."""
import argparse, ast, hashlib, json
from pathlib import Path
CANONICAL = 'd4b22655b3f0f8af4d535beff1aa203ee6e9a6d8359747373afe45adea569608'
DEAD_FUNCTIONS = {
    '_selected', 'finite', 'CausalFeatures', 'V72FeatureBuilder', 'v72_forward', 
    'v72_dm_current', 'V72Inference', 'V72WholeRoomBackend', 'v72_softplus', 
    'v72_softmax', 'v73_positive_intent', 'day_reservation',
}
DEAD_ASSIGNMENTS = {
    'LAGS', 'ROLL','HISTORY_ROOM_NAMES','RELATIVE_ROOM_NAMES','EXCLUDED_GLOBAL',
    'PER_ROOM_GLOBAL','SCHEDULE_GLOBAL','V72_FORMAT','V72_FEATURE_WIDTH',
    'V72_ROOM_HEADS','V72_GROUP_HEADS','V72_CALIBRATION_HEADS','V72_CRITICAL_ROOM',
    'V72_CRITICAL_GLOBAL','V73_PLANNER_MODE','V73_HARD_ARRIVAL_THRESHOLD','V72_FILTER_SIGNS',
}
# The old backend alias is overwritten by V72TrajectoryBackend before either
# entrypoint can instantiate TransferPolicy; every dependency above is used
# exclusively by the old backend. Active V72 filter helpers remain.
# Only private helpers with no runtime references or repository consumers.
DEAD_METHODS = {('Version23Policy','_plan_ahu'), ('V71TankSafety','_supported')}
# Only write-only literal state, not public diagnostics (including TankSafety.report).
DEAD_ATTRIBUTES = {'reheat_eff_scale','ever_heated','_dayrx_same'}
LOCAL_REPLACEMENTS = {
    '        rise,fall=self.rates\n': '',
    '            v,w,t,temp=actor._v68_command_fifo[-1]\n': '            v,w,_,temp=actor._v68_command_fifo[-1]\n',
    ' R=len(event);d=np.arange(-N0,N1+1);': ' d=np.arange(-N0,N1+1);',
    '    rates=np.zeros_like(current);cold=np.zeros_like(current);hot=np.zeros_like(current)\n': '    cold=np.zeros_like(current);hot=np.zeros_like(current)\n',
    'for j,(d,off,pen) in enumerate(source)': 'for j,(d,off,_) in enumerate(source)',
    '(p,_,valid),ofs,_=source[j]': '(p,_,_),ofs,_=source[j]',
    'aa,zz,_,use=ans': 'aa,zz,_,_=ans',
    # Align private single-call helper signatures with actually used values.
    'def _firstroom_protect(q,c,i,m,g,s,lo,hi,role,roomcdf,cap):': 'def _firstroom_protect(q,c,i,m,s,lo,hi,role,roomcdf,cap):',
    'heat,cool=_firstroom_protect(q,*arr,lo,hi,role,cdf,cap)': 'heat,cool=_firstroom_protect(q,current,idle,r.memory,r.sigma,lo,hi,role,cdf,cap)',
    'continuous, discrete, result, sl)': 'continuous, result, sl)',
    'high, c, d, native, sl):': 'high, c, native, sl):',

}
def sha(data):
    return hashlib.sha256(data).hexdigest()

def cleanup_source(source):
    # V74 has a local numerical mask called `finite`, unrelated to the dead
    # old V72 global helper. Rename that local only before checking references.
    assert source.count('        finite=np.isfinite(scores)&np.isfinite(resources).all(axis=1)')==1
    assert source.count("('finite',finite)")==1
    source=source.replace('        finite=np.isfinite(scores)&np.isfinite(resources).all(axis=1)','        finite_candidates=np.isfinite(scores)&np.isfinite(resources).all(axis=1)').replace("('finite',finite)","('finite',finite_candidates)")
    tree=ast.parse(source)
    lines=source.splitlines(keepends=True)
    removed=[]
    for mask_text in ('        finite_candidates=np.isfinite(scores)&np.isfinite(resources).all(axis=1)',"('finite',finite_candidates)"):
        line=source[:source.index(mask_text)].count('\n')+1
        removed.append(dict(start=line,end=line,reason='local name clarification: finite_candidates'))
    seen_import=set()
    spans=[]
    def remove(n,reason):
        spans.append((n.lineno-1,n.end_lineno))
        removed.append(dict(start=n.lineno,end=n.end_lineno,reason=reason))
    for n in tree.body:
        if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in DEAD_FUNCTIONS:
            remove(n,'obsolete runtime: '+n.name)
        elif isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            name=n.targets[0].id
            if name in DEAD_ASSIGNMENTS:
                remove(n,'unused configuration: '+name)
            elif name=='V72Backend' and isinstance(n.value,ast.Name) and n.value.id=='V72WholeRoomBackend':
                remove(n,'old backend alias overwritten before entrypoint')
        elif isinstance(n,(ast.Import,ast.ImportFrom)):
            key=ast.dump(n,include_attributes=False)
            if key in seen_import:remove(n,'duplicate module import')
            else:seen_import.add(key)
        elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) and n.value.value.startswith(('Portable causal temporal occupancy count models', 'V72 learned vacancy/occupancy model, NumPy deployment only.', "Adapter for V72's new variable-support trained occupancy model.")):
            remove(n,'obsolete runtime documentation')
    for n in tree.body:
        if isinstance(n,ast.ClassDef):
            for m in n.body:
                if isinstance(m,ast.FunctionDef) and (n.name,m.name) in DEAD_METHODS:
                    remove(m,'unused private method: '+n.name+'.'+m.name)
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Attribute):
            target=n.targets[0]
            if target.attr in DEAD_ATTRIBUTES:
                assert isinstance(target.value,ast.Name) and target.value.id=='self'
                # Refuse to remove any assignment whose right side might have effects.
                assert isinstance(n.value,(ast.Constant,ast.List))
                remove(n,'write-only state: '+target.attr)
    # All actual references to removed symbols must themselves be removed. The
    # name "V72Backend" is intentionally *not* dead: final binding is active. 
    covered={i for a,b in spans for i in range(a+1,b+1)}
    for n in ast.walk(tree):
        if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in DEAD_FUNCTIONS|DEAD_ASSIGNMENTS:
            if n.lineno not in covered:
                raise RuntimeError(f'active reference to {n.id} at line {n.lineno}')
    # Refuse to silently operate on a structurally different notebook.
    found={r['reason'].split(': ',1)[1] for r in removed if r['reason'].startswith(('obsolete runtime: ','unused configuration: '))}
    assert DEAD_FUNCTIONS|DEAD_ASSIGNMENTS==found, (DEAD_FUNCTIONS|DEAD_ASSIGNMENTS)-found
    removed_methods={r['reason'].split(': ',1)[1] for r in removed if r['reason'].startswith('unused private method: ')}
    assert removed_methods=={'.'.join(x) for x in DEAD_METHODS}
    assert {r['reason'].split(': ',1)[1] for r in removed if r['reason'].startswith('write-only state: ')}==DEAD_ATTRIBUTES
    # Check direct attribute reads and dynamic name references. The only
    # intentionally preserved unused globals are provenance SHAs consumed by
    # historical source tooling; they are outside the deletion allowlist.
    for n in ast.walk(tree):
        if getattr(n,'lineno',0) in covered:continue
        if isinstance(n,ast.Attribute) and n.attr in DEAD_ATTRIBUTES|{x[1] for x in DEAD_METHODS}:
            raise RuntimeError(f'live attribute reference {n.attr} at {n.lineno}')
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in DEAD_ATTRIBUTES|{x[1] for x in DEAD_METHODS}:
            raise RuntimeError(f'dynamic attribute reference {n.value} at {n.lineno}')
    old_source=source
    for a,b in sorted(spans,reverse=True):del lines[a:b]
    new=''.join(lines)
    for old,repl in LOCAL_REPLACEMENTS.items():
        assert new.count(old)==1, repr(old)
        original_line=old_source[:old_source.index(old)].count('\n')+1
        reason=('private helper signature/call: ' if old in ('def _firstroom_protect(q,c,i,m,g,s,lo,hi,role,roomcdf,cap):','heat,cool=_firstroom_protect(q,*arr,lo,hi,role,cdf,cap)','continuous, discrete, result, sl)','high, c, d, native, sl):') else 'dead local: ')
        removed.append(dict(start=original_line,end=original_line,reason=reason+old.strip().split('=')[0]))
        new=new.replace(old,repl)
    # Delete now-orphaned explanatory comments before old-only constants.
    comments=('# Raw sensor headcount magnitudes and day counters are normalized before use.\n'
              '# Absolute simulation step number and raw gateway headcount encoding are\n'
              '# excluded; they are not room occupancy evidence and can leak episode identity.\n')
    assert new.count(comments)==1
    original_line=old_source[:old_source.index(comments)].count('\n')+1
    removed.append(dict(start=original_line,end=original_line+2,reason='obsolete predecessor runtime comments'))
    new=new.replace(comments,'')
    # Collapse blank space exclusively generated around removed blocks (no
    # executable statement changes). Preserve existing content and artifacts.
    ast.parse(new)
    compile(new,'V74 controller','exec')
    return new,sorted(removed,key=lambda x:x['start'])

def clean_notebook(original, strict=True):
    if strict and sha(original)!=CANONICAL:
        raise ValueError('unexpected reviewed V74 notebook checksum')
    nb=json.loads(original)
    assert len(nb['cells'])==3 and nb['cells'][1]['cell_type']=='code'
    before=''.join(nb['cells'][1]['source'])
    after,report=cleanup_source(before)
    nb['cells'][1]['source']=after.splitlines(keepends=True)
    nb['cells'][0]['source']=['# V74 pooled causal recovery × V72 first-room planner (reviewed, cleaned)\n','Research only; see original benchmark, review and cleanup receipts.\n']
    return (json.dumps(nb,indent=1,ensure_ascii=False)+'\n').encode(),dict(original_sha256=sha(original),original_lines=len(before.splitlines()),clean_lines=len(after.splitlines()),deletions=report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    cleaned,report=clean_notebook(args.source.read_bytes())
    args.destination.write_bytes(cleaned);report['cleaned_sha256']=sha(cleaned)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
