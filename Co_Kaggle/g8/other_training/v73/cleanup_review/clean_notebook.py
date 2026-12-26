"""Conservative cleanup of canonical V73. Historical builders/artifact stay pinned."""
import argparse, ast, collections, hashlib, json
from pathlib import Path
CANONICAL = 'fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'
DEAD_FUNCTIONS = {
    '_selected', 'finite', 'CausalFeatures', 'V72FeatureBuilder', 'v72_forward', 
    'v72_dm_current', 'V72Inference', 'V72WholeRoomBackend', 'v72_softplus', 
    'v72_softmax', 'v73_positive_intent',
}
DEAD_ASSIGNMENTS = {
    'LAGS', 'ROLL','HISTORY_ROOM_NAMES','RELATIVE_ROOM_NAMES','EXCLUDED_GLOBAL',
    'PER_ROOM_GLOBAL','SCHEDULE_GLOBAL','V72_FORMAT','V72_FEATURE_WIDTH',
    'V72_ROOM_HEADS','V72_GROUP_HEADS','V72_CALIBRATION_HEADS','V72_CRITICAL_ROOM',
    'V72_CRITICAL_GLOBAL','V73_PLANNER_MODE','V73_HARD_ARRIVAL_THRESHOLD',
}
# The old backend alias is overwritten by V72TrajectoryBackend before either
# entrypoint can instantiate TransferPolicy; every dependency above is used
# exclusively by the old backend. Active V72 filter helpers remain.
LOCAL_REPLACEMENTS = {
    '        rise,fall=self.rates\n': '',
    '            v,w,t,temp=actor._v68_command_fifo[-1]\n': '            v,w,_,temp=actor._v68_command_fifo[-1]\n',
    ' R=len(event);d=np.arange(-N0,N1+1);': ' d=np.arange(-N0,N1+1);',
}
def sha(data):
    return hashlib.sha256(data).hexdigest()

def cleanup_source(source):
    tree=ast.parse(source)
    lines=source.splitlines(keepends=True)
    removed=[]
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
    # All actual references to removed symbols must themselves be removed. The
    # name "V72Backend" is intentionally *not* dead: final binding is active. 
    covered={i for a,b in spans for i in range(a+1,b+1)}
    for n in ast.walk(tree):
        if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in DEAD_FUNCTIONS|DEAD_ASSIGNMENTS:
            if n.lineno not in covered:
                raise RuntimeError(f'active reference to {n.id} at line {n.lineno}')
    # Refuse to silently operate on a structurally different notebook.
    found={r['reason'].split(': ',1)[1] for r in removed if ': ' in r['reason']}
    assert DEAD_FUNCTIONS|DEAD_ASSIGNMENTS==found, (DEAD_FUNCTIONS|DEAD_ASSIGNMENTS)-found
    old_source=source
    for a,b in sorted(spans,reverse=True):del lines[a:b]
    new=''.join(lines)
    for old,repl in LOCAL_REPLACEMENTS.items():
        assert new.count(old)==1, repr(old)
        original_line=old_source[:old_source.index(old)].count('\n')+1
        removed.append(dict(start=original_line,end=original_line,reason='dead local: '+old.strip().split('=')[0]))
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
    compile(new,'V73 controller','exec')
    return new,sorted(removed,key=lambda x:x['start'])

def clean_notebook(original, strict=True):
    if strict and sha(original)!=CANONICAL:
        raise ValueError('unexpected canonical V73 notebook checksum')
    nb=json.loads(original)
    assert len(nb['cells'])==3 and nb['cells'][1]['cell_type']=='code'
    before=''.join(nb['cells'][1]['source'])
    after,report=cleanup_source(before)
    nb['cells'][1]['source']=after.splitlines(keepends=True)
    return json.dumps(nb).encode(),dict(original_sha256=sha(original),original_lines=len(before.splitlines()),clean_lines=len(after.splitlines()),deletions=report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    cleaned,report=clean_notebook(args.source.read_bytes())
    args.destination.write_bytes(cleaned);report['cleaned_sha256']=sha(cleaned)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
