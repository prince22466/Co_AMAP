"""Conservative cleanup of the frozen V81 submission.

Remove the obsolete V82 experiment selectors that cannot be entered under
the immutable production mode v83, not any native safety or active planner
logic. Keep the shared projection routine and the active occupancy features.
All edits are checked against the exact reviewed source.
"""
import ast
import hashlib

SOURCE_SHA = 'e2feb164541c2f2f516aa1e5e47300ae4f8f540e9b075cdc87b52d19b38bb3e3'

def top_node(tree, kind, name):
    hits = [n for n in tree.body if isinstance(n, kind) and getattr(n, 'name',None)==name]
    assert len(hits)==1,(name,len(hits))
    return hits[0]

def cleanup(src):
    assert hashlib.sha256(src.encode()).hexdigest()==SOURCE_SHA
    before=src
    lines=src.splitlines(keepends=True)
    tree=ast.parse(src)
    changes=[]
    removed=[]
    def remove(n,label):
        changes.append((n.lineno-1,n.end_lineno,''))
        removed.append(label)
    # Frozen mode is v83; no caller in the actual controller can enable these
    # alternate research menus, rerankers or teacher. They were never promoted.
    guards=[n for n in ast.walk(tree) if isinstance(n,ast.If) and n.lineno in (3370,3431,9597)]
    assert len(guards)==3
    for n in guards:
        assert 'V82_MODE' in ast.unparse(n.test) and not n.orelse
        remove(n,'inactive V82 mode guard '+str(n.lineno))
    # These functions form an isolated disabled call graph. The shared
    # _v82_quant_row is deliberately retained for opening and service planning.
    dead=['_v82_veto','_v82_bias','_v82_rerank','_v82_rows',
          '_v82_expected_native','_v82_expected_weights','_v82_expected_rerank',
          '_v82_marginal_rows','_v82_future_feedback']
    for name in dead:remove(top_node(tree,ast.FunctionDef,name),name)
    # V82Experience only learns bias and holds teacher state consumed by the
    # above disabled selectors. Preserve native V81Experience and active V83
    # superclass chain, without unused per-callback bias learning/copies.
    c=top_node(tree,ast.ClassDef,'V82Experience')
    changes.append((c.lineno-1,c.end_lineno,'V82Experience = _V82NativeExperience\n'))
    removed.append('V82Experience experimental bias / teacher subclass')
    # Unused public diagnostics are intentionally retained: research tools may
    # call them, even though gateway inference does not. No safety path removed.
    literal_dead={'V72_TRAJECTORY_WEIGHT_SHA','V72_TRAJECTORY_NOMINATION_SHA','V72_TRAJECTORY_BASE_SHA','V83_TARGET_MODEL','V82_MODE','V82_TEACHER_FACTORY'}
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in literal_dead:
            remove(n,n.targets[0].id)
    # The frozen model loading block no longer uses io/base64 aliases here.
    assert lines[1]=='import sys as _v81_sys, types as _v81_types, base64 as _v81_b64, io as _v81_io, json as _v81_json\n'
    changes.append((1,2,'import sys as _v81_sys, types as _v81_types, json as _v81_json\n'))
    assert lines[2]=='import numpy as _v81_np\n'
    changes.append((2,3,''))
    for i,old,new in [
        (3407,'        _v82_native_costs=costs.copy()\n',''),
        (9292,'    d=np.asarray(dampers[best_idx]);peak=float(peak0[best_idx])\n','    d=np.asarray(dampers[best_idx])\n'),
        (10398,"    db=getattr(a,'_v81_experience',None)\n",''),
        (11339,'    q=old.copy();m=a.response.memory[sl];g=a.response.gain[sl]\n','    q=old.copy();m=a.response.memory[sl]\n')]:
        assert lines[i-1]==old,(i,lines[i-1])
        changes.append((i-1,i,new));removed.append('unused local at '+str(i))
    # CountContext imports 3 exports from v82_runtime; no other module imports
    # any other symbol. Keep those exact source segments plus numpy/math.
    for n in tree.body:
        if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and getattr(n.value.func,'id','')=='_v81_install_helper'):continue
        name=ast.literal_eval(n.value.args[0]);mod=ast.literal_eval(n.value.args[1])
        if name.endswith('_portable_inference'):
            remove(n,'unused PortableReturnHead helper module')
        elif name.endswith('_v82_runtime'):
            mt=ast.parse(mod);ml=mod.splitlines(keepends=True)
            selected=[]
            for x in mt.body:
                if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='PRED_NAMES':selected.append(''.join(ml[x.lineno-1:x.end_lineno]))
                if isinstance(x,ast.FunctionDef) and x.name in ('prediction_frame','preview_features'):selected.append(''.join(ml[x.lineno-1:x.end_lineno]))
            assert len(selected)==3
            new='"""Only the count model feature adapter is used by production V81."""\nimport math\nimport numpy as np\n\n'+'\n'.join(selected)
            compile(new,name,'exec')
            changes.append((n.lineno-1,n.end_lineno,f'_v81_install_helper({name!r}, {new!r})\n'));removed.append('unused return/recovery experiment helper code')
        elif name.endswith('_diff_observer'):
            old='   other=(self.temp-self.last_slow)\n'
            assert mod.count(old)==1
            new=mod.replace(old,'')
            changes.append((n.lineno-1,n.end_lineno,f'_v81_install_helper({name!r}, {new!r})\n'));removed.append('unused observer local')
    # Reject overlapping edits and preserve every remaining source line.
    end=0
    for a,b,_ in sorted(changes):
        assert a>=end,(a,b,end)
        end=b
    for a,b,v in sorted(changes,reverse=True):lines[a:b]=[v] if v else []
    src=''.join(lines)
    old = '''"""Experimental native-gated dry service candidates and causal signed bias.

All writes occur at native candidate selection, never after plant safety.
V81 retains its exact original selector when V82_MODE='off'/'shadow'.
"""
import numpy as np
import math
import collections

V82_COUNTER=collections.Counter()
_V82NativeExperience=V81Experience

V82Experience = _V82NativeExperience

V81Experience=V82Experience'''
    new = '''"""Shared legal command projection for the adaptive service planner."""
import collections

V82_COUNTER=collections.Counter()'''
    assert src.count(old)==1
    src=src.replace(old,new)
    assert src.count('class V83Experience(V82Experience):')==1
    src=src.replace('class V83Experience(V82Experience):','class V83Experience(V81Experience):')
    removed.append('redundant experience aliases and obsolete selector documentation')
    # Exact repeated imports of unchanged module bindings are removable.
    t=ast.parse(src)
    ilines=src.splitlines(keepends=True)
    seen=set(); repeated=[]
    for n in t.body:
        if not isinstance(n,(ast.Import,ast.ImportFrom)):continue
        key=ast.unparse(n)
        if key in seen and key in ('import math','import numpy as np','from collections import deque'):
            repeated.append((n.lineno-1,n.end_lineno));removed.append('duplicate '+key)
        if key=='import numpy as np, math':
            assert {'import numpy as np','import math'}<=seen
            repeated.append((n.lineno-1,n.end_lineno));removed.append('duplicate '+key)
        seen.add(key)
    for a,b in reversed(repeated):del ilines[a:b]
    src=''.join(ilines)
    compile(src,'V81-cleaned','exec')
    # Verify deleted functions/mode keys have no remaining executable reference
    # (comments and docstrings don't count).
    t=ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load):
            assert n.id not in dead+['_v82_native_costs','V82_MODE','V82_TEACHER_FACTORY','V83_TARGET_MODEL'],n.id
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='get' and n.args and isinstance(n.args[0],ast.Constant):
            assert n.args[0].value not in ('V82_MODE','V82_TEACHER_FACTORY','V83_TARGET_MODEL')
    return src,{'removed':removed,'before_chars':len(before),'after_chars':len(src),'before_lines':len(before.splitlines()),'after_lines':len(src.splitlines())}
