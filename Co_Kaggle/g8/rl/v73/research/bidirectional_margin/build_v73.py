"""Append exactly the independent V73 policy to the selected e119 V71 notebook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import v73_model as model

PARENT_SHA = 'e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
HERE = Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def global_names(source):
    names=set()
    for n in ast.parse(source).body:
        if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):names.add(n.name)
        if isinstance(n,(ast.Assign,ast.AnnAssign)):
            for q in n.targets if isinstance(n,ast.Assign) else [n.target]:
                if isinstance(q,ast.Name):names.add(q.id)
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            names.update(a.asname or a.name.split('.')[0] for a in n.names)
    return names


def build_notebook(base_path,output_path,theta=None,*,enabled=True):
    base, out = Path(base_path), Path(output_path)
    if sha(base)!=PARENT_SHA or out.resolve()==base.resolve():
        raise ValueError('V73 must directly extend exact selected e119 V71 only')
    if out.exists():raise FileExistsError(out)
    nb=json.loads(base.read_bytes())
    cells=[c for c in nb['cells'] if c.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(c['source'])]
    if len(cells)!=1:raise ValueError('expected one controller cell')
    old=''.join(cells[0]['source'])
    if 'V73_MODEL_FORMAT' in old or 'class V71TankSafety' not in old:raise ValueError('wrong parent')
    m=(HERE/'v73_model.py').read_text().replace('from __future__ import annotations\n','')
    overlay=(HERE/'v73_overlay.py').read_text()
    if global_names(old)&global_names(m)-{'np'}:
        raise ValueError('embedded model shadows parent globals')
    if global_names(old)&global_names(overlay)-{'AdaptiveBuildingActor','TransferPolicy'}:
        raise ValueError('overlay shadows unexpected parent globals')
    v=model.initial_theta() if theta is None else model.validate_theta(theta)
    setup='\nV73_MODEL_FORMAT = FORMAT\nV73_PARAM_COUNT = PARAM_COUNT\nV73_THETA = np.array('+repr(v.tolist())+', dtype=np.float64)\nV73_ENABLED = '+repr(bool(enabled))+'\n'
    combined=old+'\n\n'+m+'\n\n'+setup+'\n\n'+overlay
    compile(combined,str(out),'exec')
    cells[0]['source']=combined.splitlines(keepends=True)
    if nb['cells'][0].get('cell_type')=='markdown':
        nb['cells'][0]['source']=("# Version 73 · bidirectional occupied-margin FIT research template (not a submission)\n\n"
            "Independent experimental V71 e119 parent with native occupancy and measured-storage safety unchanged. "
            "Shared trainable residual network proposes bounded upstream targets and legal resource allocations. "
            "Read Co_Kaggle/g8/rl/v73/README.md for actual training and acceptance status.\n").splitlines(keepends=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    return {'parent_sha256':sha(base),'notebook_sha256':sha(out),
            'model_source_sha256':sha(HERE/'v73_model.py'),'overlay_source_sha256':sha(HERE/'v73_overlay.py'),
            'assembler_sha256':sha(__file__),'parameter_sha256':model.theta_digest(v),
            'param_count':model.PARAM_COUNT,'enabled':bool(enabled),'zero_heads':not bool(v[model.HEAD_MASK].any())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--disabled',action='store_true');p.add_argument('--receipt',type=Path)
    a=p.parse_args();theta=model.load_checkpoint(a.checkpoint,parent_sha256=PARENT_SHA) if a.checkpoint else None
    r=build_notebook(a.base,a.output,theta,enabled=not a.disabled)
    if a.receipt:a.receipt.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2))

if __name__=='__main__':main()
