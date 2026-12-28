"""Rebuild V78 from the exact published V77; only optional diagnostic hooks change."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBS = HERE.parent.parent / 'submissions'
HASH = '3b19200f1fbc7515474361da147133d822ec9b0134f6f0228cfe27a79201a71c'
PATCHES = (
    ("""    if V77_AUDIT is not None:
        V77_AUDIT('native',base_kwh,float(base_hot[:,active].max()))""",
     """    # Diagnostics are optional and must never be required by the hosted
    # inference process. Missing globals are the normal non-audited policy.
    audit = globals().get('V77_AUDIT')
    if callable(audit):
        audit('native',base_kwh,float(base_hot[:,active].max()))"""),
    ("""        if V77_AUDIT is not None:
            V77_AUDIT(label,a.sum()*kw_per_air/12.,float(hh[:,active].max()))""",
     """        if callable(audit):
            audit(label,a.sum()*kw_per_air/12.,float(hh[:,active].max()))"""),
    ("""        if V77_SHADOW:
            return result""",
     """        if globals().get('V77_SHADOW',False) is True:
            return result"""),
)

def build(parent, output):
    raw = Path(parent).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASH:
        raise ValueError('base is not the verified V77 from PR #315')
    book = json.loads(raw)
    src = ''.join(book['cells'][1]['source'])
    for needle, repl in PATCHES:
        if src.count(needle) != 1:
            raise ValueError('incorrect or ambiguous diagnostic hook')
        src = src.replace(needle,repl)
    compile(src,'Version 78','exec')
    book['cells'][0]['source'] = [
        '# Version 78: optional diagnostic runtime guard\n',
        'Minimal runtime fix for V77; existing adaptive opening model and commands are unchanged.\n',
        'Optional review diagnostics are disabled when their globals are absent.\n',
    ]
    book['cells'][1]['source'] = src.splitlines(keepends=True)
    Path(output).write_text(json.dumps(book,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=SUBS/'submission-nb - Version 77.ipynb')
    p.add_argument('--out',type=Path,default=SUBS/'submission-nb - Version 78.ipynb')
    a = p.parse_args()
    build(a.base,a.out)
