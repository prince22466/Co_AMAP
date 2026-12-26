"""Rebuild reviewed V74 by applying checked source-only unified diff hunks.
The original benchmark notebook remains immutable. No case-specific changes.
"""
from pathlib import Path
import argparse, hashlib, json

ORIGINAL='57a6995178809bb1d23f026affe0fd085c44c878d02981ae35ae5fac6f7e6934'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def apply_hunks(source,patch):
    lines=patch.splitlines(keepends=True)
    locations=[i for i,line in enumerate(lines) if line.startswith('@@ ')]
    if not locations:raise ValueError('empty diff')
    for start,end in zip(locations,locations[1:]+[len(lines)]):
        h=lines[start+1:end]
        if any(not x.startswith((' ','-','+')) for x in h):raise ValueError('unexpected diff line')
        old=''.join(x[1:] for x in h if x[0]!='+')
        new=''.join(x[1:] for x in h if x[0]!='-')
        if source.count(old)!=1:raise ValueError('nonunique or absent original hunk: '+lines[start].strip())
        source=source.replace(old,new,1)
    return source

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--patch',nargs='+',required=True,type=Path);a=p.parse_args()
    if sha(a.original)!=ORIGINAL:raise ValueError('original notebook hash does not match frozen receipt')
    nb=json.loads(a.original.read_bytes());c=[x for x in nb['cells'] if x['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(x['source'])];assert len(c)==1
    source=''.join(c[0]['source'])
    for q in a.patch:source=apply_hunks(source,q.read_text(encoding='utf-8'))
    compile(source,'<reviewed_v74>','exec');c[0]['source']=source.splitlines(keepends=True)
    nb['cells'][0]['source']=['# V74 pooled causal recovery × V72 first-room planner (reviewed)\n','Research only; see original benchmark and review receipts.\n']
    a.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    report=dict(original_sha256=ORIGINAL,reviewed_sha256=sha(a.out),patches={q.name:sha(q) for q in a.patch})
    a.out.with_suffix('.build.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
