"""Append research-only logger/fork overlay to exact original V73 zero template."""
import argparse,hashlib,json
from pathlib import Path
BASE='1581305739aa345f7c96620dca343ee0dfeff94a0adf5b4950a0ccb9c5b92632'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(base,overlay,out):
    base,overlay,out=map(Path,(base,overlay,out))
    if sha(base)!=BASE or out.exists():raise ValueError('wrong original zero template or existing destination')
    nb=json.loads(base.read_bytes());c=[x for x in nb['cells'] if x.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(x.get('source',[]))]
    if len(c)!=1:raise ValueError('not exact original controller structure')
    z=''.join(c[0]['source'])+'\n\n'+overlay.read_text();compile(z,str(out),'exec');c[0]['source']=z.splitlines(keepends=True)
    nb['cells'][0]['source']=['# Version 73 · Contextual resource-only matched FIT fork research (not a submission)\n','Exact original zero-head V73/V71 action path; explicit one-decision research plan only.\n']
    out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    return {'original_zero_template_sha256':sha(base),'overlay_sha256':sha(overlay),'source_assembler_sha256':sha(__file__),'new_research_template_sha256':sha(out)}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True,type=Path);p.add_argument('--overlay',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
 r=build(a.base,a.overlay,a.out);a.receipt.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
