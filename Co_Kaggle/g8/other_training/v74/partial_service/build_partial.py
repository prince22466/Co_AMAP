"""Append exact partial-service mode to frozen V74 R3 joint research notebook."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PARENT='9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--mode',choices=('one_step','two_step'),required=True);a=p.parse_args()
    assert sha(a.parent)==PARENT
    nb=json.loads(a.parent.read_bytes());cells=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source'])]
    assert len(cells)==1
    old=''.join(cells[0]['source'])
    source=old+"\n\nV74_PARTIAL_TWO_STEP="+str(a.mode=='two_step')+"\n"+(HERE/'partial_overlay.py').read_text()
    compile(source,'<partial>', 'exec');cells[0]['source']=source.splitlines(keepends=True)
    nb['cells'][0]['source']=['# V74 partial service research '+a.mode+'\n','Not performance-qualified.\n']
    a.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
    a.out.with_suffix('.build.json').write_text(json.dumps(dict(parent=PARENT,mode=a.mode,notebook_sha256=sha(a.out),overlay_sha256=sha(HERE/'partial_overlay.py'),protocol_sha256=sha(HERE/'partial_protocol.json')),indent=2)+'\n')
if __name__=='__main__':main()
