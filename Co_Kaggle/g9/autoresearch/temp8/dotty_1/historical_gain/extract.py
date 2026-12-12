"""Reproduce the ancestral proof from the exact early Git blobs, in temporary storage."""
from argparse import ArgumentParser
import hashlib,json,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

def blob_hash(s):
    return hashlib.sha1(f'blob {len(s)}\0'.encode()+s).hexdigest()

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("git_checkout",type=Path);a.add_argument("artifacts",type=Path);z=a.parse_args()
    M=json.loads((z.artifacts/'manifest.json').read_text());ref=M['s3s4_immutable_reference']
    files={}
    with TemporaryDirectory(prefix="g9-owned-frame-audit-")as tmp:
        R=Path(tmp)
        for q in M['slices']:
            rel=q['path']
            if rel not in files:
                s=subprocess.check_output(['git','-C',str(z.git_checkout),'show',f'{ref}:{rel}'])
                assert blob_hash(s)==q['blob_sha']
                files[rel]=s.splitlines(keepends=True)
            data=files[rel][q['first']-1:q['last']]
            assert len(data)==q['n'] and all(int(v.split(b',')[1])==q['n']for v in data)
            (R/f"{q['key']}.csv").write_bytes(b'id,n,square_id,x,y,angle\n'+b''.join(data).rstrip()+b'\n')
        subprocess.run(["python","-m","autoresearch.temp8.dotty_1.historical_gain.ancestry",str(R),str(z.artifacts/'ancestry.json')],check=True)
if __name__=="__main__":main()
