"""Reproduce the exact tested deadline-enabled V80 from the pinned initial V80."""
from pathlib import Path
import argparse,hashlib,subprocess,tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--base',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args()
base=a.base.resolve();out=a.output.resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
expected_base='47e846943b07d390d5199188d2061d3dbe899a0b483074711a152944352189eb'
expected_output='e001a3b3bd1ed6790968dd8894edc9416671a37f0231a6047ce6877ef1d47fd3'
if sha(base)!=expected_base:raise ValueError('Incorrect initial V80 notebook')
with tempfile.TemporaryDirectory() as td:
    dest=Path(td)/'result.ipynb'
    subprocess.run(['patch','--batch','--forward','--fuzz=0','-o',str(dest),str(base),str(Path(__file__).with_name('deadline.patch'))],check=True)
    if sha(dest)!=expected_output:raise ValueError('Rebuilt notebook SHA-256 mismatch')
    out.write_bytes(dest.read_bytes())
print(sha(out))
