"""One independently designed L seam at the actual n11 box, no archived placement."""
import argparse,hashlib,itertools as it,math,json
from pathlib import Path
import numpy as np
from .ladders import module,height,cert,PIN,PAD,Solver
from .minsize import envelope
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
def seed(W,t,g):
 a=math.radians(t);X=module(W,a,(0,0))[:5,:];H=height(W,a)
 # A distinct L-stair module: vertical right rail and horizontal top rail.
 # Their rectangular hull spans exactly the corner the sparse tilted module can occupy.
 Y=np.array([(W+.5+PAD,.5+j*(1+PAD),0.)for j in range(3)]+[(.5+j*(1+PAD),H+.5+PAD,0.)for j in range(3)])
 if g==1:Y[[1,4],2]=np.deg2rad([12,-12])
 if g==2:Y[[1,2,4],2]=np.deg2rad([10,17,-8])
 if g==3:Y[[0,3,5],2]=np.deg2rad([-9,7,9])
 return np.vstack((X,Y))
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();b=z.baseline
 assert hashlib.sha256(b.read_bytes()).hexdigest()==PIN;D=dict(groups(b));reference=float(verify((11,D[11]))[2])
 out=dict(n=11,reference=reference,strict_box=reference-1e-6,records=[])
 for W,t,g in [(*x,g) for x,g in it.product([(2.415,45),(2.44,42),(2.52,40),(2.57,37)],range(4))]:
  P=seed(W,t,g)
  s,status=Solver(P,.66,reference-1e-6).solve(.6)
  V=dict(W=W,bearing=t,mode=g,strict=status)
  if s is not None:V['strict_witness']=cert(s,reference-1e-6)
  p,q=envelope(P,.66,4.14,1.3,3.7)
  V['loose_obj']=q
  if p is not None:V['loose_witness']=cert(p,4.14)
  out['records'].append(V);z.out.write_text(json.dumps(out,indent=2))
  print(W,t,g,status['status'],V.get('loose_witness',{}).get('polished'),flush=True)
if __name__=='__main__':main()
