"""Build the official FeMoCo packed pair Gram; spectrum only (not a submission)."""
import argparse,json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.reference import load_reference,check_fcidump,load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
from scipy.linalg import eigh

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 ref=load_reference(check_fcidump())
 n=ref['orbitals'];params=load_fixed_shifts()
 s=symmetric_from_lower(params['Hsym_lower'],n).astype(float); beta=float(params['H1_I'])-.5*np.trace(s)
 i,j=np.tril_indices(n)
 root=np.where(i==j,1.,np.sqrt(2.)); identity=(i==j).astype(float)
 k=s[i,j]*root
 m=ref['tei'][i[:,None],j[:,None],i[None,:],j[None,:]].astype(float)*root[:,None]*root[None,:]+.5*(np.outer(k,identity)+np.outer(identity,k))
 eval,evec=eigh(m,driver='evd',check_finite=False)
 e=eval[::-1].copy();v=evec[:,::-1].copy()
 example={}
 for r in (16,32,64,100,128,160,192,256,320,384,420,512,640,768,896,1024,1280,1536,1850,2000,2400,2926):
  example[r]={"lambda_at_cut":float(e[r-1]),"fro_error":float(np.linalg.norm(e[r:]))}
 report={"n":n,"n_pair":len(i),"min_eigen":float(e[-1]),"negative_eigenvalue_count":int((e<0).sum()),
  "psd_floor":float(np.linalg.norm(e[e<0])),"tail_examples":example,
  "min_rank_by_threshold":{str(t):next((k for k in range(len(i)+1) if e[k-1]>=0 and np.linalg.norm(e[k:])<=t),None) for t in (0.01,.012,.014,.016,.018,.019,.02,.025,.03,.05)}}
 a.out.mkdir(parents=True,exist_ok=True)
 np.savez(a.out/'spectral_target.npz',eval=e,evec=v,shift=s,beta=beta,h1=ref['h1_thc'],ecore=ref['ecore'],eta=ref['electrons'],upper=-22140.27335)
 print(json.dumps(report,indent=2));(a.out/'spectrum.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=="__main__": main()
