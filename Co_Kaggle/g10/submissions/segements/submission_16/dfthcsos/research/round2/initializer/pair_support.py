"""Support diagnostics for the FeMoCo packed pair Gram."""
import argparse,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--target",type=Path,required=True)
 p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 with np.load(a.target,allow_pickle=False) as z: e,v=z['eval'],z['evec']
 G=(v*e)@v.T
 norm2=np.einsum("pq,pq->p",G,G)
 rank=np.argsort(-norm2)
 tail2=np.r_[np.cumsum(norm2[rank[::-1]])[::-1],0.]
 q=float(.02**2)
 rows=int(np.flatnonzero(tail2<=q)[0])
 results=[]
 for k in (76,256,320,512,768,1024,1380,1600,1800,2048,2200,2400,2600,rows):
  core=G[np.ix_(rank[:k],rank[:k])]
  top=float(np.linalg.norm(core)**2)
  results.append({"pair_coordinates":k,"row_only_lower_bound":float(np.sqrt(tail2[k])),
                    "truncate_by_row_norm_error":float(np.sqrt(max(0.,tail2[0]-top)))})
 report={"necessary_nonzero_pair_coordinates_at_20mHa":rows,"n_pair":len(rank),"top_row_order_examples":results,
         "scope":"Applies to globally omitted pair rows. Does not limit sparsity of individual factors or prove group resources."}
 a.out.write_text(json.dumps(report,indent=2)+"\n")
 print(json.dumps(report,indent=2))
if __name__=="__main__":main()
