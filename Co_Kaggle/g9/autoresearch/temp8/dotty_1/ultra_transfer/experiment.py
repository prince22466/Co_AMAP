"""Reproduce receipts locally; all geometry inputs are generated, never loaded from a packing archive."""
from pathlib import Path
import tempfile,subprocess,csv,io,json,hashlib
import numpy as np,pandas as pd
from .score import polish
from autoresearch.common.score_official import verify
HERE=Path(__file__).parent
def routes(q):
    text=io.StringIO();w=csv.writer(text,lineterminator='\n');w.writerow(('x','y','angle'));w.writerows(q);data=text.getvalue()
    def parse(st):return [tuple(row[k] for k in ('x','y','angle')) for row in csv.DictReader(io.StringIO(st))]
    three=[parse(data),[tuple(repr(float(x)) for x in row) for row in parse(data)],parse(pd.read_csv(io.StringIO(data)).to_csv(index=False))]
    return [verify((len(rows),rows))[2] for rows in three]
def main():
  import argparse
  pa=argparse.ArgumentParser();pa.add_argument('output',type=Path);args=pa.parse_args()
  runs=[]
  for n,S,box,loose,seed0 in [(5,2.7078,2.75,2.708,100),(10,3.7078,3.8,3.708,200)]:
    for mode in [0,1]:
      for fixed in [-1,1]:
        runs.extend([(n,S,24,4000,.75,.12,seed0,mode,fixed,1,loose),(n,box,48,8000,.1,.12,seed0,mode,fixed,1,loose)])
  runs.extend([(n,L,seeds,T,.1,.12,seed,0,r,K,gate) for (n,L,seeds,T,seed,r,gate) in [(17,4.83,48,8000,300,1,4.708),(58,8.12,8,4000,400,9,8.0)] for K in [1,32]])
  results=[]
  with tempfile.TemporaryDirectory() as d:
    bin=Path(d)/'dc';subprocess.run(['g++','-O3','-std=c++17',str(HERE/'dc.cpp'),'-o',str(bin)],check=True)
    for n,L,seeds,T,beta,aw,s,ap,fc,K,G in runs:
      params={'n':n,'working_side':L,'seeds':seeds,'iterations':T,'beta':beta,'bearing_embedding':aw,'seed0':s,'algorithm':'AP' if ap else 'RRR','diagonal_count':fc if fc>=0 else 'free','init_farthest_of':K,'gate_strict':G}
      prefix=str(Path(d)/'trial');result=subprocess.run([str(bin),str(n),str(L),str(seeds),str(T),str(beta),str(aw),str(s),prefix,str(ap),str(fc),str(K)],check=True,stdout=subprocess.PIPE,text=True)
      rr=[];bestrows=None;best=float('inf')
      for line in result.stdout.splitlines():
          seed,raw,it,scale,checks=line.split();p=np.loadtxt(prefix+'_'+seed+'.txt'); l,rows=polish(p)
          record={'seed':int(seed),'uniform':float(raw),'iteration':int(it),'LP':l}
          if l is not None and l<best:best=l;bestrows=rows
          if l is not None and l<G:record['parser_sides']=routes(rows)
          rr.append(record)
      rec={**params,'verified_recoveries':sum('parser_sides' in rec and all(v is not None and float(v)<G for v in rec['parser_sides']) for rec in rr),'best_side':best if bestrows else None,'best_validated_sides':routes(bestrows) if bestrows else None,'best_witness':bestrows,'runs':rr}
      results.append(rec);print(params['n'],L,params['algorithm'],fc,K,rec['verified_recoveries'],rec['best_side'],flush=True)
      args.output.write_text(json.dumps({'metric_sha256':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703','algorithm_source':'https://arxiv.org/abs/1003.3301','records':results},indent=1))
if __name__=='__main__':main()
