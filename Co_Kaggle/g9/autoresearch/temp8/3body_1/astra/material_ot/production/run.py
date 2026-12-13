"""One fixed production protocol, same cold start seed, wall, quadrature and cleanup in each arm."""
from pathlib import Path
import sys,json,time,csv
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from ot import *
L=5.993;N=31
def run():
 rr=[];clock=time.time()
 for seed in range(6):
  q=start(N,L,231+seed)
  for arm in ['near','inject']:
   best,last,hist=ot(q,L,803+seed,inject=arm=='inject',schedule=(3,3,4,4,5,5),steps=7);out=repair(best,L,250);w=None;gate='unresolved'
   for gate,wall,trust in [('predeclared',L,.50),('below_S13',5.9999996,.50),('diagnostic',7.493,1.50)]:
    w=fixed(out,wall,trust)
    if w is not None:break
   z=dict(seed=seed+231,arm=arm,start=[float(x)for x in sat(q)],history=hist,post_OT=list(sat(best)),post_common_repair=list(sat(out)),gate=None if w is None else gate)
   if w is not None:
    f=f'{arm}_{seed}.csv';np.savetxt(f,w,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');z.update(file=f,full_side=float(max(sides(w))))
   rr.append(z);Path('raw.json').write_text(json.dumps(rr,indent=2));print(seed,arm,z.get('full_side'),z['gate'],round(time.time()-clock,1),flush=True)
if __name__=='__main__':run()
