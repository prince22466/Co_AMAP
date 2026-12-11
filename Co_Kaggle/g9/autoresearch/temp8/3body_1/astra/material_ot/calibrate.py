from ot import *
import json,sys
def run():
 # Asymmetric cold perturbation of two coincident patches in empty rectangle.
 q=np.array([[1.25,1.25,.25],[1.28,1.27,-.15]]);out={};L=2.8
 for t in (False,True):
  a,b,h=ot(q,L,11,inject=t,schedule=(3,4,5,6),steps=10);out[str(t)]={'initial':sat(q),'post':sat(a),'history':h,'poses':a.tolist()}
 print('alias control',[(k,v['post'])for k,v in out.items()],flush=True);Path('alias.json').write_text(json.dumps(out,indent=2))
 for n,L in [(11,3.98),(18,4.98)]:
  results=[];best={}
  for seed in range(6):
   q=start(n,L,seed+231)
   for arm in ['near','inject']:
    a,b,tr=ot(q,L,seed+803,inject=(arm=='inject'),schedule=(3,3,4,4,5,5),steps=7);z=repair(a,L);w=fixed(z,L) 
    # If gate misses, retain a legal full-count diagnostic, never claim relaxed geometry.
    narrow=w is not None
    if w is None:w=fixed(z,L+1.5,trust=1.5)
    sd=None if w is None else float(max(sides(w)))
    results.append(dict(seed=seed+231,arm=arm,history=tr,post_ot=sat(a),post_repair=sat(z),side=sd,gate=narrow))
    if sd is not None and sd<best.get(arm,100):best[arm]=sd;np.savetxt(f'n{n}_{arm}.csv',w,delimiter=',',comments='',header='x,y,angle',fmt='%.17g')
   print('cold',n,seed,best,flush=True)
  Path(f'r{n}.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
