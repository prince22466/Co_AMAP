"""One matched legal, full-angle trust-region finish of the two clean-start partners."""
from pathlib import Path
import numpy as np,sys,json
from fit import save,base,scores,relations
from slp import Sym,local
from screen import ctr
from transfer import read,length
from refit import separating_axes
def main(o,mode):
 z=json.loads((o/'symbolic.json').read_text());ii,jj,ww=relations(base(z['485']),scores(z['442']['contact_histogram'],z['485']['contact_histogram']))
 p=ctr(read(o/f'final_{mode}_0.csv',[530])[530]);s=Sym(p,np.arange(len(p)),False)
 def graph(q):
  u,h=separating_axes(q,ii,jj);gg=np.sum((q[ii,:2]-q[jj,:2])*u,axis=1)-h
  T=[1e-5,.01];return dict(edges=len(ii),actual_tight=[int(sum(abs(gg)<v)) for v in T],frame_tight=[int(sum((abs(gg)<v)&(jj>=485))) for v in T])
 # Recenter before EVERY trust step. Any infeasibility or widening keeps previous true layout.
 hist=[];start=graph(p);tape=[.023]*4+[.011]*5+[.0045]*4+[.002]*4+[.0007]*3+[.00022,.00007,.00002]
 for a in tape:
  w=local(ctr(p),s,a);new=length(w) if w is not None else None
  if new is not None and new<length(p)-2e-10:p=w
  hist.append(None if new is None else float(new))
 res=save(p,o,f'polished_{mode}.csv');r=dict(true_initial=start,true_final=graph(p),schedule=tape,trial_widths=hist,output=res);(o/f'finish_{mode}.json').write_text(json.dumps(r,indent=2));print(mode,res['v20']['decimal']['side'],r['true_final'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
