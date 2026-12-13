"""Close the fixed sampled n=43 atlas compatibility problems where possible."""
import argparse, json,math
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from . import atlas as a
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--budget',type=int,default=80000)
    args=parser.parse_args()
    L=6.98;pt=43
    lib=a.polyominoes()
    cand=qmc.Sobol(d=10,scramble=True,seed=433253).random_base2(12)
    shapes=[]
    for ang in np.linspace(np.pi/4-.08,np.pi/4+.08,13):
        for name in ('box44','box54','bevel54','lug54','step53','corner53','diamond12'):
            v=a.tl(lib[name],0,L,(.5,.5),ang,False,None)
            if v is not None:shapes.append((v,name+'-center'))
    shapes.extend(a.arm(i,u,lib,L) for i,u in enumerate(cand))
    base=a.bank(L);i,j=a.graph(base,0.)
    result=dict(box=L,budget=args.budget,closed=0,nodes=0,unresolved=[],max_found=0,passing=[])
    for k,(p,name) in enumerate(shapes):
        if p is None:continue
        g=a.gap(p,p);np.fill_diagonal(g,1.)
        if np.min(g)<-2e-8:continue
        q,ii,jj=a.prefilt(base,i,j,np.min(a.gap(base,p),axis=1)>=-2e-8)
        if len(p)+len(q)<pt:result['closed']+=1;continue
        f,hit,nodes=a.graph_pick(q,ii,jj,pt-len(p),args.budget)
        result['nodes']+=nodes;c=len(f)+len(p)
        result['max_found']=max(c,result['max_found'])
        if c>=pt:result['passing'].append(dict(i=k,name=name,c=c,exact=a.proof(np.r_[p,f],Path(args.out).with_name(f'bound_{k}.csv'))))
        elif hit:result['unresolved'].append([k,name,c])
        else:result['closed']+=1
    print(json.dumps({k:v if k!='unresolved' else len(v) for k,v in result.items()}),flush=True)
    Path(args.out).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
