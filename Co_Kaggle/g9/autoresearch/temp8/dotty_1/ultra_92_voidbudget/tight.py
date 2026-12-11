"""Refine only the predeclared unresolved cluster cells, no fitting."""
from collections import defaultdict
from pathlib import Path
import argparse, json,subprocess
from .voidbudget import bins
from .refit_gate import matrices, coherent, smarter
from .tri import baseread

def run(inp,angles,out,step=20000,nb=56,nodes=50000,layer='4'):
    known=json.loads(angles.read_text())[layer]
    todo=[r['ids'] for r in known
          if (v:=r['coherent'] or r['distinct_centers'])[0] is not None or v[2]]
    n,m,K,G,N,detail,s,origin,lo,hi=baseread(inp)[0]
    meta,P,Z=baseread(inp)
    root=out.parent
    pa=root/'atlas';pm=root/'anglematrix'
    for tool,exe in [('atlas.cpp',pa),('anglematrix.cpp',pm)]:
        subprocess.run(['g++','-O3','-std=c++17',str(Path(__file__).with_name(tool)),'-o',str(exe)],check=True)
    arcs=[a[:2] for a in bins(nb)]
    origin=lo//step*step
    g=(hi-origin+step-1)//step
    H=[sum(1<<j for j in c) for c in todo]
    text='\n'.join([f'{n} {nb} {int(layer)} {g} {N} 2 {step} {origin} {lo} {hi}']
                +[f'{x} {y} {t}' for x,y,t in P]
                +[f'{t} {q}' for t,q in arcs]
                +[str(len(H))]+[f'{x>>64} {x&((1<<64)-1)}' for x in H])+'\n'
    out.with_suffix('.in').write_text(text)
    R=subprocess.run([str(pa)],input=text,text=True,capture_output=True,check=True)
    out.with_suffix('.log').write_text(R.stderr)
    options=defaultdict(lambda:defaultdict(int))
    for L in R.stdout.splitlines():
        p=L.split();assert p[0]=='f'
        i,x,y,b=map(int,p[1:])
        options[i][x,y]|=1<<b
    REPORT=[]
    for i,c in enumerate(todo):
        poses=[(*xy,bm) for xy,bm in sorted(options[i].items())]
        matrix,adj=matrices(poses,step,arcs,pm)
        print(c,len(poses),sum(d.bit_count() for d in adj)//2,flush=True)
        r,nodes1,hit=smarter(adj,int(layer)+1,nodes)
        row=dict(ids=c,step=step/1e6,bins=nb,centers=len(poses),edges=sum(d.bit_count() for d in adj)//2,
                 distinct_centers=[r,nodes1,hit],coherent=None)
        if r is not None or hit:
            M,_=matrices(poses,step,arcs,pm,full=True)
            z,st,eh=coherent(poses,M,adj,int(layer)+1,nodes)
            row['coherent']=[z,st,eh]
            if z:
                row['example_unresolved_option']=[[[origin/1e6+(poses[i][0]+.5)*step/1e6,
                                                         origin/1e6+(poses[i][1]+.5)*step/1e6],
                                                         arcs[t][0]/1e6] for i,t in z]
        REPORT.append(row);out.write_text(json.dumps(REPORT,indent=2)+'\n')
        print(row,flush=True)
    return REPORT

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("input",type=Path);a.add_argument("angles",type=Path)
    a.add_argument("output",type=Path);a.add_argument('--step',type=int,default=20000);a.add_argument('--bins',type=int,default=56)
    a.add_argument('--nodes',type=int,default=50000);a.add_argument('--layer',default='4')
    z=a.parse_args();run(z.input,z.angles,z.output,z.step,z.bins,z.nodes,z.layer)
if __name__=='__main__':main()
