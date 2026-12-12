"""Finite angle-consistent SAT clique preflight; never moves a tile."""
from pathlib import Path
from collections import defaultdict
import argparse, itertools, json, subprocess
from .tri import baseread
from .clique import check, smarter
from .voidbudget import active_subs, many, index

def domains(path,selected,bearing=True):
    chosen=set()
    for S in selected:
        x=S
        while True:
            chosen.add(x)
            if not x:break
            x=(x-1)&S
    W=defaultdict(lambda:defaultdict(int))
    for line in path.open():
        p=line.split()
        if p[0]!=('b' if bearing else 'p'):continue
        hi,low=map(int,p[-2:])
        mask=(hi<<64)|low
        if mask not in chosen:continue
        x,y=map(int,p[1:3])
        W[mask][x,y] |= (1<<int(p[3])) if bearing else 1
    return W

def matrices(poses,step,arcs,program,full=False):
    inp="\n".join([f"{len(arcs)} {len(poses)} {step} {int(full)}"]+[f"{x} {y}" for x,y in arcs]
                  +[f"{x} {y} {t}" for x,y,t in poses])+'\n'
    val=subprocess.run([str(program)],input=inp,capture_output=True,check=True,text=True)
    matrix={}
    adj=[0 for i in poses]
    for row in val.stdout.splitlines():
        p=[int(z) for z in row.split()];i,j=p[:2]
        if full:matrix[i,j]={t:k for t,k in zip(p[2::2],p[3::2])}
        adj[i]|=1<<j;adj[j]|=1<<i
    return matrix,adj

def coherent(poses,matrix,adj,K,limit=4000):
    n=len(poses)
    # Symmetric pair constraint not expanded to all N×m if one never enters
    # a candidate graph clique. Algorithm branches in increasing center ID.
    initial={i:r[2] for i,r in enumerate(poses)}
    nodes=0
    hit=False
    def search(F,stack):
        nonlocal nodes,hit
        if len(F)+len(stack)<K:return None
        if len(stack)==K:return stack
        nodes+=1
        if nodes>=limit:hit=True;return None
        if len(F)<260:
            P=0;limit_cp=K-len(stack)
            for i in F:P|=1<<i
            # Cheap deterministic greedy coloring exact upper on remaining
            # distinct-center clique count; no angular assignment assumed.
            cc=0
            while P and cc<limit_cp:
                todo=P;cc+=1
                while todo:
                    t=todo&-todo
                    P^=t
                    todo&=~(adj[index(t)]|t)
            if not P and cc<limit_cp:return None
        keys=list(F)
        for ii,i in enumerate(keys):
            rr=F[i]
            if len(keys)-ii+len(stack)<K:break
            base=[(j,matrix.get((i,j))) for j in keys[ii+1:] if (i,j) in matrix]
            if len(base)+1+len(stack)<K:continue
            for z in many(rr):
                b=index(z)
                N={}
                for j,rels in base:
                    A=rels.get(b,0)&F[j]
                    if A:N[j]=A
                if len(N)+len(stack)+1<K:continue
                l=search(N,stack+[(i,b)])
                if l is not None:return l
                if hit:return None
        return None
    r=search(initial,[])
    return r,nodes,hit

def run(inp,receipt,out,per_layer=25,kmin=3,kmax=5,nodes=4000):
    meta,P,arcs=baseread(inp)
    n,m,K,G,N,detail,step,origin,_,_=meta
    assert detail==1
    case=next(z for z in json.loads(receipt.read_text())['cases'] if z['n']==n)
    main=case['geometry']
    layers={}
    for k in range(kmin,kmax+1):
        row=next(q for q in main['layers'] if q['k']==k)
        selections=row.get('all_open') or row['top_open']
        selections=selections[:per_layer]
        layers[k]=[(x['ids'],sum(1<<j for j in x['ids'])) for x in selections]
    add=case['target']-n
    W=domains(inp.with_suffix('.txt'),[m for L in layers.values() for _,m in L])
    program=out.parent/'anglematrix'
    subprocess.run(['g++','-O3','-std=c++17',str(Path(__file__).with_name('anglematrix.cpp')),'-o',str(program)],check=True)
    results={}
    for k,S in layers.items():
        reports=[]
        for ids,mask in S:
            cells=defaultdict(int)
            for M in active_subs(mask,W):
                for xy,bm in W[M].items():cells[xy]|=bm
            poses=[(*xy,bm) for xy,bm in sorted(cells.items())]
            matrix,adj=matrices(poses,step,arcs,program)
            r,st,hit=smarter(adj,k+add,nodes)
            diag=dict(ids=ids,centers=len(poses),pair_relations=sum(a.bit_count() for a in adj)//2,
                      distinct_centers=[r,st,hit],coherent=None)
            if r is not None or hit:
                matrix,_=matrices(poses,step,arcs,program,full=True)
                z,es,eh=coherent(poses,matrix,adj,k+add,nodes)
                diag['coherent']=[z,es,eh]
                if z:
                    diag['example_unresolved_option']=[[[origin/1e6+(poses[i][0]+.5)*step/1e6,
                                                         origin/1e6+(poses[i][1]+.5)*step/1e6],
                                                         arcs[t][0]/1e6] for i,t in z]
            reports.append(diag)
            print(k,diag,flush=True)
        results[k]=reports
        out.write_text(json.dumps(results,indent=2)+'\n')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('input',type=Path);a.add_argument('primary',type=Path)
    a.add_argument('output',type=Path);a.add_argument('--per-layer',type=int,default=5)
    a.add_argument('--kmin',type=int,default=3);a.add_argument('--kmax',type=int,default=5)
    a.add_argument('--nodes',type=int,default=4000)
    z=a.parse_args()
    run(z.input,z.primary,z.output,z.per_layer,z.kmin,z.kmax,z.nodes)
if __name__=='__main__':main()
