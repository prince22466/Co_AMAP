"""Finite exact center and full-bearing clique preflight for 2->3 S13 releases."""
from collections import defaultdict
import argparse, itertools, json, math
from pathlib import Path
from .voidbudget import U, wn, many, index

def baseread(inp):
    A=[list(map(int,l.split())) for l in inp.read_text().splitlines()]
    n,m,K,G,N,detail,s,origin,lo,hi=A[0]
    return (n,m,K,G,N,detail,s,origin,lo,hi), A[1:1+n], A[1+n:1+n+m]

def capread(path,selected,bearing):
    chosen=set(itertools.chain.from_iterable((0,1<<i,1<<j,(1<<i)|(1<<j)) for i,j in selected))
    W=defaultdict(lambda:defaultdict(int))
    for line in path.read_text().splitlines():
        # If bearings are requested, ignore the coarse p union.
        p=line.split()
        if p[0]!=('b' if bearing else 'p'):continue
        hi,low=map(int,p[-2:])
        mask=(hi<<64)|low
        if mask not in chosen:continue
        x,y=map(int,p[1:3])
        W[mask][x,y] |= (1<<int(p[3])) if bearing else 1
    return W

def rowconflict(p,q,step):
    return sum(((abs(i-j)+1)*step)**2 for i,j in zip(p,q)) < U*U

def centergraph(pts,step):
    adj=[0 for i in range(len(pts))]
    for j in range(len(pts)):
        pj=pts[j]
        for i in range(j):
            if not rowconflict(pj,pts[i],step):
                adj[i]|=1<<j
    return adj

def triples(adj):
    for i,ai in enumerate(adj):
        for j in many(ai):
            j=index(j)
            for k in many(ai&adj[j]):yield i,j,index(k)

def early_cover(selected,W,step,max_enum=100000):
    D={}
    for i,j in selected:
        vals=defaultdict(int)
        for t in (0,1<<i,1<<j,(1<<i)|(1<<j)):
            for xy,bm in W[t].items():vals[xy]|=bm
        pts=sorted(vals)
        adj=centergraph(pts,step)
        Z=[]
        for tri in triples(adj):
            Z.append(tri)
            if len(Z)>=max_enum:break
        D[(i,j)]=(pts,Z,vals)
    return D

def satplanes(arcs):
    Q=[]
    for ti,(t,s) in enumerate(arcs):
        a,b,d=wn(t)
        q=[]
        for tj,(t2,s2) in enumerate(arcs):
            e,f,g=wn(t2)
            v=abs(a*e+b*f)+abs(a*f-b*e)
            l=d*g
            q.append(((a,b,g,s*l+s2*v),(-b,a,g,s*l+s2*v),
                      (e,f,d,s2*l+s*v),(-f,e,d,s2*l+s*v)))
        Q.append(q)
    return Q

def binrel(pts,vals,a,b,planes,step):
    pt1,pt2=pts[a],pts[b]
    x,y=[(t-r)*step for r,t in zip(pt1,pt2)]
    out={}
    for i in many(vals[pt1]):
        r=0
        pi=planes[index(i)]
        for j in many(vals[pt2]):
            if any(2*(abs(a*x+b*y)+step*(abs(a)+abs(b)))*d>=h for a,b,d,h in pi[index(j)]):
                r|=j
        if r:out[i]=r
    return out

def full(pts,tris,vals,plane,step):
    mm={}
    examined=0
    for A,B,C in tris:
        def maybe(i,j):
            k=(i,j)
            if k not in mm:
                mm[k]=binrel(pts,vals,i,j,plane,step)
            return mm[k]
        m=maybe(A,B)
        if not m:continue
        q=maybe(A,C)
        if not q:continue
        r=maybe(B,C)
        if not r:continue
        for i,j in m.items():
            ki=q.get(i,0)
            if not ki:continue
            for h in many(j):
                z=ki&r.get(h,0)
                if z:
                    return [A,B,C,index(i),index(h),index(z&-z)],len(mm),examined
        examined+=1
    return None,len(mm),examined

def run(inp,receipt,out,quick=False):
    meta,P,arcs=baseread(inp)
    n,m,K,G,N,detail,step,origin,_,_=meta
    Z=json.loads(receipt.read_text())
    case=next(z for z in Z['cases'] if z['n']==n)
    main=case['geometry']
    # Unlisted near pairs used only if the underlying area proof flagged
    # them as viable, otherwise all bound-open pairs are recomputed by
    # reading the full explicit list saved by voidbudget.
    selected=main['layers'][2].get('open_ids',
        [r['ids'] for r in main['layers'][2]['best'] if r.get('gridcover',0)>=3 and r['reachable_gap_area']>=1.])
    print('checking',len(selected),'pairs',flush=True)
    bymask=capread(inp.with_suffix('.txt'),selected,not quick)
    D=early_cover(selected,bymask,step)
    R=[]
    plane=satplanes(arcs)
    for S,(pts,Z,vals) in D.items():
        diag=dict(ids=list(S),candidate_centers=len(pts),disk_triangles_bound=min(len(Z),100000))
        if not quick:
            lead,queries,worked=full(pts,Z,vals,plane,step)
            diag.update(examined=worked,queries=queries,
                        closed=lead is None and len(Z)<100000)
            if lead:
                diag['example_unresolved_option']=[[[origin/U+(x+.5)*step/U,origin/U+(y+.5)*step/U],arcs[t][0]/U]
                  for (x,y),t in zip([pts[k] for k in lead[:3]],lead[3:])]
        R.append(diag)
        print(diag,flush=True)
    out.write_text(json.dumps(R,indent=2)+'\n')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('input',type=Path);a.add_argument('primary',type=Path)
    a.add_argument('output',type=Path);a.add_argument('--quick',action='store_true');z=a.parse_args()
    run(z.input,z.primary,z.output,z.quick)
if __name__=='__main__':main()
