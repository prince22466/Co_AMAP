"""Recheck the frozen .02499 cover independently; no LP, fitting or optimizers."""
import csv, io, json, sys, itertools
from pathlib import Path
import numpy as np
from mpmath import mp
from carve import cliques, conflict_graph, get_donor, group, GRID, SRC, length, sha
mp.dps=65

def extract(src,o):
    p,digest=get_donor(src)
    z,i,j=conflict_graph(p,np.arange(SRC*4),length(p)-1,GRID[-1])
    A=cliques(len(z),i,j)
    y=np.load(o/'cover_0.02499.npz')['y']
    w=np.rint(y*7/1000000).astype('int64')
    assert w.sum()==7*529 and (w>=0).all() and (A.T@w>=7).all()
    rows=[[int(w[k]),*z[A.indices[A.indptr[k]:A.indptr[k+1]]].tolist()] for k in np.flatnonzero(w)]
    data=dict(denominator=7,source_sha=digest,cliques=rows)
    (o/'cliques.json').write_text(json.dumps(data,separators=(',',':'))+'\n')

def check(src,o):
    proof=json.loads((o/'cliques.json').read_text())
    raw=group(src,SRC)
    assert proof['source_sha']==sha(raw)
    d=sorted(csv.DictReader(io.StringIO(raw.decode())),key=lambda r:int(r['square_id']))
    rows=[tuple(mp.mpf(r[k]) for k in ('x','y','angle')) for r in d]
    co=[mp.cos(a) for x,y,a in rows]
    si=[mp.sin(a) for x,y,a in rows]
    h=[(abs(c)+abs(s))/2 for c,s in zip(co,si)]
    lo=[min(r[k]-v for r,v in zip(rows,h)) for k in (0,1)]
    t=max(max(r[k]+v for r,v in zip(rows,h))-lo[k] for k in (0,1))-1
    eps=mp.mpf('.02499')
    wall=mp.mpf('1e-8')
    poses={};excluded=[]
    for i,(x,y,a) in enumerate(rows):
        for bit in range(4):
            q=x-lo[0]-(bit%2),y-lo[1]-(bit//2)
            v=max(h[i]-min(q),max(q)+h[i]-t)
            if v>wall:excluded.append(v)
            else:poses[4*i+bit]=q
    cover={k:0 for k in poses}
    pairs=set();paid=0
    for weight,*clique in proof['cliques']:
        assert 0<weight<=proof['denominator'] and len(clique)==len(set(clique))
        paid+=weight
        for k in clique:cover[k]+=weight
        pairs.update(itertools.combinations(sorted(clique),2))
    minpen=mp.inf;selfid=0;weakid=0;exceptions=[]
    for a,b in sorted(pairs):
        i=a//4;j=b//4
        x=poses[a][0]-poses[b][0];y=poses[a][1]-poses[b][1]
        support=(1+abs(co[i]*co[j]+si[i]*si[j])+abs(si[i]*co[j]-co[i]*si[j]))/2
        span=max(max(abs(x*co[u]+y*si[u]),abs(y*co[u]-x*si[u])) for u in (i,j))
        pen=support-span
        if i==j:
            selfid+=1
            if pen<=eps:
                weakid+=1
                w=sum(w for w,*c in proof['cliques'] if a in c and b in c)
                exceptions.append(dict(id=i,phases=[a%4,b%4],weight=w,penetration=str(pen)))
        else:minpen=min(minpen,pen)
    assert minpen>eps and min(cover.values())>=proof['denominator']
    assert paid==529*proof['denominator']
    result=dict(options=len(poses),rejected_by_wall=len(excluded),min_wall_excess_rejected=str(min(excluded)),
        side=str(t),conflicts_used=len(pairs),same_id=selfid,same_id_relying_on_identity=weakid,
        min_different_id_penetration=str(minpen),min_coverage=min(cover.values()),total=paid,exceptions=exceptions,
        denominator=proof['denominator'],upper=paid//proof['denominator'],count_cliques=len(proof['cliques']),
        sha256=sha((o/'cliques.json').read_bytes()))
    print(result)
    (o/'audit.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    src=Path(sys.argv[1]);o=Path(sys.argv[2])
    if '--extract' in sys.argv:extract(src,o)
    check(src,o)
