"""Audit each physical glue and a continuous strike-based necessary inventory."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from ..ultra_58_crossweave.receipt import audit
from .corners import S,H,PAD,V20

def union_line(x,T,tiles):
    a=[(0.,max(0.,T-x))]
    for lo,hi in tiles:
        l=max(0.,T-x,x-hi); r=min(T+S-x,x-lo)
        if l<r:a.append((l,r))
    a.sort();out=[];p,q=a[0]
    for u,v in a[1:]:
        if u>q+1e-12:out.append(q-p);p=u;q=v
        else:q=max(q,v)
    out.append(q-p)
    return sum(out),sum(math.floor(u+2e-8) for u in out)

def screen(T,dx,shape):
    # For upper bounds enlarge the optional recesses to full old cell
    # spans including their tiny gaps. Merge only adjacent cells, never
    # bridge a retained column. The guard avoids rounding ties downward.
    q=[]
    for j in shape:
        if q and q[-1][-1]==j-1:q[-1].append(j)
        else:q.append([j])
    floats=[[dx-S*max(t)*(1+PAD)-H-2e-8,dx-S*min(t)*(1+PAD)+H+2e-8] for t in q]
    n=11+len(shape);xbest=None;cbest=None;g=np.random.default_rng(47092)
    for axis in (0,1):
        a=floats if axis==0 else [[-v,-u] for u,v in floats]
        width=max([T]+[.5*(T+S+v) for u,v in a])
        assert width<6.
        deficit=6-width
        # Ten deterministic near-outer cuts plus 160 phase controls.
        trials=[]
        for j in range(6):
            s=np.ones(6)*2e-5;s[j]+=deficit-s.sum()
            if np.all(s<1.):trials.append(s)
        trials.extend(g.dirichlet(np.ones(6)*.8,size=160)*deficit)
        for t in trials:
            if min(t)<=0 or max(t)>=1:continue
            X=np.cumsum(1.-t)[:-1]
            assert max(np.diff(np.r_[0.,X,width]))<1
            L,C=np.array([union_line(v,T,a) for v in X]).sum(axis=0)
            if xbest is None or L<xbest[0]:xbest=(float(L),axis,X.tolist())
            if cbest is None or C<cbest[0]:cbest=(int(C),axis,X.tolist())
    credit=(S-1)/(S+1)
    # For max gap<1, a unit tile contributes >=2/(1+w) over all
    # strikes, with w=|cos θ|+|sin θ|. Upright contributes >=1.
    k=max(0,math.ceil((n-xbest[0]-3e-7)/credit))
    return dict(n_target=n,axis_cap=cbest[0],axis_certificate=cbest,
                length_budget=xbest[0],length_certificate=xbest,required_non_upright=k)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();R=args.run
    p=R/'report.json';D=json.loads(p.read_bytes())
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    b=D['control'];B=audit(R/b['file'],max(x['wall_max'] for x in b['routes'].values())+4e-10)
    Z=[]
    for q in D['records']:
        L=q['width'];m=[]
        for k,r in enumerate(q['records']):
            w=r['witness'];folder=R/f'{L:.5f}_{k//8}_{k%8}'
            y=audit(folder/w['file'],L)
            assert y['n']==89+2*(r['replacement']-r['plant']) and y['n']==w['n']
            s=screen(r['T'],r['dx'],r['shape'])
            m.append(dict(shape=r['shape'],T=r['T'],dx=r['dx'],pool=r['pool'],
                          actual=r['replacement'],side=y['side'],witness=w['file'],**s))
        Z.append(dict(width=L,actual=q['largest'],tested=len(m),cases=m))
    (R/'audit.json').write_text(json.dumps(dict(baseline=B,records=Z,
      ledger_sha=hashlib.sha256(p.read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':main()
