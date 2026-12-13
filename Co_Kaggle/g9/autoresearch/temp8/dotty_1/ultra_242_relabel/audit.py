"""Recompute the hull supports and all learned geometric contradictions."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..ultra_58_crossweave.receipt import audit
from .relabel import BASE,V20,EPS,L,around,twist,graph_for

T=np.longdouble
def bound(p,q,l,h,u):
    a=T(p[2]);b=T(q[2]);pi=T('3.141592653589793238462643383279502884')
    ns=np.array([(np.cos(t),np.sin(t)) for t in (a,a+pi/2,b,b+pi/2)],dtype=T)
    ns=np.r_[ns,-ns]
    L0=np.asarray(l,dtype=T);H0=np.asarray(h,dtype=T);u=np.asarray(u,dtype=T)
    W=np.array([[L0[0],L0[1]],[H0[0],L0[1]],[H0[0],H0[1]],[L0[0],H0[1]]],dtype=T)
    h0=(1+abs(np.sin(a-b))+abs(np.cos(a-b)))/2-4*T(EPS)
    max_=T('-inf')
    for s in ns:
        z=W@s-h0
        K=W[z>=0]
        if len(K):max_=max(max_,max(K@u))
        for i,j in zip(range(4),(1,2,3,0)):
            if (z[i]>=0)!=(z[j]>=0):
                p0=W[i]+(W[j]-W[i])*z[i]/(z[i]-z[j])
                max_=max(max_,p0@u)
    return max_

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);args=a.parse_args();R=args.root
    f=Path('submission_13.csv')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:around(np.asarray(p,float),L) for n,p in groups(f) if n in (238,239,240)}
    S=json.loads((R/'run/report.json').read_text());B=json.loads((R/'learn/report.json').read_text())
    own=audit(R/'run/own'/S['own']['file'],L);prim=audit(R/'run'/S['best']['path'],L)
    C=audit(R/'run'/S['control']['witness']['file'],3.16)
    assert own['n']==prim['n']==240 and C['n']==9
    asserts=0;min_gap=1.;min_support=1.;labels=[]
    for q in B['profiles']:
        z=q['registration'];aa,bb=z['donors'];rr=z['radius']
        G=graph_for(D[aa],twist(D[bb],L,z['d4'],z['shift']),L,rr)
        All,L0,H0=G[1:4]
        for x in q['attempts']:
            u=x['outer']
            if u['reason']!='certified relaxed SAT conflict':continue
            i=np.asarray(x['chosen_pool_labels'],int)
            P,lo,hi=All[i],L0[i],H0[i]
            w=np.zeros(2*len(i),dtype=T);rhs=T(0.);ids=set()
            for s in u['rows']:
                j=np.array(s['indices'],int)
                v=np.array(s['numerics'],dtype=T);d=T(s['dual']);c=T(s['rhs'])
                a,b=sorted(set(j//2));ids.update((a,b))
                u0=np.zeros(2,dtype=T);u1=np.zeros(2,dtype=T)
                np.add.at(u0,j[j//2==a]%2,v[j//2==a])
                np.add.at(u1,j[j//2==b]%2,v[j//2==b])
                assert np.max(abs(u0+u1))<1e-14 and d>=0
                t=bound(P[a],P[b],lo[b]-hi[a],hi[b]-lo[a],u1)
                assert t<c-2.e-8
                if np.isfinite(t):min_support=min(min_support,float(c-t))
                np.add.at(w,j,d*v);rhs+=d*c
                asserts+=1
            g=np.minimum(w*lo.ravel().astype(T),w*hi.ravel().astype(T)).sum()-rhs
            assert g>1.5e-6 and abs(float(g)-u['margin'])<1e-9
            assert sorted(ids)==u['labels']
            min_gap=min(min_gap,float(g));labels.append(len(ids))
    assert len(labels)==30 and len(S['preflight'])==477
    counts={n:dict(collections.Counter(
               str((r.get('physical',{}).get('status'),r.get('physical',{}).get('mip_status')))
               for r in S['records'] if r['target']==n)) for n in (240,241,242)}
    out=dict(own=own,highest_constructed=prim,planted=C,models=len(S['preflight']),physical_attempts=counts,
       original_static_cap=max(r['nominal_count']for r in S['preflight']),
       max_relaxed=max(r['mobile_cap']for r in S['preflight']),
       pair_gate_exclusions=sum(r['mobile_cap']<242 for r in S['preflight']),
       learned_cuts=len(labels),learned_support_lengths=labels,checked_hull_inequalities=asserts,
       minimum_support_margin=min_support,minimum_conflict_margin=min_gap,
       sha={k:hashlib.sha256((R/k/'report.json').read_bytes()).hexdigest() for k in ('run','learn')})
    (R/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:out[k] for k in ('learned_cuts','checked_hull_inequalities','minimum_support_margin','minimum_conflict_margin')},flush=True)

if __name__=='__main__':main()
