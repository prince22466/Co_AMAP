"""Stress-targeted release at six vacancy ports; exact layout check before fit."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .grammar import N,WIDTH,AMP_MAX,PATTERNS,Grammar,row_data,minamp,close,stats
from ..ultra_318.strike import fold,verts,sat_pairs,validate

def local(g,holes):
    E=g.ee;center=(g.ij[E[:,0]]+g.ij[E[:,1]])*.5
    disabled=[]
    for h in holes:
        cost=np.sum(abs(center-np.asarray(h)),axis=1)
        for ax in (0,1):
            order=np.argsort(np.where(E[:,2]==ax,cost,1e6))
            disabled.append(next(int(i) for i in order if i not in disabled))
    return disabled

def derive(g,T):
    active=np.arange(len(g.ee));order=[];records=[]
    for k in range(24):
        r=Grammar(g.ij,g.q,g.ee[active],14.)
        slack,w,x,_=r.stress(T)
        i=int(np.argmax(w[:len(active)]))
        start=int(active[i]);e=g.ee[start];order.append(start)
        records.append(dict(step=k,slack=slack,edge=start,weight=float(w[i]),
                 physical_labels=g.ij[e[:2]].tolist(),axis=int(e[2])))
        active=np.delete(active,i)
    return order,records

def candidate_subset(P,L):
    q=P.copy();q[:,:2]=L/2+(q[:,:2]-L/2)*(1+8e-7)
    a=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=a.T
    z=sat_pairs(q,q,i,j)
    bad=[set() for _ in range(len(P))]
    for x,y in a[z<4e-8]:bad[int(x)].add(int(y));bad[int(y)].add(int(x))
    remain=set(range(len(P)))
    while any(bad[i0]&remain for i0 in remain):
        best=max(remain,key=lambda i0:(len(bad[i0]&remain),-i0))
        remain.remove(best)
    q=q[sorted(remain)]
    box=verts(q).reshape(-1,2)
    q[:,:2]+=.5*(L-box.max(axis=0)-box.min(axis=0))
    return q

def inventory(g,t):
    T=fold(g.angle(t)[0]);f=np.cos(T)+np.sin(T)
    return dict(tilted=int(np.sum(T>1e-9)),above30=int(np.sum(T>np.pi/6)),above35=int(np.sum(T>35*np.pi/180)),
        mean_abs_deg=float(np.rad2deg(T).mean()),total_chord_credit=float(np.sum((f-1)/(f+1))))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('screen',type=Path);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    records=json.loads(args.screen.read_text())
    seen=set();cases=[]
    for r in sorted(records,key=lambda q:-q['best_sample_slack']):
        if r['pattern'] in seen:continue
        seen.add(r['pattern']);cases.append(r)
        if len(cases)>=3:break
    results=[];best={};members={}
    for record in cases:
        orig=row_data(record,14.);amp=record['best_lambda']
        guided,stress=derive(orig,amp)
        R=dict(meta=record,stress_switch_sequence=stress,trials=[])
        for name,removed in [('vacancy_local12',local(orig,PATTERNS[record['pattern']])),('stress_12',guided[:12]),('stress_24',guided)]:
            E=np.delete(orig.ee,removed,axis=0)
            for L in WIDTH:
                g=Grammar(orig.ij,orig.q,E,L);lo=minamp(g.q,L)
                t=[float(x) for x in np.linspace(lo,AMP_MAX,7)]
                sample=[(a,g.stress(a)[0]) for a in t]
                b=max(sample,key=lambda x:x[1]);e=dict(name=name,L=L,removed=removed,grid=sample,bearing_inventory=inventory(g,b[0]),diagnostics=[])
                if b[1]>=1e-8:
                    for T,s in sample:
                        if s<1e-8:continue
                        by_wall=Grammar(orig.ij,orig.q,E,L-2e-4)
                        P=by_wall.pull(T)
                        if P is None:continue
                        S=stats(P,by_wall.L)
                        # This is an actual subset construction of the
                        # relaxed centers, not a fractional axis count.
                        LL=13.99995 if L==14. else L
                        q=candidate_subset(P,LL);X=verts(q).reshape(-1,2)
                        W=dict(amplitude=T,relaxation_slack=s,constructive_wall=by_wall.L,raw=S,checked_subset=len(q),subset_measured_width=float(np.max(np.ptp(X,axis=0))))
                        e['diagnostics'].append(W)
                        if X.min()>=0 and X.max()<=LL:
                            if L not in best or len(q)>best[L][0]:
                                best[L]=(len(q),q,LL)
                                members[L]=dict(pattern=record['pattern'],field=record['field'],owner=record['owner'],arc=T,mode=name)
                print(record['pattern'],name,L,round(b[1],6),[(q['raw']['overlaps'],q['checked_subset']) for q in e['diagnostics']],flush=True)
                R['trials'].append(e)
        results.append(R)
    cert={}
    for L,(n,q,wall) in best.items():
        w=validate(out,q,n,wall)
        w['provenance']=members[L];cert[str(L)]=w
    (out/'report.json').write_text(json.dumps(dict(results=results,best_actual=cert),indent=2)+'\n')
if __name__=='__main__':main()
