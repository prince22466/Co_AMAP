"""Deficit frontier and guarded exact readback on frozen S13 material."""
from argparse import ArgumentParser
import itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.score_official import load_sides,file_hash
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes
from .screen import PIN,SIDES,extract,describe,without,structure,select_window,narrow,MIN_EDGE,DENOM,DELTA,RADIUS,width

MISS=4
RETAIN=.91
RELAX_WIDTHS=(.02,.04,.065)
NPROOF=8

def side_or_null(a):
    s=[v['side']for v in a.values()];return max(map(float,s))if all(s)else None
def crop_audit(D,I,W):
    raw=[D['raw'][int(i)]for i in I]
    n=len(raw);s=routes(n,raw)
    if side_or_null(s) is not None:
        return dict(routes=s,side=side_or_null(s),four_routes_fit_test=side_or_null(s)<=W,transport_guard=0)
    # This is an outward numeric parser guard only. Baseline positions and
    # every source matching decision are untouched. Guard rejects if oversize.
    P=D['p'][I].copy();P[:,:2]-=P[:,:2].mean(0);P[:,:2]*=1+7e-8
    u=routes(n,[tuple(format(x,'.17g')for x in r)for r in P])
    return dict(raw_routes=s,routes=u,side=side_or_null(u),four_routes_fit_test=side_or_null(u)is not None and side_or_null(u)<=W,
                transport_guard=7e-8)

def dview(m,v):
    I,o,l,F=v
    return dict(n=m,count=len(I),lowerleft=o,events=l,labels=I.astype(int).tolist(),
        graph=[without(x)for x in F])

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("sides",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    D=z.out;D.mkdir(parents=True,exist_ok=True)
    assert file_hash(z.baseline)==PIN and file_hash(z.sides)==SIDES
    base=load_sides(z.sides);Z=extract(z.baseline);A=[];R=[];tot=0
    count_pairs=[];rich_pairs=[]
    for n,P in Z.items():
        if n<32:continue
        L=float(base[n]);W=L-DELTA
        if W<math.sqrt(n):continue
        tot+=1
        I=[]
        for m in range(n-RADIUS,n+RADIUS+1):
            if m not in Z or m==n or m<n-MISS:continue
            u=Z[m];x,o,t=select_window(u['p'],W)
            if len(x)<n-MISS:continue
            F=[describe(u['p'],x,u['E'],u['g'],a)for a in DENOM]
            I.append((m,(x,o,t,F)))
        for (u,p),(v,q)in itertools.combinations(I,2):
            c=[len(p[0]),len(q[0])];m=max(n-i for i in c);d=sum(n-i for i in c)
            F=p[3]+q[3];ret=min(t['retained_fraction']for t in F)
            A0=structure(p[3],q[3]);good=all(x['stable_heterogeneous']for x in A0)
            cnt=dict(n=n,incumbent=L,scan_side=W,counts=c,donor_pair=[u,v],max_missing=m,total_missing=d,minimum_contact_retention=ret,
                    topology_gate=good,structural_difference=A0)
            count_pairs.append(cnt)
            if ret>=RETAIN and good:
                rich_pairs.append((cnt,p,q))
        for d in RELAX_WIDTHS:
            edges=[];raw=[]
            for m in range(n-RADIUS,n+RADIUS+1):
                if m not in Z or m==n or m<n-1:continue
                u=Z[m];x,o,t=select_window(u['p'],W+d)
                if len(x)<n-1:continue
                raw.append(m)
                F=[describe(u['p'],x,u['E'],u['g'],a)for a in DENOM]
                if min(y['retained_fraction']for y in F)<MIN_EDGE:continue
                edges.append((m,(x,o,t,F)))
            if len(edges)>1:
                for (u,p),(v,q)in itertools.combinations(edges,2):
                    A0=structure(p[3],q[3])
                    if not all(x['stable_heterogeneous']for x in A0):continue
                    R.append(dict(n=n,width_beyond_gate=d,relaxed_test_side=W+d,nominal_test_side=W,
                                  donor_pair=[dview(u,p),dview(v,q)],structural_difference=A0))
    def rank(r):
        return r['max_missing'],r['total_missing'],-r['minimum_contact_retention'],r['n']
    raw=sorted(count_pairs,key=rank)
    rich=sorted(rich_pairs,key=lambda x:rank(x[0]))
    RL=[]
    for a,p,q in rich[:NPROOF]:
        u,v=a['donor_pair'];W=a['scan_side'];n=a['n']
        r=[]
        for m,j in ((u,p),(v,q)):
            d=dview(m,j)
            d['exact_crop_check']=crop_audit(Z[m],j[0],W)
            d['minimum_width_to_n_minus_one']=narrow(Z[m]['p'],n-1,W)
            d['minimum_width_to_n']=narrow(Z[m]['p'],n,W)
            d['max_sampled_crop_contact_edges_lost']=[int((Z[m]['g']<=e).sum())-sum(g['edge_classes'])for e,g in zip(DENOM,j[3])]
            r.append(d)
        RL.append({**a,'donor_detail':r})
    def Rkey(x):
        return x['width_beyond_gate'],-min(t['wl_tv']for t in x['structural_difference']),x['n']
    R.sort(key=Rkey)
    summaries={}
    for d in RELAX_WIDTHS:
        C=[r for r in R if r['width_beyond_gate']==d]
        summaries[str(d)]=dict(pairs=len(C),n_unique=len({x['n']for x in C}),samples=C[:3])
    stage=dict(scope='Unchanged preregistered pass gate, deficit-width sensitivity reported as diagnostic only. No fit or claimed successful target.',
       no_override=True,tested_n=tot,sensitivity_max_missing=MISS,sensitivity_min_contact_retention=RETAIN,pairs_within_four_actual_missing=len(raw),
       within_four_and_heterogeneous_with_contact_retention=len(rich),closest_measured_density=raw[:12],
       top_structural_alternates_exact_source_audits=RL,relaxed_width_sensitivity=summaries)
    (D/'frontier.json').write_text(json.dumps(stage,indent=2)+'\n')
    print(tot,len(raw),len(rich),[(d,v['pairs'])for d,v in summaries.items()],flush=True)
    for r in RL:
        print(r['n'],[(x['n'],x['count'],x['minimum_width_to_n_minus_one'],x['minimum_width_to_n'],x['exact_crop_check']['four_routes_fit_test'])for x in r['donor_detail']],
              'need',r['max_missing'],'retention',r['minimum_contact_retention'],
              'WL',[x['wl_tv']for x in r['structural_difference']],flush=True)
    for d,q in summaries.items():
        print('relax',d,[(r['n'],[(x['n'],x['count'])for x in r['donor_pair']])for r in q['samples']],flush=True)
if __name__=='__main__':main()
