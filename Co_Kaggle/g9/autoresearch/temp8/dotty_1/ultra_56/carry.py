"""Test whether a movable vacancy detour can break the span of the best n56 transport witness."""
import argparse, json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds,groups
from ..chain_certificate import chains,diagnostic,edge_span
from ..contact_slope import normalize,solve
from ..vacancy_relax import check,repair_uniform,repair_fixed_axis
from ..ultra_exchange.multi_exchange import gate
from .transport import coherent,free,clearance,evaluate
S=Path(__file__).parent
def read(p):
    q=np.asarray(dict(groups(p))[56],float);a,b,c,d=bounds(q);q[:,:2]-=[(a+c)/2,(b+d)/2]
    return q
def branch_ids(p):
    xx=p.copy();a,b,_,_=bounds(p);xx[:,:2]-=[a,b]
    vals=[]
    folded=abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    for ids,axis in chains(xx,8,8.):
        d=np.diff(p[ids,:2],axis=0)
        v=[edge_span(g[axis],g[1-axis],max(folded[ids[i]],folded[ids[i+1]])+.004,.004) for i,g in enumerate(d)]
        if all(x is not None for x in v):
            vals.append((1+math.fsum(v),ids,axis))
    return sorted(vals,key=lambda x:-x[0])
def carry(q,tile,axis,side,L,amp,trial):
    # The worldline moves a full tile out of the rail without ejecting it.
    p=np.r_[np.delete(q,tile,axis=0),q[tile:tile+1]]
    # Reflect the defect direction into the denser rotated domain or away from it.
    move=np.zeros(2);move[1-axis]=amp*side
    move[axis]=(0.07 if trial%2 else -.07)
    g=np.zeros(len(p),dtype=int)
    anchor0=p[-1,:2].copy()
    ui=p[:,:2]-anchor0
    far=abs(ui[:,axis])>1.3
    g[far&(ui[:,axis]>0)]=1
    g[far&(ui[:,axis]<0)]=2
    g[(abs(ui[:,1-axis])>1.1)&(~far)]=3
    g[(abs(ui[:,1-axis])>1.1)&(abs(np.sin(2*p[:,2]))>.25)]=4
    g[-1]=5
    log=[];s=np.ones(len(p))
    for j,(advance,penalty,box) in enumerate(((.30,.19,L+.023),(.57,.14,L+.011),(.86,.08,L+.004),(1.,.04,L),(.82,.012,L),(.73,0.,L),(.73,0.,L))):
        target=anchor0+advance*move
        p=coherent(p,s,box,g,target,110,penalty)
        p,k=free(p,s,box,target,600 if j<5 else 1100,penalty)
        f,_,peak=evaluate(p,s,box)
        log.append(dict(target=target.tolist(),at=p[-1,:2].tolist(),energy=f,peak=peak,it=k,box=box))
    return p,log
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--input',required=True,type=Path);a.add_argument('--out',required=True);a.add_argument('--resume',action='store_true')
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    inp=arg.input
    q=read(inp)
    L=7.99975
    B=branch_ids(q)
    lower,key,axis=B[0]
    D=dict(L=L,starting_bound=lower,axis=axis,critical_ids=list(map(int,key)),records=[],best={})
    if arg.resume and (o/'receipt.json').exists():D=json.loads((o/'receipt.json').read_text())
    seen=set((r['trial'],r['arm'],r['sign'],r['amp']) for r in D['records'])
    print('span',lower,list(key),axis,'already',len(seen),flush=True)
    for trial,k in enumerate(key[1:-1]):
        d=np.linalg.norm(q[:,:2]-q[k,:2],axis=1);d[key]=np.inf
        native_angle=abs(np.sin(2*q[:,2]))
        d+=(native_angle>.20)*.4
        match_id=int(np.argmin(d))
        for arm,tile in (('critical',int(k)),('control',match_id)):
            for sign in (-1,1):
                for amp in (.32,.57):
                    if (trial,arm,sign,amp) in seen:continue
                    p,log=carry(q,tile,axis,sign,L,amp,trial)
                    lp,width=repair_fixed_axis(np.c_[p[:,:2]+4.,p[:,2]])
                    r,w=check(lp) if width else (None,None)
                    if r is None:
                        qq,_=repair_uniform(p);r,w=check(qq)
                    rec=dict(trial=trial,tile=tile,arm=arm,sign=sign,amp=amp,log=log,side=w)
                    if r is not None:
                        q1,B1=normalize(np.array(r,float));q1,B1,info=solve(q1,B1,True,18)
                        rr,ww=check(q1)
                        if ww is not None and ww<w:r,w=rr,ww
                        new=np.array(r,float);a,b,_,_=bounds(new);new[:,:2]-=[a,b]
                        lb=diagnostic(new,8,8,.004,.004);rec['lp_proof']=info
                        rec['repaired']=w;rec['conditional_span']=lb
                        if arm not in D['best'] or w<D['best'][arm]['side']:
                            D['best'][arm]=dict(side=w,stats=gate(o/f'best56_{arm}.csv',56,r),trial=trial)
                            print('new',arm,w,lb,flush=True)
                    D['records'].append(rec)
                    (o/'receipt.json').write_text(json.dumps(D,indent=2))
if __name__=='__main__':main()
