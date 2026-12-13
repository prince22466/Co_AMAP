"""One bounded exact-acceptance follow-up on the best n91 collective witness."""
import argparse, csv, hashlib, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes, exact
from autoresearch.temp8.dotty_1.n92_collective.collective import (center,contact,fit,mode,participation,shear,GOAL,N)
PHASE=(.023,.035,.051,.072,.032,.091,.042,.063,.109,.050,.127,.039)
PHASE2=(.033,.048,.072,.054,.084,.118,.041,.067,.153,.054,.082,.30,.037,.103,.071,.130,.048,.209,.080,.031,.067,.116,.169,.052)
BUDGET=(475,650,850)
def one(row):
    P,L,s,trial,k=row
    rng=np.random.default_rng(815808+21451*trial)
    schedule=(max(GOAL,L-.012),max(GOAL,L-.028),GOAL)
    q,jump=mode(P,schedule[0],s,rng,bool(k))
    E0=contact(P);trace=[];best=None
    for j,(L0,it)in enumerate(zip(schedule,BUDGET,strict=True)):
        q,fitinfo=fit(q,L0,it)
        t=dict(round=j,L=L0,fit=fitinfo)
        a=shear.try_repair(q)
        if a is not None:
            v,r,w,way=a
            t['legalizer_side']=v
            if best is None or v<best[0]:best=v,r,w,way
        trace.append(t)
    record=dict(arm=('scrambled'if k else 'structured'),event=jump,trace=trace)
    if best is None:return record,None,None
    side,q,L,way=best
    e=contact(q)
    record.update(legalizer=way,after_edge_adds=len(e-E0),after_edge_lost=len(E0-e),internal=participation(P,q))
    return record,q,L
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed',type=Path);a.add_argument('out',type=Path);a.add_argument('--continuation',action='store_true');z=a.parse_args();D=z.out
    phases,patience,offset=(PHASE2,8,923)if z.continuation else (PHASE,5,0)
    D.mkdir(parents=True,exist_ok=True)
    spec=dict(same_exact_parent_in_both_arms=True,rms=phases,move_selection='same mode and scramble protocol as primary, recomputed at each accepted topology',steps=BUDGET,
              accept_min_exact_gain=.000025,stop_after=patience,goal=10.,cores=2)
    if z.continuation:spec['seed_offset']=offset
    (D/'preregister.json').write_text(json.dumps(spec,indent=2)+'\n')
    shear.native(D)
    [(n,raw)]=list(groups(z.seed));assert n==N
    p=center(np.asarray(raw,float));src=routes(n,raw);assert all(s['side']for s in src.values())
    L=max(float(x['side'])for x in src.values());B=p.copy()
    d=dict(spec=spec,source=src,source_sha256=hashlib.sha256(z.seed.read_bytes()).hexdigest(),tracks=[],accepted=[],goal=False)
    stagnant=0
    with ProcessPoolExecutor(max_workers=2)as pool:
        for i,s in enumerate(phases):
            rr=[]
            for record,q,w in pool.map(one,[(p,L,s,i+offset,k)for k in (0,1)]):
                if q is not None:
                    rec=exact(q,w,D,f'cycle{i}_{record["arm"]}')
                    record['verify']=rec
                    record['from_original']=participation(B,q)
                rr.append((record,q))
            winners=[(r['verify']['side'],r,q)for r,q in rr if r.get('verify',{}).get('side') is not None and
                     r['verify']['side']<L-.000025 and r['internal']['internal_006']>16]
            batch=dict(cycle=i,starting_exact=L,proposals=[r for r,q in rr])
            if winners:
                z,r,q=min(winners,key=lambda x:x[0]);p=center(q);L=z
                batch['accepted']=r['arm'];d['accepted'].append(dict(cycle=i,arm=r['arm'],new_side=L,from_original=r['from_original']))
                stagnant=0
            else:stagnant+=1
            d['tracks'].append(batch);d['current_exact']=L;d['goal']=L<10.
            (D/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
            if d['goal'] or stagnant>=patience:break
    print('final',L,'updates',[(r['cycle'],r['arm'],r['new_side'])for r in d['accepted']],flush=True)
if __name__=='__main__':main()
