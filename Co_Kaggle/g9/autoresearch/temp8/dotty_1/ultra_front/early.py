"""Matched empty-grown prefixes: isolate the added continuous angle events."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import side,bounds,grid_side,groups
from ..vacancy_relax import repair_fixed_axis, optimize, repair_uniform
from .events import S,S13,V20,EPS,birth,certificate,cc,four_gap,normals,radius

AA=np.r_[0,np.pi/4,np.ravel(np.array([1,-1])[:,None]*np.array([np.pi/8,np.pi/12,np.pi/6]))]

def static(p,L,angles=AA):
    U0,B0=normals(p,L)
    c=[]
    for a in angles:
        cs,sn=np.cos(a),np.sin(a)
        N=np.array([[cs,sn],[-sn,cs],[-cs,-sn],[sn,-cs]])
        B=np.sum(p[:,None,:2]*N,axis=-1).ravel()+S*.5
        U=np.r_[U0,np.tile(N,(len(p),1))]
        B=np.r_[B0,B]+abs(U@N[0])*S*.5+abs(U@N[1])*S*.5
        i,j=np.triu_indices(len(U),1)
        d=cc(U[i],U[j])
        ix=abs(d)>1e-8;i,j,d=i[ix],j[ix],d[ix]
        xy=np.column_stack(((B[i]*U[j,1]-B[j]*U[i,1])/d,
                            (B[j]*U[i,0]-B[i]*U[j,0])/d))
        h=radius(a);m=np.all(xy>=h-EPS,axis=1)&np.all(xy<=L-h+EPS,axis=1);xy=xy[m]
        if len(xy):
            ix=np.unique(np.rint(xy*1e8).astype(int),axis=0,return_index=True)[1]
            xy=xy[ix];q=np.c_[xy,np.full(len(xy),a)]
            c.extend(q[np.min(four_gap(q,p),axis=1)>=-EPS])
    return np.asarray(c).reshape(-1,3)

def detect_angle(a):
    dist=abs((a[:,None]-AA[None,:]+np.pi/4)%(np.pi/2)-np.pi/4)
    return np.min(dist,axis=1)>2e-6

def run(p,n,L,move,seed,beam=9,max_depth=6):
    states=[(p,0.,0)];best=states[0];runs=[]
    mode=seed%3
    for depth in range(max_depth):
        out=[];t=0;e=0;novel=0;sites=0
        for q,value,z in states:
            if len(q)>=n:continue
            base=static(q,L); flag=np.zeros(len(base),bool)
            sites+=len(base)
            if move:
                other,(nt,ne)=birth(q,L);t+=nt;e+=ne
                if len(other):
                    keep=detect_angle(other[:,2])
                    novel+=int(keep.sum());other=other[keep]
                    flag=np.r_[flag,np.ones(len(other),bool)]
                    base=np.r_[base,other]
            if not len(base):continue
            g=four_gap(base,q)
            wc=np.minimum(base[:,:2],L-base[:,:2])-radius(base[:,2,None])
            tnear=(g<3e-7).sum(axis=1); wnear=(wc<3e-7).sum(axis=1)
            near=np.maximum(0,1-g/.24).sum(axis=1)
            wallgap=np.min(wc,axis=1)
            # A tiny position-indexed tie breaker makes the fixed candidates get
            # identical noise whenever the trajectories share a prefix.
            phase=(seed*173+float(np.sum(q*np.array([3.17,5.19,7.23])))*172.31)%359
            noise=(((base*np.array([17.87,31.42,57.29])).sum(axis=1)+phase)*7639.8321)%1
            if mode==0: score=.30*tnear+.18*wnear+.10*near-.28*wallgap+noise*.44
            elif mode==1: score=.39*tnear+.11*wnear+.10*near+.26*wallgap+noise*.58
            else: score=.31*tnear+.26*wnear+.15*near-.13*wallgap+noise*.45
            score+=.06*abs(base[:,2])
            order=np.argsort(-score)
            ids=[]; ns={}
            for i in order:
                key=tuple(np.floor(np.r_[base[i,:2]*2.,(base[i,2]+np.pi/4)*4.]).astype(int))
                if key in ns:continue
                ns[key]=i;ids.append(i)
                if len(ids)>=13:break
            if move and flag.any() and not any(flag[i] for i in ids):
                ids.append(next(i for i in order if flag[i]))
            for i in ids:out.append((np.r_[q,base[i:i+1]],value*.84+score[i],z+int(flag[i])))
        runs.append([len(states),sites,t,e,novel])
        if not out:break
        out.sort(key=lambda x:-x[1])
        states=[];seen=set();cap={}
        if move:
            # Give an actual new angle-descended branch a quarter of the beam.
            # Otherwise a higher-scoring fixed pose can swamp the mechanism
            # before its subsequent contact choices are compared.
            reserve=[item for item in out if item[2]>0][:beam//4]
            out=reserve+out
        for q,v,z in out:
            key=tuple(sorted(map(tuple,np.rint(q*1e6).astype(int))))
            if key in seen:continue
            coarse=(int(np.count_nonzero(abs(q[:,2])>2e-6)),int(np.count_nonzero(np.min(np.minimum(q[:,:2],L-q[:,:2])-radius(q[:,2,None]),axis=1)<3e-7)), bool(z))
            if cap.get(coarse,0)>=max(2,beam//3):continue
            cap[coarse]=cap.get(coarse,0)+1;seen.add(key);states.append((q,v,z))
            if len(states)==beam:break
        maxcount=max(len(q) for q,v,z in states)
        best=min((p for p in states if len(p[0])==maxcount),key=lambda p:side(bounds(p[0])))
        if maxcount>=n:break
    return best,runs,states

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path);parser.add_argument('out',type=Path);parser.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for p,want in [(args.baseline,S13),(Path('autoresearch/common/official_v20.ipynb'),V20)]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=want:raise ValueError((p,'unexpected SHA'))
    base={n:side(bounds([tuple(map(float,p)) for p in rows])) for n,rows in groups(args.baseline)}
    records=[]
    all_candidates={}
    for n in (19,20):
        all_candidates[n]=[]
        for arm in ('four','suspension'):
            f=json.loads((args.inputs/f'n{n}{arm}.json').read_text())
            L=f['L']
            for ix,i in enumerate((0,1,3,7)):
                old=np.asarray(f['elite'][i]); cut=4 if n==20 or ix%2 else 3;p=old[:-cut]
                pair=[]
                for move in (False,True):
                    (best,_,novel),work,_=run(p,n,L,move,37+ix,beam=8,max_depth=7)
                    stem=f'n{n}_{arm}_{ix}_{"triple" if move else "fixed"}'
                    g=certificate(best,args.out/(stem+'.csv'));g['base']=base.get(len(best),grid_side(len(best)))
                    q,w=repair_fixed_axis(best)
                    rec=dict(stem=stem,target=n,arm=arm,prefix=len(p),reached=len(best),novel=novel,move=move,g=g,work=work)
                    if w is not None:
                        gg=certificate(q,args.out/(stem+'_lp.csv')); gg['base']=g['base'];rec['lp']=gg
                        all_candidates[n].append((len(q),gg['maxside'],i,arm,move,q,stem))
                    pair.append(rec)
                    print(stem,len(p),len(best),novel,g['maxside'],flush=True)
                records.append(pair)
                (args.out/'receipt.json').write_text(json.dumps(dict(pairs=records),indent=2)+'\n')
    # One deterministic angle-release polish per mechanism and target, not a resampling campaign.
    refits=[]
    for n,cand in all_candidates.items():
        for move in (False,True):
            matches=sorted((f for f in cand if f[4]==move),key=lambda f:(-f[0],f[1]))
            if not matches:continue
            k,L,i,arm,m,q,stem=matches[0]
            strict=base.get(k,grid_side(k))
            for frac in (.25,.60,.90,1.00):
                Lp=L+(strict-L)*frac
                qq,*worked=optimize(q,Lp,350)
                trial=[]
                r,w=repair_fixed_axis(qq)
                if w is not None:trial.append((w,r))
                r,w=repair_uniform(qq)
                if w is not None:trial.append((w,r))
                if trial:
                    side_now,c=min(trial,key=lambda x:x[0])
                    if side_now<L:q=c;L=side_now
            g=certificate(q,args.out/(stem+'_angle.csv'));g['base']=strict
            refits.append(dict(n=n,count=k,stem=stem,move=move,g=g))
            print('refit',stem,g['maxside'],strict,flush=True)
    (args.out/'receipt.json').write_text(json.dumps(dict(pairs=records,refits=refits),indent=2)+'\n')
if __name__=='__main__':main()
