"""Dense causal first-afterstate value model, using only schema-declared arrays."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from schema import (GLOBAL_NAMES, BUILDING_ZONE_NAMES, FOCAL_ZONE_NAMES, CANDIDATE_NAMES,
                    validate_features)

H = ('10', '48', 'end')
HEADS = ('immediate', *(f'tail_{h}' for h in H))
FEATURES = ('clock','observed','full')
PENALTIES = (.01,.3)
FULL_SPECS = [(arch,a) for arch in ('linear','pca2') for a in PENALTIES]
EPS = 1e-12
FOCAL_ACTION = FOCAL_ZONE_NAMES.index('candidate_air')
NG=len(GLOBAL_NAMES); OBSD=NG+4*(len(BUILDING_ZONE_NAMES)+FOCAL_ACTION)
CLOCK_NAMES=('remaining_steps_to_fixed_cutoff','hour_sin','hour_cos','hour_valid','weekday',
             'occupied_schedule_now','occupied_schedule_soon','time_until_occupancy_h',
             'time_until_occupancy_valid','morning_h','evening_h','outside_mean_K','outside_min_K','outside_max_K')
CLOCK=np.array([GLOBAL_NAMES.index(n) for n in CLOCK_NAMES])

def digest(p):
    d=hashlib.sha256()
    with Path(p).open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):d.update(buf)
    return d.hexdigest()

def jsonl(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip():yield json.loads(line)

def groups(seq):
    g={}
    for i,k in enumerate(seq):g.setdefault(k,[]).append(i)
    return list(g.values())

def weights(rows):
    """Equal case, then building tick, then focal observation or sampled alternative."""
    if not rows:return np.empty(0)
    bycase={}
    for i,r in enumerate(rows):
        bycase.setdefault(r['case'],{}).setdefault(r['tick'],[]).append(i)
    w=np.zeros(len(rows))
    for ticks in bycase.values():
        for ids in ticks.values():w[ids]=1/(len(bycase)*len(ticks)*len(ids))
    return w

def cell(r):return r['layout'], r['weather'].rsplit('_',1)[0]

def excl(rows,group):return [i for i,r in enumerate(rows) if all(a!=b for a,b in zip(cell(r),group))]

def pool(z):
    if z.ndim!=2 or len(z)==0:raise ValueError('bad ragged room shape')
    return np.concatenate([z.mean(0),z.std(0),z.min(0),z.max(0)])

def encode(r):
    validate_features(r)
    g=np.asarray(r['global_features']);b=np.asarray(r['building_zone_features'])
    z=np.asarray(r['focal_zone_features']);a=np.asarray(r['candidate_features'])
    return np.concatenate([g,pool(b),pool(z[:,:FOCAL_ACTION]),a,pool(z[:,FOCAL_ACTION:])])

def view(x,features):
    if features=='clock':return x[:,CLOCK]
    if features=='observed':return x[:,:OBSD]
    if features=='full':return x
    raise ValueError('unknown feature subset')

def counts(x):
    # These are known at decision time: one step, 10/48 fixed or fixed calendar cutoff.
    n=x[:,GLOBAL_NAMES.index('remaining_steps_to_fixed_cutoff')]
    nn=np.column_stack([np.ones(len(n)),np.full(len(n),9.),np.full(len(n),47.),n-1])
    if not np.all(np.isfinite(nn)) or np.any(nn<0):raise ValueError('invalid fixed cutoff')
    return nn

def summarize(r):
    return {k:r[k] for k in ('split','case','layout','weather','state_id','tick','ahu','role','candidate_index','native_score')}

def target(r):
    out=[]
    for h in HEADS:
        t=r[h]
        out.append(t if t is not None else [np.nan]*3)
    y=np.asarray(out,float)
    if np.isinf(y).any() or np.nanmin(y)<-1e-9:raise ValueError('nonfinite or negative measured loss')
    return y

def read_facts(p,split):
    rows=[];xx=[];yy=[]
    for r in jsonl(p):
        if r['split']!=split or r['role']!='native':raise ValueError('incorrect factual split or role')
        rows.append(summarize(r));xx.append(encode(r));yy.append(target(r))
    if not rows or len({r['state_id'] for r in rows})!=len(rows):raise ValueError('empty/duplicated factual state')
    return rows,np.asarray(xx),np.asarray(yy)

def read_pairs(p,split):
    rows=[]
    for pair in jsonl(p):
        if pair['split']!=split:raise ValueError('incorrect pair split')
        a,b=pair['incumbent'],pair['challenger']
        if a['role']!='native' or b['role']!='alternative' or a['state_id']!=b['state_id'] or a['split']!=split or b['split']!=split:
            raise ValueError('incorrect paired action')
        xa,xb=encode(a),encode(b)
        if not np.array_equal(xa[:OBSD],xb[:OBSD]):raise ValueError('counterfactual changed observed pre-action features')
        ds=np.stack([np.asarray(pair['outcome_receipt']['outcome_'+h]['delta'][:3]) for h in H])
        den=np.array([pair['outcome_receipt']['outcome_'+h]['relative_to_incumbent_total'] for h in H])
        if (den<=EPS).any() or not np.allclose(ds/den[:,None],np.array([pair['adv_'+h] for h in H]),rtol=1e-10,atol=1e-13):
            raise ValueError('measured incumbent normalization mismatch')
        rows.append(dict(summarize(b),xa=xa,xb=xb,y=ds,den=den,
                         native_delta=b['native_score']-a['native_score'],receipt=pair['outcome_receipt']))
    return rows

def basis(z,param):
    v=np.asarray(param['pc'])
    if v.size==0:return z
    q=z@v
    i,j=np.triu_indices(q.shape[1])
    return np.column_stack([z,q[:,i]*q[:,j]])

def fit(rows,xx,yy,features='full',arch='linear',penalty=.3):
    if not rows or any(r['split']!='train' for r in rows):raise ValueError('fit must use only training cases')
    x=view(xx,features);w=weights(rows);mu=w@x;sd=np.sqrt(w@((x-mu)**2))
    sd=np.where(sd>1e-8,sd,1.);z=(x-mu)/sd
    param=dict(features=features,arch=arch,penalty=float(penalty),mu=mu.tolist(),sd=sd.tolist(),pc=[])
    if arch=='pca2':
        _,v=np.linalg.eigh(z.T@(w[:,None]*z));v=v[:,-min(6,z.shape[1]):][:,::-1]
        sign=np.sign(v[np.argmax(abs(v),axis=0),np.arange(v.shape[1])]);v*=np.where(sign==0,1,sign)
        param['pc']=v.tolist()
    elif arch not in ('linear','constant'):raise ValueError('unknown learner')
    d=basis(z,param);cc=counts(xx);heads=[]
    for k in range(4):
        ok=np.isfinite(yy[:,k]).all(1)&(cc[:,k]>0)
        if not np.any(ok):heads.append(None);continue
        rr=[r for r,o in zip(rows,ok) if o];wi=weights(rr);X=d[ok];y=yy[ok,k]/cc[ok,k,None]
        Xbar=wi@X;ybar=wi@y
        if arch=='constant':co=np.zeros((X.shape[1],3))
        else:
            dz=X-Xbar
            co=np.linalg.solve(dz.T@(wi[:,None]*dz)+penalty*np.eye(X.shape[1]),
                               dz.T@(wi[:,None]*(y-ybar)))
        heads.append(dict(co=co.tolist(),intercept=(ybar-Xbar@co).tolist(),cap=np.max(y,axis=0).tolist()))
    param.update(heads=heads,fit_cases=sorted({r['case'] for r in rows}),
                 fit_layouts=sorted({cell(r)[0] for r in rows}),fit_cities=sorted({cell(r)[1] for r in rows}))
    return param

def predict(param,xx):
    xx=np.asarray(xx);z=(view(xx,param['features'])-param['mu'])/param['sd']
    X=basis(z,param);cc=counts(xx);pred=np.full((len(X),4,3),np.nan)
    for k,hd in enumerate(param['heads']):
        if hd is not None:
            rate=X@np.asarray(hd['co'])+hd['intercept']
            pred[:,k]=np.clip(rate,0,np.maximum(0,hd['cap']))*cc[:,k,None]
    return pred

def values(heads):return heads[:,:1]+heads[:,1:]

def mae(rows,actual,pred):
    errors=[];totals=[];counts_=[]
    for i in range(actual.shape[1]):
        ok=np.isfinite(actual[:,i]).all(1)&np.isfinite(pred[:,i]).all(1)
        if not np.any(ok):errors.append(None);totals.append(None);counts_.append(0);continue
        rs=[r for r,m in zip(rows,ok) if m];w=weights(rs)
        delta=actual[ok,i]-pred[ok,i]
        errors.append((w@abs(delta)).tolist());totals.append(float(w@abs(delta.sum(1))))
        counts_.append(len(rs))
    return dict(components=errors,total=totals,valid_normal_rows=counts_)

def loss_ratio(measured,base):
    ratios=[]
    for a,b in zip(measured['components'],base['components']):
        if a is not None and b is not None:ratios.extend(x/y for x,y in zip(a,b) if y>EPS)
    return float(np.mean(ratios)) if ratios else float('inf')

def create_bank(param,rows,xx):
    # Comparable executed actions, training identities only for counting donor diversity.
    ix=[]
    for g in groups([r['case'] for r in rows]):
        ids=sorted(g,key=lambda i:(rows[i]['tick'],rows[i]['ahu']))
        ix.extend(ids[j] for j in np.linspace(0,len(ids)-1,min(64,len(ids)),dtype=int))
    if param['features']!='full':raise ValueError('support must use all causal features')
    z=(xx[ix]-param['mu'])/param['sd'];lay=np.array([cell(rows[i])[0] for i in ix]);ll=sorted(set(lay))
    sqdist=lambda a,b:np.maximum(0.,np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)-2*a@b.T)/a.shape[1]
    near=np.stack([np.sqrt(sqdist(z,z[lay==s]).min(1)) for s in ll],axis=1)
    for j,s in enumerate(ll):near[lay==s,j]=np.inf
    distances=np.sort(near,axis=1)[:,1] if len(ll)>=3 else np.full(len(z),np.inf)
    radius=float(np.quantile(distances,.95)) if np.isfinite(distances).all() else None
    return dict(z=z.tolist(),layout=lay.tolist(),radius=radius,samples=len(ix))

def support(param,bank,xx):
    z=(xx-param['mu'])/param['sd'];reference=np.asarray(bank['z']);lay=np.array(bank['layout'])
    out=[]
    for q in z:
        d=np.sqrt(np.mean((reference-q)**2,axis=1));near=sorted(float(d[lay==l].min()) for l in set(lay))
        val=near[1] if len(near)>=2 else None
        out.append(dict(second_layout_distance=val,within=bool(bank['radius'] is not None and val is not None and val<=bank['radius']+EPS)))
    return out
