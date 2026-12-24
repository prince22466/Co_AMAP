"""Direct paired short-return potential model. No labels enter the feature map."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
C6=HERE.parent/'campaign6'
sys.path.insert(0,str(C6))
from dense_value import OBSD,EPS,encode,predict,values,digest
C6_SHA='1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1'
C6_PATH=C6/'results/model.json'
SPECS=tuple((family,basis,penalty) for family in ('direct','residual') for basis in ('plain','context') for penalty in (.1,1.))

def load_prior(path=C6_PATH):
    if digest(path)!=C6_SHA:raise ValueError('wrong historical frozen C6 training artifact')
    return json.loads(path.read_text())

def case_weights(rows):
    if not rows:return np.empty(0)
    cases={}
    for i,r in enumerate(rows):
        cases.setdefault(r['case'],{}).setdefault(r['state_id'],[]).append(i)
    w=np.zeros(len(rows))
    for states in cases.values():
        for ids in states.values():w[ids]=1/(len(cases)*len(states)*len(ids))
    return w

def cell(r):return r['layout'],r['weather'].rsplit('_',1)[0]

def check_train(rows):
    if not rows or any(r['split']!='train' for r in rows):raise ValueError('fit requires exclusively development pairs')

def fields(rows):
    return (np.stack([r['xa'] for r in rows]),np.stack([r['xb'] for r in rows]),
            np.array([r['na'] for r in rows]),np.array([r['nb'] for r in rows]))

def actual(rows):return np.stack([r['y'] for r in rows])

def pca(cov,n):
    _,v=np.linalg.eigh(cov);v=v[:,-min(n,cov.shape[0]):][:,::-1]
    sign=np.sign(v[np.argmax(abs(v),axis=0),np.arange(v.shape[1])]);v*=np.where(sign==0,1,sign)
    return v

def center_scale(x,w):
    mu=w@x;sd=np.sqrt(w@((x-mu)**2))
    return mu,np.where(sd>1e-8,sd,1.)

def transformations(rows):
    check_train(rows)
    a,b,na,nb=fields(rows);w=case_weights(rows)
    if a.shape[1]!=243 or not np.array_equal(a[:,:OBSD],b[:,:OBSD]):raise ValueError('invalid/shared causal feature mismatch')
    x=np.concatenate([a,b]);ww=np.r_[w,w]*.5
    ma,sa=center_scale(x[:,OBSD:],ww);cx,cs=center_scale(a[:,:OBSD],w)
    az=np.tanh((a[:,OBSD:]-ma)/sa);bz=np.tanh((b[:,OBSD:]-ma)/sa)
    dif=bz-az;va=pca(dif.T@(w[:,None]*dif),12)
    z=np.tanh((a[:,:OBSD]-cx)/cs);zc=w@z;zc_data=z-zc
    cv=pca(zc_data.T@(w[:,None]*zc_data),3)
    sd=np.sqrt(w@((zc_data@cv)**2));sd=np.where(sd>1e-8,sd,1.)
    nscale=max(1e-8,float(np.sqrt(w@((nb-na)**2))))
    return dict(action_mu=ma.tolist(),action_sd=sa.tolist(),action_pc=va.tolist(),context_mu=cx.tolist(),
          context_sd=cs.tolist(),context_center=zc.tolist(),context_pc=cv.tolist(),context_pc_scale=sd.tolist(),
          native_scale=nscale,fit_cases=sorted({r['case'] for r in rows}),fit_layouts=sorted({cell(r)[0] for r in rows}),
          fit_cities=sorted({cell(r)[1] for r in rows}))

def basis(a,b,na,nb,geom,context=False):
    a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape or not np.array_equal(a[:,:OBSD],b[:,:OBSD]):raise ValueError('counterfactual context changed')
    phi=lambda z:np.tanh((z[:,OBSD:]-geom['action_mu'])/geom['action_sd'])@np.array(geom['action_pc'])
    diff=phi(b)-phi(a);n=(np.asarray(nb)-np.asarray(na))/geom['native_scale']
    X=[diff,n[:,None]]
    if context:
        z=np.tanh((a[:,:OBSD]-geom['context_mu'])/geom['context_sd'])-geom['context_center']
        q=np.tanh((z@np.array(geom['context_pc']))/geom['context_pc_scale'])
        X.extend(diff*q[:,i,None] for i in range(q.shape[1]));X.append(n[:,None]*q)
    return np.column_stack(X)

def historical_prior(rows,m):
    a,b,_,_=fields(rows);pred_a=values(predict(m['selected_model'],a))[:,0];pred_b=values(predict(m['selected_model'],b))[:,0]
    raw=pred_b-pred_a;cal=raw*np.array(m['pair_calibration']['scales'][0])
    return raw,cal,pred_a

def fit(rows,geom,prior,spec):
    check_train(rows)
    family,kind,pen=spec
    if tuple(spec) not in SPECS:raise ValueError('out-of-protocol learner')
    a,b,na,nb=fields(rows);x=basis(a,b,na,nb,geom,kind=='context');y=actual(rows)
    if family=='residual':y=y-historical_prior(rows,prior)[1]
    w=case_weights(rows)
    # No intercept: swap and same-menu consistency are exact by construction.
    co=np.linalg.solve(x.T@(w[:,None]*x)+pen*np.eye(x.shape[1]),x.T@(w[:,None]*y))
    return dict(spec=list(spec),geometry=geom,coefficients=co.tolist())

def prediction(rows,model,prior):
    if not rows:return np.empty((0,3))
    a,b,na,nb=fields(rows);fam,kind,_=model['spec']
    x=basis(a,b,na,nb,model['geometry'],kind=='context');q=x@np.array(model['coefficients'])
    if fam=='residual':q=q+historical_prior(rows,prior)[1]
    return q

def native_scale(rows):
    check_train(rows)
    w=case_weights(rows);n=np.array([r['nb']-r['na'] for r in rows]);yy=actual(rows).sum(1)
    den=float(w@(n*n))
    return max(0.,float(w@(n*yy))/den) if den>1e-30 else 0.

def error(rows,y,p):
    y=np.asarray(y);p=np.asarray(p);w=case_weights(rows)
    delta=p-y
    total=delta.sum(1) if delta.ndim==2 else delta
    out=dict(absolute_total=float(w@abs(total)))
    if delta.ndim==2:out['absolute_components']=(w@abs(delta)).tolist()
    den=np.array([r['den'] for r in rows]);valid=np.isfinite(den)&(den>EPS)
    out['normalizable_pairs']=int(valid.sum())
    if valid.any():
        wv=case_weights([r for r,o in zip(rows,valid) if o])
        out['normalized_total']=float(wv@(abs(total[valid])/den[valid]))
        if delta.ndim==2:out['normalized_components']=(wv@(abs(delta[valid])/den[valid,None])).tolist()
    else:out['normalized_total']=None
    return out

def support_bank(rows):
    check_train(rows);a,b,_,_=fields(rows);w=case_weights(rows);x=np.r_[a,b];ww=np.r_[w,w]*.5
    mu,sd=center_scale(x,ww);lay=np.array([cell(r)[0] for r in rows]*2);z=(x-mu)/sd
    labels=sorted(set(lay))
    sqdist=lambda a,b:np.maximum(0,np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)-2*a@b.T)/a.shape[1]
    if len(labels)<3:radius=None
    else:
        near=np.stack([np.sqrt(sqdist(z,z[lay==s]).min(1)) for s in labels],axis=1)
        for k,s in enumerate(labels):near[lay==s,k]=np.inf
        radius=float(np.quantile(np.sort(near,axis=1)[:,1],.95))
    return dict(mu=mu.tolist(),sd=sd.tolist(),z=z.tolist(),layout=lay.tolist(),radius=radius)

def support(rows,bank):
    if not rows:return np.empty(0,bool)
    if bank['radius'] is None:return np.zeros(len(rows),bool)
    a,b,_,_=fields(rows);z=(np.r_[a,b]-bank['mu'])/bank['sd'];ref=np.array(bank['z']);lay=np.array(bank['layout'])
    flags=[]
    for q in z:
        d=np.sqrt(np.mean((ref-q)**2,axis=1));near=sorted(float(np.min(d[lay==l])) for l in set(lay))
        flags.append(len(near)>=2 and near[1]<=bank['radius']+EPS)
    return np.array(flags[:len(rows)])&np.array(flags[len(rows):])
