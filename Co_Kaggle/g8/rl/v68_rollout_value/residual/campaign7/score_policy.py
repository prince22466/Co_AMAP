"""Small score correction using frozen unlabelled C6 development state/action axes."""
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
C6=HERE.parent/'campaign6'
sys.path.insert(0,str(C6))
from dense_value import OBSD, EPS, digest, weights, encode
from feature_archive import feature_names
DIRS=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
RADII=(1/64,1/32,1/16,1/8)

def save(p,v):
    if p.exists():raise ValueError('refuses to overwrite a frozen file: '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    s=json.dumps(v,indent=2,allow_nan=False)+'\n'
    with p.open('x') as f:f.write(s)

def pc(x,w):
    mu=w@x;z=x-mu;sd=np.sqrt(w@(z*z));sd=np.where(sd>1e-8,sd,1.)
    z=np.tanh(z/sd);c=w@z;q=z-c
    vals,V=np.linalg.eigh(q.T@(w[:,None]*q));v=V[:,-2:][:,::-1]
    sig=np.sqrt(np.maximum(0,vals[-2:][::-1]))
    s=np.sign(v[np.argmax(abs(v),axis=0),np.arange(v.shape[1])]);v*=np.where(s==0,1,s)
    if np.min(sig)<=1e-8:raise ValueError('unidentified development projection')
    return dict(mean=mu.tolist(),sd=sd.tolist(),bounded_center=c.tolist(),v=v.tolist(),score_sd=sig.tolist())

def pctrans(x,p):
    z=np.tanh((x-p['mean'])/p['sd'])-p['bounded_center']
    return np.tanh((z@np.asarray(p['v']))/p['score_sd'])

def expanded(x,m):
    context=pctrans(x[:,:OBSD],m['context_pc'])
    az=np.tanh((x[:,OBSD:]-m['action_mu'])/m['action_sd'])
    return np.column_stack([az,az*context[:,0,None],az*context[:,1,None]])

def fit_axes(rows,x):
    if not rows or any(r['split']!='train' or r['role']!='native' for r in rows):
        raise ValueError('axes require historical native training rows only')
    if x.shape!=(len(rows),len(feature_names())) or not np.isfinite(x).all():raise ValueError('bad exact C6 feature matrix')
    w=weights(rows);a=x[:,OBSD:];mu=w@a;sd=np.sqrt(w@((a-mu)**2))
    m=dict(version='c7-policy-axes-v1',context_pc=pc(x[:,:OBSD],w),action_mu=mu.tolist(),
           action_sd=np.where(sd>1e-8,sd,1.).tolist())
    m['augmented_action_pc']=pc(expanded(x,m),w)
    return m

def fit_archive(folder,out):
    info=json.loads((folder/'factual_features_manifest.json').read_text())
    source=folder/'factual_features_float64.npz'
    if (info['split']!='train' or info['canonical_factual_sha256']!='05a4b56197080d0ae72596381c24af5f4674756a781dca7e7d552b3b43800e37'
        or info['archive_sha256']!=digest(source) or info['feature_names']!=feature_names()):
        raise ValueError('wrong C6 train source')
    # np.load .npz is lazy. Deliberately never access Y or any paired outcome file.
    with np.load(source,allow_pickle=False) as archive:
        x=archive['X'];rr=[json.loads(t) for t in archive['row_provenance_json']]
    m=fit_axes(rr,x)
    m.update(train_cases=sorted({r['case'] for r in rr}),factual_rows=len(rr),
        input_columns=x.shape[1],data_sha256=info['archive_sha256'],factual_sha256=info['canonical_factual_sha256'],
        schema_sha256=info['schema_sha256'],model_protocol_sha256=digest(HERE/'POLICY_PROTOCOL.md'),
        feature_implementation_sha256=digest(Path(__file__)))
    save(out,m);return m

def project(x,model):
    return pctrans(expanded(np.asarray(x),model),model['augmented_action_pc'])/np.sqrt(2.)

def project_menu(rows, axes):
    """Causal full C6 feature rows in original candidate order, no meter/outcome access."""
    return project(np.stack([encode(r) for r in rows]),axes).tolist()

def get_native(ids,costs,frac):
    ids=np.asarray(ids,int);costs=np.asarray(costs,float)
    if 0 not in ids or not np.isfinite(costs).all() or len(set(ids))!=len(ids) or (ids<0).any():raise ValueError('invalid native reference/menu')
    j=min(range(len(ids)),key=lambda i:(costs[i],ids[i]));r=int(np.flatnonzero(ids==0)[0])
    if ids[j]!=0 and costs[j]>=costs[r]*(1.-frac)-1e-8:return 0
    return int(ids[j])

def spread(costs):
    v=np.unique(np.asarray(costs,float))
    return float(np.quantile(v,.75)-np.quantile(v,.25)) if len(v)>1 else 0.

def corrected(ids,costs,phi,beta,rho):
    z=np.asarray(phi,float);b=np.asarray(beta,float);c=np.asarray(costs,float);ids=np.asarray(ids,int)
    if not (b.shape==(2,) and np.isfinite(b).all() and np.linalg.norm(b)<=1.+1e-12):
        raise ValueError('beta outside declared unit trust region')
    if not np.isfinite(rho) or rho<0 or rho>max(RADII):raise ValueError('unsupported trust radius')
    if z.shape!=(len(c),2) or not np.isfinite(z).all() or np.max(np.linalg.norm(z,axis=1))>1+EPS:
        raise ValueError('invalid frozen projected features')
    if 0 not in ids or not np.all(np.isfinite(c)) or len(ids)!=len(set(ids)):raise ValueError('invalid list of eligible native costs')
    if not b.any() or not rho:return c
    ref=int(np.flatnonzero(ids==0)[0]);q=c+rho*spread(c)*((z-z[ref])@b);q[ref]=c[ref]
    if not np.isfinite(q).all():raise ValueError('nonfinite corrected score')
    return q

def native_adjust(costs,packed_x,axes,policy,forecast_risk=False):
    """Same-size adapter for dense full menu; untouched nonfinite/native floors."""
    b=np.asarray(policy['beta'],float)
    if forecast_risk or not b.any() or not policy.get('menu_radius',0.):return costs
    c=np.asarray(costs,float)
    if c.ndim!=1 or len(c)==0 or not np.isfinite(c[0]):return costs
    ids=np.flatnonzero(np.isfinite(c))
    try:
        z=project(np.asarray(packed_x)[ids],axes);q=corrected(ids,c[ids],z,b,float(policy['menu_radius']))
    except (ValueError,TypeError,KeyError,FloatingPointError,IndexError):return costs
    out=c.copy();out[ids]=q;return out

def choose(rows,theta,model,projection,min_gain_frac):
    """Finite legal row menu. Never override native zero/warning/emergency choice."""
    if not rows:raise ValueError('empty menu: collector must retain native')
    native=int(rows[0]['incumbent_index']);b=np.asarray(theta,float)
    log=dict(native=native,choice=native)
    try:
        ids=[int(r['candidate_index']) for r in rows];cost=np.asarray([r['native_score'] for r in rows],float)
        if any(int(r['incumbent_index'])!=native for r in rows):raise ValueError('inconsistent native decision')
        if any(r.get('forecast_risk',False) or r.get('current_risk',False) for r in rows):return native,dict(log,reason='native_warning')
        # Never disagree with an extra native rule unseen by the adapter.
        if get_native(ids,cost,min_gain_frac)!=native:return native,dict(log,reason='native_parity_mismatch')
        if (b==0.).all() and not projection.get('capture_unlabelled',False):return native,dict(log,reason='exact_zero')
        phi=np.asarray(project_menu(rows,model))
        q=corrected(ids,cost,phi,b,float(projection['menu_radius']))
        trial=get_native(ids,q,min_gain_frac)
        log.update(ids=ids,costs=cost.tolist(),phi=phi.tolist(),spread=spread(cost),
                   corrected=q.tolist(),reason='normal',choice=trial)
        return native if (b==0.).all() else trial, log
    except (ValueError,TypeError,KeyError,IndexError,FloatingPointError) as e:
        return native,dict(log,reason='fallback:'+type(e).__name__)

def disagreement(rows,expected):
    """Only unlabeled native menus, with candidate IDs and precomputed command aliases."""
    expected=set(expected)
    if (not rows or {r['case'] for r in rows}!=expected or len(expected)!=4 or
        any(r['split']!='train' for r in rows)):raise ValueError('use all four direction windows and no other split')
    keys={'split','case','tick','ahu','candidate_indices','costs','phi','native_index','command_aliases','min_gain_frac'}
    if any(set(r)!=keys for r in rows):raise ValueError('unlabelled menu allowlist: no outcomes')
    if len({(r['case'],r['tick'],r['ahu']) for r in rows})!=len(rows):raise ValueError('duplicate native menu')
    results=[];w=weights(rows)
    for rho in RADII:
        ds=[]
        for d in DIRS:
            for sign in (-1,1):
                hit=[]
                for r in rows:
                    ids=r['candidate_indices'];base=r['native_index']
                    if get_native(ids,r['costs'],r['min_gain_frac'])!=base or len(r['command_aliases'])!=len(ids):
                        raise ValueError('native menu parity/alias error')
                    c=corrected(ids,r['costs'],r['phi'],sign*d,rho);alt=get_native(ids,c,r['min_gain_frac'])
                    hit.append(r['command_aliases'][ids.index(alt)]!=r['command_aliases'][ids.index(base)])
                ds.append(dict(sign=sign,direction=d.tolist(),case_count=len({r['case'] for r,h in zip(rows,hit) if h}),
                            actual_command_changes=int(sum(hit)),fraction=float(w@np.array(hit,float))))
        eligible=all(q['case_count']>=2 for q in ds) and np.mean([q['fraction'] for q in ds])<=.1+EPS
        results.append(dict(menu_radius=float(rho),per_arm=ds,eligible=bool(eligible)))
    selected=next((r['menu_radius'] for r in results if r['eligible']),None)
    return dict(menu_radius=selected,trial_grid=results,rows=len(rows),cases=sorted(expected),
                note='no label or heldout data; a changed native command alias, not a different label, counted')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--c6-train',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();m=fit_archive(a.c6_train,a.out)
    print('axes frozen',digest(a.out),m['factual_rows'],m['input_columns'])
