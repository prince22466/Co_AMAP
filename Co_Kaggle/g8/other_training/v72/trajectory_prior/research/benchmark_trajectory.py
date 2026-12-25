"""Frozen original sequential filter + shadow history tilt, FIT-only fitting."""
from trajectory import *
import metrics as MET
import schema as B
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter
import json,time,joblib
from threadpoolctl import threadpool_limits
EXPECTED_MODEL='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
FIT={f'tr-count{i:02}' for i in range(1,10)}
DATA=None
CACHE=None
OUT=None
def load_index(root,cache,fit):
    rr=json.loads((root/'training_data_index.json').read_text())['records'];items=[]
    if fit:assert {r['scenario']['id'] for r in rr}==FIT
    else:assert len(rr)==6 and not ({r['scenario']['id'] for r in rr}&FIT)
    for r in rr:
        s=r['scenario'];n=s['id'];p=root/r['relative_npz'];assert r['data_sha256']==B.sha(p) and r['notebook_sha256']==B.NEWPIN and s['steps']==6048
        assert s['split']=='train' if fit else s['split'] in ('test','acceptance','final','holdout')
        rec=json.loads((cache/(n+'.json')).read_text());f=cache/(n+'.npz');assert rec['cache_sha256']==B.sha(f) and rec['data_sha256']==r['data_sha256'] and rec['model_sha256']==EXPECTED_MODEL
        items.append((r,p,f,rec))
    assert len({r['scenario']['geometry_hash'] for r,_,_,_ in items})==len(items)
    return items
def load(item):
    r,p,f,rec=item;s=r['scenario'];e=B.schema(p);e.update(id=s['id'],climate=s['climate_group'],geom=s['geometry_hash'],family=s.get('pulse_family',s.get('occupancy_schedule_group','test')))
    with np.load(f,allow_pickle=False) as z:c={k:z[k] for k in ('p','raw_factor','factor_valid','head','supported','decision_time','room_names','expected_count')}
    with np.load(p,allow_pickle=False) as z:
        assert np.array_equal(c['head'],z['global_X'][:,0]) and np.array_equal(c['decision_time'],z['decision_time']) and np.array_equal(c['room_names'],z['room_names'])
    assert c['p'].shape[:2]==e['now'].shape and np.max(np.abs(c['p']@np.arange(c['p'].shape[-1])-c['expected_count']))<1e-9
    return e,c
def prep(item):
    e,c=load(item);st=time.monotonic();err,n=verify_capture(c);assert err<1e-9
    t=traces(e,c)
    print(e['id'],'compiled causal trajectories',round(time.monotonic()-st), 'factor parity',err,n,flush=True)
    joblib.dump(t,OUT/'traces'/(e['id']+'.joblib'),compress=2)
    return e['id'],dict(factor_error=err,factor_valid=n,decisions=len(e['now']),supported=int(c['supported'].sum()))
def score_metrics(e,c,t,pred):
    # All registered FIT/test usually supported; if a frozen base row is
    # unavailable, preserve its unsupported status and compare only common rows.
    ok=c['supported'].all(1);ss=t['seen']
    if ok.all():
        a=MET.measure(e,pred,dict(seen=ss))
        b=MET.measure(e,dict(pred,map=pred['factor_map']),dict(seen=ss))
    else:
        ee={k:(v[ok] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(ok) else v) for k,v in e.items()}
        rr={k:(v[ok] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(ok) else v) for k,v in pred.items()}
        a=MET.measure(ee,rr,dict(seen=ss[ok]));b=MET.measure(ee,dict(rr,map=rr['factor_map']),dict(seen=ss[ok]))
        # Transfer diagnostics require contiguous valid 5-minute observations:
        # suppress if any unsupported row, avoiding false adjacency.
        for st in a:
            for k in list(a[st]):
                if 'transfer' in k or 'changed_room' in k or 'same_positive_total' in k:a[st][k]=0
    for st,mm in MET.masks(ss).items():
        a[st]['factor_map_abs']=b[st]['map_abs'];a[st]['factor_map_exact']=b[st]['map_exact'];a[st]['factor_map_positive_abs']=b[st]['positive_map_abs'];a[st]['factor_map_positive_exact']=b[st]['positive_map_exact']
        a[st]['corrected_decisions']=int((pred['corrected']&mm).sum());a[st]['unsupported_decisions']=int((~ok&mm).sum())
    return a
def future_metrics(e,c,t):
    """Causal *unconditioned* 60-minute-ahead room categorical profile forecast.
    Target is observed-count interval of decision t+12, no future aggregate.
    Report common-history support among clock and trajectory at 5/10 days.
    """
    y=e['now'].astype(int);T,R=y.shape;out={};s,wd=clock(e)
    target=y[12:];future=t['future60'];support=np.ones((T-12,R),bool)
    for n,p in future.items():support&=(p[:-12].sum(-1)>1-1e-5)
    support&=((s[:-12]+12)<288)[:,None]
    for n,p in future.items():
        q=p[:-12];k=np.arange(q.shape[-1]);mean=q@k;mode=q.argmax(-1);med=(q.cumsum(-1)<.5).sum(-1);rps=((q.cumsum(-1)[...,:-1]-(target[...,None]<=k[:-1]))**2).sum(-1)
        z={}
        for st,m in MET.masks(t['seen'][:-12]).items():
            mask=support&m[:,None];pos=mask&(target>0);z[st]=dict(n=int(mask.sum()),mean_abs=float(np.abs(mean-target)[mask].sum()),mode_abs=float(np.abs(mode-target)[mask].sum()),median_abs=float(np.abs(med-target)[mask].sum()),mode_exact=int(((mode==target)&mask).sum()),rps_sum=float(rps[mask].sum()),positive_n=int(pos.sum()),positive_mode_abs=float(np.abs(mode-target)[pos].sum()),positive_mean_abs=float(np.abs(mean-target)[pos].sum()),positive_rps_sum=float(rps[pos].sum()))
        out[n]=z
    return out
def metrics(item,t,weights):
    e,c=load(item);r={};baseline=None
    for n in MODES:
        q=prediction(c,t,weights.get(n));r[n]=score_metrics(e,c,t,q)
        if n=='original':baseline=q['p']
        no_history=t['seen']==0
        if n!='original' and no_history.any():
            assert np.array_equal(q['p'][no_history],baseline[no_history])
    return e['id'],dict(climate=e['climate'],family=e['family'],models=r,future60=future_metrics(e,c,t))
def fit_fold(climate):
    items=DATA;train=[v for v in items if v[0]['scenario']['climate_group']!=climate];test=[v for v in items if v[0]['scenario']['climate_group']==climate];st=time.monotonic()
    with threadpool_limits(limits=1):
        vv=[load(v) for v in train];es=[e for e,c in vv];cc=[c for e,c in vv];tt=[joblib.load(OUT/'traces'/(e['id']+'.joblib')) for e in es]
        weights,info=fit_weights(es,cc,tt);B.dump(OUT/(climate+'_weights.json'),dict(weights={n:w.tolist() for n,w in weights.items()},info=info))
        print(climate,'weights fit',round(time.monotonic()-st),{n:w.tolist() for n,w in weights.items()},flush=True)
        rows={}
        for item in test:
            e,c=load(item);n=e['id'];t=joblib.load(OUT/'traces'/(n+'.joblib'));_,rows[n]=metrics(item,t,weights)
        print(climate,'OOF complete',round(time.monotonic()-st),flush=True);return climate,rows
def combine(rows):
    out={}
    for r in rows:
        for k,v in r.items():out[k]=out.get(k,0)+v
    return out
def aggregate(rows):
    ids=list(rows);groups=[('all',ids),*[(n,[k for k in ids if rows[k]['family']==n]) for n in sorted({v['family'] for v in rows.values()})],*[(k,[k]) for k in ids]]
    result={}
    for g,ii in groups:
        r=result[g]={'models':{},'future60':{}}
        for n in MODES:r['models'][n]={st:combine([rows[k]['models'][n][st] for k in ii]) for st in MET.AGE}
        for n in ('clock5','clock10','traj5','traj10'):r['future60'][n]={st:combine([rows[k]['future60'][n][st] for k in ii]) for st in MET.AGE}
    return result
def ranking(summary):
    z=summary['all']['models']
    def key(n):
        r=z[n]['all'];return r['map_abs']/r['room_ticks'],r['positive_map_abs']/max(1,r['positive_ticks']),r['rps_sum']/r['room_ticks'],MODES.index(n)
    return sorted(MODES,key=key)
def train(root,cache,out):
    global DATA,OUT
    DATA=load_index(root,cache,True);OUT=out;out.mkdir(exist_ok=False,parents=True);(out/'traces').mkdir()
    src=Path(__file__).parent
    B.dump(out/'plan.json',dict(data={r['scenario']['id']:r['data_sha256'] for r,_,_,_ in DATA},cache={r['scenario']['id']:v['cache_sha256'] for r,_,_,v in DATA},base_model=EXPECTED_MODEL,source={p:B.sha(src/p) for p in ('trajectory.py','factor_dp.py','benchmark_trajectory.py','schema.py','metrics.py')},scope='9 long FIT only whole-climate; original frozen temporal-state control; exact factor conditioning shadow, no current-day true labels, no prior CAL or opened newer test panels',modes=MODES,features=FEATURES,primary='joint product-of-posterior-marginals MAP MAE (same decoder as earlier benchmark); posterior mean/median/RPS; factor-product MAP auxiliary decoder',future='secondary 60m unconditioned historical target profile diagnostic at t+12 current-count interval; no actual future total or current-day future samples; common support same local day',rank='all-family joint-MAP MAE then occupied-count MAE then RPS, baseline included; retain best correction separately even if baseline wins'))
    cachechecks={}
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as pool:
        for n,r in pool.map(prep,DATA):cachechecks[n]=r
    B.dump(out/'factor_verification.json',cachechecks)
    rows={}
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as pool:
        for cl,r in pool.map(fit_fold,('fairbanks','phoenix','singapore')):rows.update(r)
    agg=aggregate(rows);rank=ranking(agg);correction=next(n for n in rank if n!='original')
    B.dump(out/'development.json',rows);B.dump(out/'development_summary.json',agg);B.dump(out/'nomination.json',dict(primary=rank[0],best_correction=correction,rank=rank))
    for n,s in agg['all']['models'].items():
        r=s['all'];print(n,'mae',r['map_abs']/r['room_ticks'],'factorMAP',r['factor_map_abs']/r['room_ticks'],'occupied',r['positive_map_abs']/r['positive_ticks'],'RPS',r['rps_sum']/r['room_ticks'],flush=True)
    vv=[load(v) for v in DATA];es=[e for e,c in vv];cc=[c for e,c in vv];tt=[joblib.load(out/'traces'/(e['id']+'.joblib')) for e in es]
    ww,info=fit_weights(es,cc,tt);B.dump(out/'weights.json',{n:w.tolist() for n,w in ww.items()});B.dump(out/'fit_receipt.json',info)
    B.dump(out/'freeze.json',dict(base_model_sha=EXPECTED_MODEL,weights_sha256=B.sha(out/'weights.json'),nomination_sha256=B.sha(out/'nomination.json'),plan_sha256=B.sha(out/'plan.json'),scorer_sha256=B.sha(Path(__file__)),trace_hash={r['scenario']['id']:B.sha(out/'traces'/(r['scenario']['id']+'.joblib')) for r,_,_,_ in DATA}))
    print('FROZEN',rank,ww,flush=True)
def score(frozen,root,cache,out):
    assert not out.exists();rec=json.loads((frozen/'freeze.json').read_text());assert rec['base_model_sha']==EXPECTED_MODEL
    for f,k in [('weights.json','weights_sha256'),('plan.json','plan_sha256'),('nomination.json','nomination_sha256')]:assert B.sha(frozen/f)==rec[k]
    assert B.sha(Path(__file__))==rec['scorer_sha256']
    weights={n:np.asarray(w) for n,w in json.loads((frozen/'weights.json').read_text()).items()};items=load_index(root,cache,False);rows={};checks={}
    for item in items:
        e,c=load(item);er,n=verify_capture(c);assert er<1e-9;t=traces(e,c);id,r=metrics(item,t,weights);rows[id]=r;checks[id]=dict(factor_error=er,factor_valid=n,decisions=len(e['now']),supported=int(c['supported'].sum()));print(id,'scored',flush=True)
    B.dump(out,dict(receipt=rec,data={r['scenario']['id']:r['data_sha256'] for r,_,_,_ in items},cache={r['scenario']['id']:v['cache_sha256'] for r,_,_,v in items},factor_verification=checks,results=rows,summary=aggregate(rows)))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1]=='train':train(*map(Path,sys.argv[2:]))
        elif sys.argv[1]=='score':score(*map(Path,sys.argv[2:]))
