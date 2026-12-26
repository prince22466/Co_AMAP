"""Fit monotonic corroboration threshold on separate known development scenarios.

No target engineering replay observations are consulted. This is a conservative
training gate, NOT a confidence interval; correlated observations aren't iid.
"""
import hashlib,json,numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROTO=HERE/'protocol_vacancy.json'
CONFIG={'tr-count02':'fairbanks','tr-count03':'fairbanks','tr-count06':'phoenix','tr-count08':'singapore','tr-count09':'singapore'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load():
    src={}
    for case,climate in CONFIG.items():
        p=HERE/f'result-{case}-v73.private-risk.npz'
        r=json.loads((HERE/f'result-{case}-v73.json').read_text())
        if not (r['case']==case and r['arm']=='v73' and r['steps']==2592
                and r['actual_label_timeline_verified']
                and r['notebook_sha256']=='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'):
            raise ValueError('bad replay receipt')
        with np.load(p,allow_pickle=False) as f:x=f['rows']
        if x.ndim!=3 or x.shape[-1]!=13 or np.any(np.diff(x[:,0,0])<=0):
            raise ValueError('malformed risk rows')
        mask=x[:,:,1]>0
        actual=(x[:,:,5]==0)&(x[:,:,6]==0)
        confidence=np.minimum(x[:,:,3],x[:,:,4])
        confidence=np.where(np.isfinite(confidence)&(confidence>=0)&(confidence<=1),confidence,np.nan)
        src[case]=(climate,x,mask,actual,confidence,sha(p))
    return src
def scores(data,threshold):
    by={}
    for c,(climate,x,mask,actual,confidence,_) in data.items():
        admitted=mask&(confidence>=threshold) if threshold is not None else np.zeros_like(mask)
        good=admitted&actual
        last=np.concatenate([np.zeros((1,x.shape[1]),bool),good[:-1]],axis=0)
        consecutive=np.concatenate([[False],np.diff(x[:,0,0])==1])
        starts=int((good & (~last|~consecutive[:,None])).sum())
        by[c]=dict(climate=climate,raw_true=int((mask&actual).sum()),raw_false=int((mask&~actual).sum()),
            retained_true=int(good.sum()),retained_false=int((admitted&~actual).sum()),true_spells=starts)
    grouped={}
    for a in by.values():
        g=grouped.setdefault(a['climate'],dict(retained_true=0,retained_false=0,true_spells=0))
        for k in g:g[k]+=a[k]
    return dict(cases=by,climates=grouped,true=sum(a['retained_true'] for a in by.values()),
        false=sum(a['retained_false'] for a in by.values()),
        climate_support=sum(a['true_spells']>=3 for a in grouped.values()))
def fit(data):
    # For q>=tau admission, the least threshold above all observed false
    # scores maximizes coverage under zero errors. If that maximal set fails
    # the separate-climate spell gate, every more restrictive set fails.
    bad=[s[4][s[2]&~s[3]&np.isfinite(s[4])] for s in data.values()]
    bad=np.concatenate(bad)
    threshold=float(np.nextafter(bad.max(),np.inf)) if len(bad) else 0.
    q=scores(data,threshold)
    ok=threshold<=1 and not q['false'] and q['climate_support']>=2
    return (threshold if ok else None),q,threshold
def main():
    data=load();selected,best,candidate=fit(data)
    holdout={}
    for g in sorted(set(CONFIG.values())):
        fitdata={c:v for c,v in data.items() if v[0]!=g}
        testdata={c:v for c,v in data.items() if v[0]==g}
        tau,cal,trial=fit(fitdata)
        holdout[g]=dict(threshold=tau,trial_threshold=trial,trial_fit=cal,test=scores(testdata,tau))
    out=dict(protocol_sha256=sha(PROTO),selected_threshold=selected,trial_threshold=candidate,
        trial_fit=best,pooled_selected=scores(data,selected),leave_climate_out=holdout,
        raw_threshold_zero=scores(data,0.),risk_data_hashes={c:v[-1] for c,v in data.items()},
        note='Threshold fit uses correlated known-FIT proposals only. Whole-climate audit is not independent of V72 base training. No threshold can be learned if support gate fails.')
    (HERE/'calibration.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:out[k] for k in ('selected_threshold','trial_threshold','trial_fit','leave_climate_out')},indent=2))
if __name__=='__main__':main()
