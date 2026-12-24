"""Read verified matched 50-minute case data; no long-horizon labels are required."""
import csv
import json
from pathlib import Path
import numpy as np
from contrast_model import HERE,C6,encode,digest,EPS

def require(ok,why):
    if not ok:raise ValueError(why)

def rows(p):
    with p.open() as f:
        for l in f:
            if l.strip():yield json.loads(l)

def read_pairs(path,phase):
    out=[]
    for p in rows(path):
        a,b=p['incumbent'],p['challenger']
        keys=('case','layout','weather','state_id','tick','ahu','split')
        require(p['split']==phase and all(a[k]==b[k] for k in keys) and a['split']==phase
                and a['role']=='native' and b['role']=='alternative'
                and a['candidate_index']!=b['candidate_index'] and p['candidate_index']==b['candidate_index']
                and a['candidate_index']==b['incumbent_index']
                and all(p.get(k,a[k])==a[k] for k in keys),'paired state/role identity mismatch')
        xa,xb=encode(a),encode(b)
        for k,r in [('incumbent_X',xa),('challenger_X',xb)]:
            if k in p:require(np.array_equal(np.array(p[k],float),r),'stored exact pooled vector mismatch')
        receipt=p['outcome_receipt'];o=receipt['outcome_10']
        aa=np.array(o['incumbent'],float);bb=np.array(o['challenger'],float);d=np.array(o['delta'],float)
        den=float(o['relative_to_incumbent_total'])
        require(o['n']==10 and aa.shape==bb.shape==d.shape==(7,) and np.isfinite(np.r_[aa,bb,d,den]).all()
                and np.allclose(d,bb-aa,rtol=1e-10,atol=EPS)
                and np.isclose(den,sum(aa[:3]),rtol=1e-10,atol=EPS),'invalid actual 10-step paired label')
        adv=p.get('adv_10')
        require((den<=EPS and adv is None) or (den>EPS and np.allclose(adv,d[:3]/den,rtol=1e-10,atol=EPS)),
                'measured baseline normalization mismatch')
        for z,raw in ((a,aa),(b,bb)):
            require(np.allclose(np.array(z['total_10'],float),raw[:3],rtol=1e-10,atol=EPS),'short branch measured label mismatch')
            if 'immediate' in z and 'tail_10' in z:
                require(np.allclose(np.array(z['immediate'])+np.array(z['tail_10']),raw[:3],rtol=1e-10,atol=EPS),
                        'measured immediate plus 9-step tail mismatch')
        for role,v in (('incumbent',aa),('challenger',bb)):
            s=receipt['safety'][role]['full']
            require(s['n']==10 and float(s['cold_room_steps'])==v[5] and float(s['hot_room_steps'])==v[6]
                    and np.isfinite([s[k] for k in ('cold_room_steps','hot_room_steps','worst_cold_K','worst_hot_K')]).all()
                    and min(s[k] for k in ('cold_room_steps','hot_room_steps','worst_cold_K','worst_hot_K'))>=0,'incomplete room safety')
        require(receipt['safety']['incumbent']['full']['occupied_room_steps']==receipt['safety']['challenger']['full']['occupied_room_steps'],
                'unmatched per-room occupancy')
        require(np.isfinite(a['native_score']) and np.isfinite(b['native_score']),'nonfinite native score')
        out.append(dict({k:a[k] for k in keys},candidate_index=b['candidate_index'],incumbent_index=a['candidate_index'],
                    xa=xa,xb=xb,na=float(a['native_score']),nb=float(b['native_score']),
                    y=d[:3],den=den,receipt=receipt))
    require(len({(r['state_id'],r['candidate_index']) for r in out})==len(out),'duplicate evaluated menu alternative')
    # All alternatives in a state share truly the same native branch and features.
    states={}
    for r in out:
        k=r['state_id'];ref=states.setdefault(k,r)
        require(np.array_equal(ref['xa'],r['xa']) and ref['na']==r['na'] and ref['incumbent_index']==r['incumbent_index']
                and ref['receipt']['outcome_10']['incumbent']==r['receipt']['outcome_10']['incumbent']
                and ref['receipt']['safety']['incumbent']==r['receipt']['safety']['incumbent'],'inconsistent menu incumbent')
    return out

def manifest_rows(phase):
    with (HERE/'manifest.tsv').open() as f:return [r for r in csv.DictReader(f,delimiter='\t') if r['split']==phase]

def load_panel(folder,phase):
    s=json.loads((folder/'summary.json').read_text())
    expected={r['case']:r for r in manifest_rows(phase)}
    require(s['split']==phase and s['manifest_sha256']==digest(HERE/'manifest.tsv')
            and s['source_hashes_sha256']==digest(HERE/'source_hashes.json')
            and len(s['cases'])==len(expected)
            and {r['case'] for r in s['cases']}==set(expected),'incomplete/wrong case panel or source lock')
    require(s['pairs_sha256']==digest(folder/'pairs.jsonl'),'canonical matched stream digest mismatch')
    require(phase!='train' or s['frozen_model_sha256'] is None,'unexpected pre-existing C8 fit in development collector')
    rr=read_pairs(folder/'pairs.jsonl',phase)
    require(len(rr)==s['paired_alternatives'],'combined pair count mismatch')
    for r in rr:require(r['case'] in expected and r['layout']+'/'+r['weather']==expected[r['case']]['scenario'],'unexpected pair case')
    counts={c:sum(r['case']==c for r in rr) for c in expected}
    # All empty cases remain represented in the verified panel summary.
    for r in s['cases']:
        c=r['case'];these=[z for z in rr if z['case']==c]
        require(int(r['pairs'])==int(r['paired_alternatives'])==counts[c]
                and int(r['states'])==len({z['state_id'] for z in these})
                and r['layout']+'/'+r['weather']==expected[c]['scenario'],
                'receipt case identity/pair count mismatch')
    require(sum(counts.values())==s['pairs']==s['paired_alternatives']
            and s['states']==len({r['state_id'] for r in rr}),'combined case/state count mismatch')
    return rr,s
