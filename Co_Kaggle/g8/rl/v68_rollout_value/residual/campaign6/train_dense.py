"""Fit on verified development files, freeze all parameters before blind collection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from feature_archive import pack,load,source_signature,ARRAYFILE
from dense_value import (EPS,H,HEADS,FULL_SPECS,PENALTIES,digest,weights,cell,groups,fit,predict,values,
    mae,loss_ratio,create_bank,support,read_facts,read_pairs)

HERE=Path(__file__).resolve().parent

def array(x):return np.array(x,float)
def save(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def verify_panel(path,phase):
    s=json.loads((path/'summary.json').read_text())
    manifest=list(csv.DictReader((HERE/'manifest.tsv').open(),delimiter='\t'))
    expected={r['case']:r for r in manifest if r['split']==phase}
    if (s['split']!=phase or s['manifest_sha256']!=digest(HERE/'manifest.tsv') or
        {r['case'] for r in s['cases']}!=set(expected)):
        raise ValueError('incomplete or wrong verified phase')
    if (path/'factual.jsonl').is_file():rows,x,y=read_facts(path/'factual.jsonl',phase)
    else:rows,x,y,_=load(path,phase)
    pairs=read_pairs(path/'pairs.jsonl',phase)
    if len(rows)!=s['factual_rows'] or len(pairs)!=s['paired_alternatives']:raise ValueError('summary counts mismatch')
    for r in rows+pairs:
        e=expected[r['case']]
        if r['layout']+'/'+r['weather']!=e['scenario']:raise ValueError('wrong layout/weather')
    if {r['case'] for r in rows}!=set(expected):raise ValueError('missing a manifest factual scenario')
    origin={r['state_id']:i for i,r in enumerate(rows)}
    for r in pairs:
        j=origin.get(r['state_id'])
        if j is None or not np.array_equal(x[j],r['xa']):raise ValueError('paired incumbent not present in factual archive')
        for k,h in enumerate(H):
            if not np.allclose(y[j,0]+y[j,k+1],r['receipt']['outcome_'+h]['incumbent'][:3],rtol=1e-10,atol=1e-12):
                raise ValueError('paired incumbent target differs from factual label')
    return rows,x,y,pairs,s

def comparison_predictions(model,bank,pairs):
    if not pairs:return []
    aa=np.stack([r['xa'] for r in pairs]);bb=np.stack([r['xb'] for r in pairs])
    av=values(predict(model,aa));bv=values(predict(model,bb))
    sa=support(model,bank,aa);sb=support(model,bank,bb)
    return [dict(r,raw=b-a,inc=a,supported=(ia['within'] and ib['within']),
                 support_inc=ia,support_alt=ib) for r,a,b,ia,ib in zip(pairs,av,bv,sa,sb)]

def calibrate(rows):
    if any(r['split']!='train' for r in rows):raise ValueError('paired calibration refuses blind rows')
    if not rows:return dict(scales=np.ones((3,3)).tolist(),native_scales=[0.]*3,cases=[],pairs=0)
    w=weights(rows);q=np.array([r['raw'] for r in rows]);y=np.array([r['y'] for r in rows])
    z=np.array([r['native_delta'] for r in rows]);cases=sorted({r['case'] for r in rows})
    energy=np.einsum('n,nij->ij',w,q*q);cross=np.einsum('n,nij->ij',w,q*y)
    prior=energy/len(cases)
    scales=np.maximum(0,np.divide(cross+prior,energy+prior,out=np.ones_like(energy),where=energy>1e-30))
    nden=float(w@(z*z))
    ns=np.maximum(0,(w*z)@y.sum(axis=2)/nden) if nden>1e-30 else np.zeros(3)
    return dict(scales=scales.tolist(),native_scales=ns.tolist(),cases=cases,pairs=len(rows))

def putcal(rows,cal):
    return [dict(r,cal=r['raw']*array(cal['scales']),native=r['native_delta']*array(cal['native_scales']))
            for r in rows]

def safety_pass(receipt):
    for win in ('full','opening_first_hour'):
        a=receipt['safety']['incumbent'][win];b=receipt['safety']['challenger'][win]
        if a is None or b is None:return False
        for f in ('cold_room_steps','hot_room_steps','worst_cold_K','worst_hot_K'):
            if b[f]>a[f]+EPS:return False
    return True

def good(y,den):
    return bool(y[0]<-EPS and y[1]<-EPS and y[2]<=EPS and sum(y)<=-.001*den)

def state_pick(rr,score,eligible):
    ids=np.asarray(score);mask=np.asarray(eligible,bool);out=np.zeros(len(rr),bool)
    for g in groups([r['state_id'] for r in rr]):
        avail=[i for i in g if mask[i]]
        if avail:out[min(avail,key=lambda i:(ids[i],rr[i]['candidate_index']))]=True
    return out

def apply_guard(rr,h,gate):
    if not rr or gate['threshold'] is None:return np.zeros(len(rr),bool)
    k=H.index(h);p=np.array([r['cal'][k] for r in rr]);up=p+gate['margin']
    # Decision denominator is predicted incumbent loss, never measured counterfactual data.
    den=np.maximum(EPS,np.asarray([r['inc'][k].sum() for r in rr]))
    gain=-p.sum(1)/den
    ok=np.asarray([r['supported'] for r in rr])&(up[:,0]<-EPS)&(up[:,1]<-EPS)&(up[:,2]<=EPS)&(gain>gate['threshold'])
    return state_pick(rr,-gain,ok)

def learn_gate(rr,h):
    if any(r['split']!='train' for r in rr):raise ValueError('guard uses training only')
    if not rr:return dict(margin=None,threshold=None,reason='missing honest paired OOF')
    k=H.index(h);ys=np.array([r['y'][k] for r in rr]);pred=np.array([r['cal'][k] for r in rr])
    margin=np.maximum(0.,(ys-pred).max(0))
    denom=np.maximum(EPS,np.asarray([r['inc'][k].sum() for r in rr]));gain=-pred.sum(1)/denom
    grid=[]
    for threshold in sorted(set([0.,*gain[gain>0].tolist()])):
        rule=dict(margin=margin.tolist(),threshold=float(threshold));choice=apply_guard(rr,h,rule)
        selected=[r for r,m in zip(rr,choice) if m]
        qualified=[r for r in selected if good(r['y'][k],r['den'][k]) and safety_pass(r['receipt'])]
        if len(qualified)==len(selected) and len({r['layout'] for r in qualified})>=2:
            gs=groups([r['state_id'] for r in rr]);cost=[]
            for g in gs:cost.append(sum(sum(rr[i]['y'][k])/rr[i]['den'][k] for i in g if choice[i]))
            grid.append((float(weights([rr[g[0]] for g in gs])@np.array(cost)),float(threshold)))
    threshold=min(grid,key=lambda x:(x[0],-x[1]))[1] if grid else None
    return dict(margin=margin.tolist(),threshold=threshold,pair_count=len(rr),candidate_thresholds=len(set(gain.tolist())),
                reason='zero violation OOF gains on two layouts' if grid else 'no validated material and room-safe gains on two layouts')

class Trainer:
    def __init__(self,rows,x,y,pairs):
        self.rows=rows;self.x=x;self.y=y;self.pairs=pairs
        self.cases=sorted({r['case'] for r in rows});self.cells={r['case']:cell(r) for r in rows}
        self.fit_cache={};self.select_cache={};self.bank_cache={}
    def indices(self,cases):
        cs=set(cases);return np.array([i for i,r in enumerate(self.rows) if r['case'] in cs],int)
    def splits(self,cases):
        for g in sorted({self.cells[c] for c in cases}):
            va=tuple(c for c in cases if self.cells[c]==g)
            tr=tuple(c for c in cases if all(a!=b for a,b in zip(self.cells[c],g)))
            if tr:yield g,tr,va
    def model(self,cases,feat,spec):
        key=tuple(sorted(cases)),feat,spec
        if key not in self.fit_cache:
            ix=self.indices(cases);rr=[self.rows[i] for i in ix]
            self.fit_cache[key]=fit(rr,self.x[ix],self.y[ix],feat,*spec)
        return self.fit_cache[key]
    def bank(self,cases,spec):
        key=tuple(sorted(cases)),spec
        if key not in self.bank_cache:
            ix=self.indices(cases);rr=[self.rows[i] for i in ix]
            self.bank_cache[key]=create_bank(self.model(cases,'full',spec),rr,self.x[ix])
        return self.bank_cache[key]
    def select(self,cases,feat):
        key=tuple(sorted(cases)),feat
        if key in self.select_cache:return self.select_cache[key]
        specs=FULL_SPECS if feat=='full' else [('linear',p) for p in PENALTIES]
        pri=[];actual=[];rows=[];pred={s:[] for s in specs}
        for g,tr,va in self.splits(cases):
            ids=self.indices(va);xx=self.x[ids]
            rows.extend(self.rows[i] for i in ids);actual.append(self.y[ids])
            pri.append(predict(self.model(tr,'clock',('constant',.3)),xx))
            for s in specs:pred[s].append(predict(self.model(tr,feat,s),xx))
        scores=[]
        if actual:
            target=np.concatenate(actual);center=mae(rows,target,np.concatenate(pri))
            for s in specs:
                rep=mae(rows,target,np.concatenate(pred[s]))
                scores.append(dict(arch=s[0],penalty=s[1],relative_head_mae=loss_ratio(rep,center),
                                   measured_head_mae=rep))
            best=min(scores,key=lambda s:(round(s['relative_head_mae'],12),s['arch']!='linear',-s['penalty']))
            spec=(best['arch'],best['penalty'])
        else:spec=('linear',.3)
        val=(spec,scores)
        self.select_cache[key]=val
        return val
    def pair_oof(self,cases,spec):
        rows=[];man=[]
        for g,tr,va in self.splits(cases):
            rr=[r for r in self.pairs if r['case'] in va]
            if rr:
                m=self.model(tr,'full',spec)
                rows.extend(comparison_predictions(m,self.bank(tr,spec),rr))
                man.append(dict(validation=list(g),fit_cases=list(tr),
                                fit_layouts=m['fit_layouts'],fit_cities=m['fit_cities']))
        return rows,man
    def build(self):
        outer=[];man=[];allcases=tuple(self.cases)
        for group,tr,va in self.splits(allcases):
            rr=[r for r in self.pairs if r['case'] in va]
            if not rr:continue
            spec,_=self.select(tr,'full');base=self.model(tr,'full',spec)
            inner,iman=self.pair_oof(tr,spec);cal=calibrate(inner)
            pred=comparison_predictions(base,self.bank(tr,spec),rr);outer.extend(putcal(pred,cal))
            man.append(dict(validation=list(group),validation_cases=list(va),fit_cases=list(tr),
                fit_layouts=base['fit_layouts'],fit_cities=base['fit_cities'],
                selected_arch=spec[0],selected_penalty=spec[1],inner_pair_folds=iman,inner_calibration=cal))
        heads={h:learn_gate(outer,h) for h in H}
        selected,grid=self.select(allcases,'full')
        spec_reports={'full':grid};baselines={'constant':self.model(allcases,'clock',('constant',.3))}
        for feat in ('clock','observed'):
            s,g=self.select(allcases,feat);baselines[feat]=self.model(allcases,feat,s);spec_reports[feat]=g
        main=self.model(allcases,'full',selected)
        model=dict(selected_model=main,baselines=baselines,bank=self.bank(allcases,selected),
                   pair_calibration=calibrate(outer),guard=heads)
        details=[dict(case=r['case'],layout=r['layout'],weather=r['weather'],state_id=r['state_id'],
                    candidate_index=r['candidate_index'],raw=r['raw'].tolist(),calibrated=r['cal'].tolist(),
                    actual=r['y'].tolist(),supported=r['supported']) for r in outer]
        report=dict(cases=allcases,factual_rows=len(self.rows),factual_building_ticks=len({(r['case'],r['tick']) for r in self.rows}),
                    paired_development=len(self.pairs),nested_oof_pairs=len(outer),factual_cv=spec_reports,
                    pair_folds=man,paired_oof_diagnostics=details,guard=heads)
        return model,report

def freeze(panel,out):
    rr,x,y,pairs,s=verify_panel(panel,'train')
    t=Trainer(rr,x,y,pairs);m,rep=t.build()
    m['train_signatures']={'factual.jsonl':source_signature(panel),**{f:digest(panel/f) for f in ('pairs.jsonl','summary.json')}}
    m['schema_sha256']=digest(HERE/'schema.json');m['protocol_sha256']=digest(HERE/'MODEL_PROTOCOL.md')
    m['implementation_sha256']={f:digest(HERE/f) for f in ('dense_value.py','train_dense.py','evaluate_dense.py','feature_archive.py')}
    out.mkdir(parents=True,exist_ok=True)
    if (out/'model.json').exists():raise ValueError('refuses to overwrite a frozen model')
    if (panel/'factual.jsonl').is_file() and not (out/ARRAYFILE).exists():
        pack(rr,x,y,panel/'factual.jsonl',out)
    save(out/'development_report.json',rep);save(out/'model.json',m)
    print('frozen',digest(out/'model.json'),m['selected_model']['arch'],m['selected_model']['penalty'],m['guard'],flush=True)
    return m,rep

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-panel',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();freeze(a.train_panel,a.out)
