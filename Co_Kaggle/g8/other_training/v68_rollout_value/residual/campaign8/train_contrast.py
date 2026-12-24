"""Crossed nested paired learner; physically freeze before any C8 blind data."""
import argparse,json
from pathlib import Path
import numpy as np
from contrast_model import (HERE,C6_PATH,C6_SHA,EPS,SPECS,digest,case_weights,cell,actual,load_prior,
    transformations,fit,prediction,historical_prior,native_scale,error,support_bank,support)
from panel import load_panel,manifest_rows

def write(path,d):
    with path.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')

def groups(rows):
    out={}
    for i,r in enumerate(rows):out.setdefault(r['state_id'],[]).append(i)
    return list(out.values())

def choose(rows,score,eligible=None):
    if eligible is None:eligible=np.asarray(score)<-EPS
    out=np.zeros(len(rows),bool)
    for ids in groups(rows):
        take=[i for i in ids if eligible[i]]
        if take:out[min(take,key=lambda i:(score[i],rows[i]['candidate_index']))]=True
    return out

def strict_safe(r):
    s=r['receipt']['safety'];a=s['incumbent']['full'];b=s['challenger']['full']
    return all(b[k]<=a[k]+EPS for k in ('cold_room_steps','hot_room_steps','worst_cold_K','worst_hot_K'))

def material(r):
    y=r['y'];den=r['den']
    return den>EPS and y[0]<-EPS and y[1]<-EPS and y[2]<=EPS and sum(y)<=-.001*den

def guard_choices(rows,p,supp,inc,guard):
    if guard['threshold'] is None:return np.zeros(len(rows),bool)
    p=np.asarray(p);up=p+np.array(guard['margin']);rawden=np.asarray(inc).sum(1);den=np.maximum(EPS,rawden);gain=-p.sum(1)/den
    ok=supp&(rawden>EPS)&(up[:,0]<-EPS)&(up[:,1]<-EPS)&(up[:,2]<=EPS)&(gain>guard['threshold'])
    return choose(rows,-gain,ok)

def learn_guard(rows,p,supp,inc):
    if any(r['split']!='train' for r in rows):raise ValueError('guard uses train only')
    y=actual(rows);margin=np.maximum(0,(y-p).max(0));den=np.maximum(EPS,inc.sum(1));gain=-p.sum(1)/den
    options=[]
    ids=groups(rows);w=case_weights([rows[g[0]] for g in ids])
    for th in sorted({0.,*gain[gain>0].tolist()}):
        guard=dict(margin=margin.tolist(),threshold=float(th))
        pick=guard_choices(rows,p,supp,inc,guard);rr=[r for r,o in zip(rows,pick) if o]
        if len({r['layout'] for r in rr})>=2 and all(material(r) and strict_safe(r) for r in rr):
            v=[sum(sum(rows[i]['y'])/rows[i]['den'] for i in g if pick[i]) for g in ids]
            options.append((float(w@np.array(v)),float(th)))
    th=min(options,key=lambda x:(x[0],-x[1]))[1] if options else None
    return dict(margin=margin.tolist(),threshold=th,reason=('strict material wins across two dev layouts'
                if options else 'no nested OOF strict material wins on two layouts'),oof_pairs=len(rows))

def tiekey(v):
    spec,err=v
    return (round(err['absolute_total'],15),round(float(np.mean(err['absolute_components'])),15),
            spec[1]!='plain',spec[0]!='direct',-spec[2])

class Trainer:
    def __init__(self,rows,prior):
        self.rows=rows;self.prior=prior;self.cases=tuple(sorted({r['case'] for r in rows}))
        self.cells={r['case']:cell(r) for r in rows}
        self.geom={};self.models={};self.selects={};self.banks={}
    def subset(self,cases):
        cs=set(cases);return [r for r in self.rows if r['case'] in cs]
    def splits(self,cases):
        for g in sorted({self.cells[c] for c in cases}):
            tr=tuple(c for c in cases if all(a!=b for a,b in zip(self.cells[c],g)))
            va=tuple(c for c in cases if self.cells[c]==g)
            if tr:yield g,tr,va
    def model(self,cases,spec):
        key=tuple(sorted(cases));mkey=(key,spec)
        if key not in self.geom:self.geom[key]=transformations(self.subset(key))
        if mkey not in self.models:self.models[mkey]=fit(self.subset(key),self.geom[key],self.prior,spec)
        return self.models[mkey]
    def bank(self,cases):
        key=tuple(sorted(cases))
        if key not in self.banks:self.banks[key]=support_bank(self.subset(key))
        return self.banks[key]
    def select(self,cases):
        key=tuple(sorted(cases))
        if key in self.selects:return self.selects[key]
        rr=[];pred={s:[] for s in SPECS};folds=[]
        for g,tr,va in self.splits(cases):
            cur=self.subset(va);rr.extend(cur)
            for s in SPECS:pred[s].append(prediction(cur,self.model(tr,s),self.prior))
            folds.append(dict(validation_layout=g[0],validation_city=g[1],fit_cases=list(tr),validation_cases=list(va)))
        if not rr or {r['case'] for r in rr}!=set(cases):raise ValueError('insufficient crossed groups; no honest hyperparameter selection')
        score=[(s,error(rr,actual(rr),np.concatenate(pred[s]))) for s in SPECS]
        best=min(score,key=tiekey)[0];report=dict(scores=[dict(spec=list(s),**e) for s,e in score],folds=folds)
        self.selects[key]=(best,report)
        return best,report
    def train(self):
        rr=[];qs=[];flags=[];native=[];inc=[];folds=[]
        family_preds={s:[] for s in SPECS}
        for g,tr,va in self.splits(self.cases):
            q,inner=self.select(tr);cur=self.subset(va)
            m=self.model(tr,q);rr.extend(cur);qs.extend(prediction(cur,m,self.prior))
            flags.extend(support(cur,self.bank(tr)));scale=native_scale(self.subset(tr))
            native.extend(scale*np.array([r['nb']-r['na'] for r in cur]))
            inc.extend(historical_prior(cur,self.prior)[2])
            for s in SPECS:family_preds[s].extend(prediction(cur,self.model(tr,s),self.prior))
            folds.append(dict(validation_layout=g[0],validation_city=g[1],fit_cases=list(tr),validation_cases=list(va),
                              chosen_spec=list(q),native_scale=scale,inner=inner))
        if len(rr)!=len(self.rows) or {r['case'] for r in rr}!=set(self.cases):raise ValueError('incomplete honest outer predictions')
        a=actual(rr);p=np.array(qs);supp=np.array(flags);b0,b1,_=historical_prior(rr,self.prior)
        guard=learn_guard(rr,p,supp,np.array(inc))
        spec,inner_all=self.select(self.cases);final=self.model(self.cases,spec)
        model=dict(selected=final,native_scale=native_scale(self.rows),guard=guard,bank=self.bank(self.cases),
                   historical_prior_sha256=C6_SHA,fit_cases=list(self.cases),
                   fitted_layouts=sorted({cell(r)[0] for r in self.rows}),fitted_cities=sorted({cell(r)[1] for r in self.rows}))
        base=dict(zero=error(rr,a,np.zeros_like(a)),native_calibrated=error(rr,a.sum(1),np.array(native)),
                  C6_raw=error(rr,a,b0),C6_calibrated=error(rr,a,b1),selected_nested=error(rr,a,p))
        # Fixed-spec outer diagnostics are not chosen using these reported scores.
        family=[dict(spec=list(s),**error(rr,a,np.array(family_preds[s]))) for s in SPECS]
        details=[dict(case=r['case'],layout=r['layout'],weather=r['weather'],state_id=r['state_id'],candidate_index=r['candidate_index'],
            actual=r['y'].tolist(),predicted=v.tolist(),native_total=n,supported=bool(z),C6_raw=e.tolist(),C6_calibrated=f.tolist())
            for r,v,n,z,e,f in zip(rr,p,native,supp,b0,b1)]
        report=dict(fold_count=len(folds),fit_cases=list(self.cases),pairs=len(rr),states=len(groups(rr)),baseline_errors=base,
                  fixed_spec_oof_diagnostics=family,outer_folds=folds,final_selection=inner_all,guard=guard,predictions=details)
        return model,report

def freeze(panel,out):
    r,s=load_panel(panel,'train');prior=load_prior();trainer=Trainer(r,prior);m,rep=trainer.train()
    m.update(train_sources={k:digest(panel/k) for k in ('summary.json','pairs.jsonl')},
             manifest_sha256=digest(HERE/'manifest.tsv'),source_hashes_sha256=digest(HERE/'source_hashes.json'),protocol_sha256=digest(HERE/'MODEL_PROTOCOL.md'),
             implementation_sha256={k:digest(HERE/k) for k in ('contrast_model.py','panel.py','train_contrast.py','evaluate_contrast.py')})
    out.mkdir(parents=True,exist_ok=True)
    rep['full_verified_case_count']=len(s['cases']);rep['zero_paired_cases']=[z['case'] for z in s['cases'] if not z['pairs']]
    write(out/'development_report.json',rep);write(out/'model.json',m)
    print('frozen',digest(out/'model.json'),m['selected']['spec'],m['guard'],flush=True)
    return m,rep

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train-panel',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();freeze(a.train_panel,a.out)
