"""Exact anchored transform of the frozen reviewed V81 controller."""
import ast
def _helper(src,name,transform):
    # Match the original embedded helper's single expression, preserving the
    # rest of the source exactly. Its content is a Python string literal.
    for node in ast.parse(src).body:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and getattr(node.value.func,'id','')=='_v81_install_helper':
            a=node.value.args
            if len(a)==2 and isinstance(a[0],ast.Constant) and a[0].value==name:
                old=ast.get_source_segment(src,node);new=f'_v81_install_helper({name!r}, {transform(a[1].value)!r})'
                assert src.count(old)==1;return src.replace(old,new,1)
    raise ValueError(name)
def _exact(s,old,new):
    assert s.count(old)==1,(old,s.count(old))
    return s.replace(old,new,1)
def pulse(s):
    s=_exact(s,'import numpy as np,copy','import numpy as np,copy\nfrom _g8v82_attempt3 import pulse_normalize,mode_has,model_blend_weight')
    s=_exact(s,'  self.frames.clear();self.previews.clear();self.frame=frame','  self.frames.clear();self.previews.clear();self.frame=frame;self.a3_last=None;self.a3_rows={}')
    s=_exact(s,'   Z=event_features(X,self.x1,self.x2,G,self.g1,self.rn,self.gn);p=self.model.predict_proba(Z);likelihood=np.full((self.n,5),.0001)',"""   Z=event_features(X,self.x1,self.x2,G,self.g1,self.rn,self.gn)
   feat=getattr(getattr(a.response,'_a3_estimator',None),'feat',None)
   norm=pulse_normalize(Z,X,self.rn,feat);Zraw=Z
   self.a3_rows[id(a)]=(Z.copy(),norm.copy())
   if mode_has('norm_pulse'):Z=norm
   elif mode_has('aug_pulse'):Z=np.c_[Z,norm[:,-12:],getattr(a.response,'_a3_native_feat',np.full((len(Z),6),np.nan))]
   p=self.model.predict_proba(Z)
   if mode_has('core_model') and not getattr(a,'_a3_model_core',False):
    base=joblib.load('pulse_base');assert np.array_equal(base.classes_,self.model.classes_)
    p=base.predict_proba(Zraw)
   if mode_has('blend') or mode_has('blend_adaptive'):
    base=joblib.load('pulse_base');assert np.array_equal(base.classes_,self.model.classes_)
    pb=base.predict_proba(Zraw);alpha=model_blend_weight(getattr(a.response,'_a3_estimator',None),self.n,mode_has('blend_adaptive'))[:,None]
    p=(1-alpha)*pb+alpha*p
   likelihood=np.full((self.n,5),.0001)""")
    s=_exact(s,'  _,self.filter,self.lastq,self.flow=self.previews[id(a)]','  _,self.filter,self.lastq,self.flow=self.previews[id(a)]\n  self.a3_last=self.a3_rows.get(id(a))')
    return s
def heat(s):
    s=_exact(s,'import numpy as np','import numpy as np\nfrom _g8v82_attempt3 import heat_normalize,mode_has,model_blend_weight')
    s=_exact(s,'        self.frames.clear();self.previews.clear();self.heat_previews.clear();self.frame=frame','        self.frames.clear();self.previews.clear();self.heat_previews.clear();self.frame=frame;self.a3_last=None;self.a3_rows={}')
    old="        if 'iso_h' in self.model:"
    new="""        feat=getattr(getattr(a.response,'_a3_estimator',None),'feat',None)
        nn=[names[int(j)] for j in self.model['idx']]+(list(self.model['heat_names']) if self.heat is not None else [])
        norm=heat_normalize(Z,nn,X,self.rn,feat);Zraw=Z
        self.a3_rows[id(a)]=(Z.copy(),norm.copy())
        if mode_has('norm_heat'):Z=norm
        elif mode_has('aug_heat') or mode_has('cond_heat'):Z=np.c_[Z,norm[:,-12:],getattr(a.response,'_a3_native_feat',np.full((len(Z),6),np.nan))]
"""+old
    s=_exact(s,old,new)
    old2="            hs=np.array([0]);means=mu[None];probs=prob[None]"
    new2="""            if mode_has('core_model') and not getattr(a,'_a3_model_core',False):
                base=joblib.load('heat_base')
                prob=np.clip(base['iso'].predict(base['clf'].predict_proba(Zraw)[:,1]),.005,.995)
                bm=np.maximum(0.,base['reg'].predict(Zraw));mu=prob*np.clip(bm/np.maximum(prob,.05),1.,12.)
            if mode_has('blend') or mode_has('blend_adaptive'):
                base=joblib.load('heat_base')
                bp=np.clip(base['iso'].predict(base['clf'].predict_proba(Zraw)[:,1]),.005,.995)
                bm=np.maximum(0.,base['reg'].predict(Zraw));bm=bp*np.clip(bm/np.maximum(bp,.05),1.,12.)
                alpha=model_blend_weight(getattr(a.response,'_a3_estimator',None),self.n,mode_has('blend_adaptive'))
                prob=(1-alpha)*bp+alpha*prob;mu=(1-alpha)*bm+alpha*mu
"""+old2
    s=_exact(s,old2,new2)
    s=_exact(s,'            mu=prob*np.clip(mu/np.maximum(prob,.05),1.,12.)','            mu=prob*np.clip(mu if self.model.get("conditional",False) else mu/np.maximum(prob,.05),1.,12.)')
    s=_exact(s,'        self.stream.step(X,G,P)','        self.a3_last=self.a3_rows.get(id(a))\n        self.stream.step(X,G,P)')
    return s
def hybrid(s):
    s=_exact(s,'import numpy as np','import numpy as np\nfrom _g8v82_attempt3 import mode_has,model_core_phase,vacancy_streak')
    old='  v=self.pulse.prepare(a);h=self.heat.prepare(a)'
    new="""  if mode_has('core_model'):
   q=self.frames.get(id(a));a._a3_model_core=False
   if q is not None:
    G=q[1];N=float(G[self.pulse.gn.index('headcount_gateway')]);peak=float(G[self.pulse.gn.index('observed_peak_people')])
    a._a3_model_core=model_core_phase(N,self.pulse.day_peak,peak,a.ctx_hod,a.baseline.morning,a.ctx_now)
"""+old
    s=_exact(s,old,new)
    old2='  v=self.pulse.prepare(a);h=self.heat.prepare(a)'
    new2="""  if mode_has('core_release_short'):
   prior=getattr(self,'a3_vacancy_streak',None)
   a._a3_vacancy_streak=np.zeros(self.n,int) if prior is None else prior.copy()
"""+old2
    s=_exact(s,old2,new2)
    old3='  v=self.pulse.commit(a);h=self.heat.commit(a)'
    new3=old3+"""
  if mode_has('core_release_short'):
   prior=getattr(self,'a3_vacancy_streak',None)
   if prior is None:prior=np.zeros(self.n,int)
   P=np.asarray(getattr(a,'_v83_pocc',None),float);gg=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);hp=np.asarray(getattr(a,'_r3_heat_prob',None),float)
   fp=np.asarray(getattr(a,'_v83_pocc_future',None),float)
   self.a3_vacancy_streak=vacancy_streak(P,gg,cc,hp,fp,prior,getattr(a,'_r3_phase',None))
"""
    s=_exact(s,old3,new3)
    gap='  if f is None or (self.last_clock is not None and (f[0]-self.last_clock)%2016!=1):self.heat_history.clear()'
    s=_exact(s,gap,gap+';self.a3_vacancy_streak=None')
    old4='  self.pulse.reset();self.heat.reset();self.frames.clear();self.heat_history.clear();self.last_clock=None'
    new4=old4+';self.a3_vacancy_streak=None'
    return _exact(s,old4,new4)
def patch(src,physics,addon,mode):
    # Install helper before existing helper modules import it.
    anchor="_v81_install_helper('_g8v81_adaptive_portable_hgb',"
    i=src.index(anchor)
    src=src[:i]+f"_v81_install_helper('_g8v82_attempt3', {physics!r})\n"+src[i:]
    src=_helper(src,'_g8v81_adaptive_pulse_context',pulse)
    src=_helper(src,'_g8v81_adaptive_count_runtime',heat)
    src=_helper(src,'_g8v81_adaptive_hybrid_context',hybrid)
    old='        current, idle = self.response.predict(temperature, outdoor=zone_outdoor, skip_adapt=skip)'
    new="""        self.response._a3_head=readings[2]
        self.response._a3_tick=getattr(self,'_v72_call_tick',None)
"""+old
    src=_exact(src,old,new)
    old="  Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m);margin=np.maximum(float(cfg.get('r4_open_margin',.06)),np.minimum(.25,sig))"
    new=old+"""
  if _a3_enabled('id_lp'):
   est=getattr(a.response,'_a3_estimator',None)
   if est is not None:
    tr=est.trust[sl];gh=np.where(tr,.65*g+.35*est.theta[sl,1],g);mh=np.where(tr,.65*m+.35*est.theta[sl,0],m)
    Z,A=native_model(cur,F,gh,mh,H);B=np.diag(gh);extras=dict(g=gh,m=mh)
    C['a3_lp_id_rooms']+=int(tr.sum())
  if _a3_enabled('cov') or _a3_enabled('cov_safe') or _a3_enabled('cov_fast') or _a3_enabled('cov_horizon') or _a3_enabled('cov_residual') or _a3_enabled('cov_variance') or _a3_enabled('cov_adaptive'):
   est=getattr(a.response,'_a3_residual',None) if (_a3_enabled('cov_residual') or _a3_enabled('cov_variance') or _a3_enabled('cov_adaptive')) else getattr(a.response,'_a3_estimator',None)
   if est is not None:
    style='adaptive_cov' if _a3_enabled('cov_adaptive') else ('variance_only' if _a3_enabled('cov_variance') else ('conservative' if _a3_enabled('cov_safe') else ('faster' if _a3_enabled('cov_fast') else 'calibrated')))
    sig0=sig.copy();margin0=margin.copy();sig,margin=est.risk(sl,H,sig,margin,style)
    if _a3_enabled('cov_horizon'):
     tr=est.trust[sl];growth=np.sqrt(1.+.20*max(0,N-1));sig=np.where(tr,np.minimum(.18,sig*growth),sig);margin=np.where(tr,np.clip(1.645*sig,.018,.25),margin)
    C['a3_cov_rooms']+=int(np.sum((sig!=sig0)|(margin!=margin0)));C['a3_cov_narrowed']+=int((margin<margin0-1.e-9).sum());C['a3_cov_widened']+=int((margin>margin0+1.e-9).sum());C['a3_cov_delta_K']+=float(np.sum(margin-margin0))
"""
    src=_exact(src,old,new)
    # Convert the more reliable room-vacancy inference into a bounded core
    # service candidate only when three independent causal signals agree.
    old2="        eligible &= confirmed | (prob<=float(cfg.get('flow_unconfirmed_p',.025)))"
    new2="""        if (_a3_enabled('core_release') or _a3_enabled('core_release_short')) and getattr(a,'_r3_phase',None)=='core' and gg.shape==(a.total_zones,) and cc.shape==gg.shape and hp.shape==gg.shape:
            fp=np.asarray(getattr(a,'_v83_pocc_future',None),float)
            if fp.ndim==2 and fp.shape[1]==a.total_zones and np.isfinite(fp).all():
                corroborated=(cc[sl]==0)&(gg[sl]>=12.)&(hp[sl]<.06)&(prob<=.04)&(fp[-1,sl]<=.10)
                # Independent 55–60 minute V72 forecast veto; if unsupported,
                # a separate short-service arm may use three corroborated
                # public forecasts rather than an invented vacancy label.
                V82_COUNTER['a3_core_local_candidates']+=int(corroborated.sum())
                if _a3_enabled('core_release_short'):
                    st=np.asarray(getattr(a,'_a3_vacancy_streak',None))
                    if st.shape==(a.total_zones,):
                        corroborated &= st[sl]>=2
                    else:corroborated[:]=False
                    new_core=corroborated.copy()
                else:new_core=np.zeros(len(prob),bool)
                pp=getattr(a,'_v72_prediction',None)
                cp=pp.get('count_prediction',{}) if isinstance(pp,dict) else {}
                fut=cp.get('future_60min',{}) if isinstance(cp,dict) else {}
                if isinstance(fut,dict) and fut.get('supported') and fut.get('conditioned_on_future_total') is False and tuple(fut.get('interval_minutes',()))==(55,60):
                    dist=np.asarray(fut.get('distribution'),float)
                    if dist.ndim==2 and dist.shape[0]==a.total_zones and np.isfinite(dist).all() and np.allclose(dist.sum(1),1.,atol=2e-6):
                        corroborated &= dist[sl,0]>=.80
                        new_core &= dist[sl,0]>=.80
                        if _a3_enabled('core_release'):confirmed|=corroborated
                        V82_COUNTER['a3_core_long_support']+=int(corroborated.sum())
                if _a3_enabled('core_release_short'):confirmed|=new_core
                V82_COUNTER['a3_core_confirmed_rooms']+=int(confirmed.sum())
"""+old2
    src=_exact(src,old2,new2)
    old3="        slack=np.where(confirmed,slack,np.minimum(slack,float(cfg.get('flow_unconfirmed_K',.08))))"
    new3=old3+"\n        if _a3_enabled('core_release_short') and getattr(a,'_r3_phase',None)=='core':slack=np.minimum(slack,.15)"
    src=_exact(src,old3,new3)
    return src+'\n'+addon.replace('A3_MODE = "collect"',f'A3_MODE = {mode!r}',1)+'\n'
