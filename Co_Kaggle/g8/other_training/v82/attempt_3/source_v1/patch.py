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
    s=_exact(s,'import numpy as np,copy','import numpy as np,copy\nfrom _g8v82_attempt3 import pulse_normalize,mode_has')
    s=_exact(s,'  self.frames.clear();self.previews.clear();self.frame=frame','  self.frames.clear();self.previews.clear();self.frame=frame;self.a3_last=None;self.a3_rows={}')
    s=_exact(s,'   Z=event_features(X,self.x1,self.x2,G,self.g1,self.rn,self.gn);p=self.model.predict_proba(Z);likelihood=np.full((self.n,5),.0001)',"""   Z=event_features(X,self.x1,self.x2,G,self.g1,self.rn,self.gn)
   feat=getattr(getattr(a.response,'_a3_estimator',None),'feat',None)
   norm=pulse_normalize(Z,X,self.rn,feat)
   self.a3_rows[id(a)]=(Z.copy(),norm.copy())
   if mode_has('norm_pulse'):Z=norm
   p=self.model.predict_proba(Z);likelihood=np.full((self.n,5),.0001)""")
    s=_exact(s,'  _,self.filter,self.lastq,self.flow=self.previews[id(a)]','  _,self.filter,self.lastq,self.flow=self.previews[id(a)]\n  self.a3_last=self.a3_rows.get(id(a))')
    return s
def heat(s):
    s=_exact(s,'import numpy as np','import numpy as np\nfrom _g8v82_attempt3 import heat_normalize,mode_has')
    s=_exact(s,'        self.frames.clear();self.previews.clear();self.heat_previews.clear();self.frame=frame','        self.frames.clear();self.previews.clear();self.heat_previews.clear();self.frame=frame;self.a3_last=None;self.a3_rows={}')
    old="        if 'iso_h' in self.model:"
    new="""        feat=getattr(getattr(a.response,'_a3_estimator',None),'feat',None)
        nn=[names[int(j)] for j in self.model['idx']]+(list(self.model['heat_names']) if self.heat is not None else [])
        norm=heat_normalize(Z,nn,X,self.rn,feat)
        self.a3_rows[id(a)]=(Z.copy(),norm.copy())
        if mode_has('norm_heat'):Z=norm
"""+old
    s=_exact(s,old,new)
    s=_exact(s,'        self.stream.step(X,G,P)','        self.a3_last=self.a3_rows.get(id(a))\n        self.stream.step(X,G,P)')
    return s
def patch(src,physics,addon,mode):
    # Install helper before existing helper modules import it.
    anchor="_v81_install_helper('_g8v81_adaptive_portable_hgb',"
    i=src.index(anchor)
    src=src[:i]+f"_v81_install_helper('_g8v82_attempt3', {physics!r})\n"+src[i:]
    src=_helper(src,'_g8v81_adaptive_pulse_context',pulse)
    src=_helper(src,'_g8v81_adaptive_count_runtime',heat)
    old='        current, idle = self.response.predict(temperature, outdoor=zone_outdoor, skip_adapt=skip)'
    new="""        self.response._a3_head=readings[2]
        self.response._a3_tick=getattr(self,'_v72_call_tick',None)
"""+old
    src=_exact(src,old,new)
    old="  Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m);margin=np.maximum(float(cfg.get('r4_open_margin',.06)),np.minimum(.25,sig))"
    new=old+"""
  if _a3_enabled('cov') or _a3_enabled('cov_safe') or _a3_enabled('cov_fast'):
   est=getattr(a.response,'_a3_estimator',None)
   if est is not None:
    style='conservative' if _a3_enabled('cov_safe') else ('faster' if _a3_enabled('cov_fast') else 'calibrated')
    sig0=sig.copy();margin0=margin.copy();sig,margin=est.risk(sl,H,sig,margin,style)
    C['a3_cov_rooms']+=int(est.trust[sl].sum());C['a3_cov_narrowed']+=int((margin<margin0-1.e-9).sum());C['a3_cov_widened']+=int((margin>margin0+1.e-9).sum());C['a3_cov_delta_K']+=float(np.sum(margin-margin0))
"""
    src=_exact(src,old,new)
    return src+'\n'+addon.replace('A3_MODE = "collect"',f'A3_MODE = {mode!r}',1)+'\n'
