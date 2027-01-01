"""Public, per-room confidence fusion of causal flow and heat estimates.
No evaluator inputs, date/room ID, or historical replay. Optional research
overlay; preserves the underlying native emergency/actuator vetoes.
"""
import numpy as np

def adaptive_fusion(v,h,base_alpha,gap,cnt,cfg,phase,trend=0.):
    vp=np.clip(np.asarray(v[4],float),0.,1.);hp=np.clip(np.asarray(h[4],float),0.,1.)
    vm=np.maximum(0.,np.asarray(v[3],float));hm=np.maximum(0.,np.asarray(h[3],float))
    if vp.shape!=hp.shape or vp.shape!=vm.shape or vp.shape!=hm.shape:return None
    if not np.isfinite(np.r_[vp,hp,vm,hm]).all():return None
    gap=np.asarray(gap,float);cnt=np.asarray(cnt,float)
    if gap.shape!=vp.shape or cnt.shape!=vp.shape:return None
    valid=np.isfinite(gap)&np.isfinite(cnt);confidence=np.where(valid,np.clip((gap-2.)/max(1.,float(cfg.get('gap_scale',8.))),0.,1.),0.)
    # Trust a corroborated flow count after a building
    # departure; trust thermal evidence where the aggregate transition
    # solution is ambiguous. Symmetric behavior on new arrivals.
    ref=np.clip(base_alpha,0.,1.)
    amp=float(cfg.get('amplitude',.35)); mode=cfg.get('mode','confidence')
    if mode=='confidence':
        alpha=np.clip(ref+amp*(confidence-.5),.03,.995)
    elif mode=='disagreement':
        disagreement=np.abs(vp-hp)
        alpha=np.clip(ref+amp*(2*confidence-1.)*disagreement,.03,.995)
    elif mode=='depart':
        direction=np.clip(-float(trend)*float(cfg.get('trend_scale',6.)),0.,1.)
        alpha=np.clip(ref+amp*(confidence*(.5+.5*direction)-(1-confidence)*.75),.03,.995)
    elif mode=='vacancy':
        strong=(cnt==0)&(confidence>.4);alpha=np.clip(ref+amp*np.where(strong,confidence,-.5*(1-confidence)),.03,.995)
    else:return None
    alpha=np.where(valid,alpha,ref)
    p=alpha*vp+(1-alpha)*hp;mu=alpha*vm+(1-alpha)*hm
    # Maintain the same aggregate expected population as scalar fusion.
    # Projection preserves nonnegative counts, and each p <= E[count].
    target=float((ref*vm+(1-ref)*hm).sum())
    if not np.isfinite(target) or target<=0 or mu.sum()<=1.e-9:return None
    mu*=target/mu.sum()
    if cfg.get('projection_guard',False):
        # A room's locally mixed probability must not be reduced solely
        # because another room changed its expected count. Project counts
        # onto mu>=p with the same total; if infeasible, retain native mix.
        short=np.maximum(0.,p-mu);slack=np.maximum(0.,mu-p)
        need=float(short.sum());available=float(slack.sum())
        if need>available+1.e-10:return None
        if need>0:
            mu=np.maximum(mu,p)-slack*(need/max(available,1.e-12))
        if np.any(mu<p-1.e-9) or abs(float(mu.sum())-target)>1.e-8:return None
    else:p=np.minimum(p,mu)
    pv=np.clip(np.asarray(v[7][-1],float),0.,1.);ph=np.clip(np.asarray(h[7][-1],float),0.,1.)
    if pv.shape!=p.shape or ph.shape!=p.shape or not np.isfinite(np.r_[pv,ph]).all():return None
    q=np.maximum(p,alpha*pv+(1-alpha)*ph)
    return mu,p,q

def install_fusion(cls,cfg):
    prior=cls.prepare
    # Preserve the exact existing prepare, including two transactional
    # previews, phase identification and ROM handling. Instead of invoking
    # both model prepares a second time, capture their returned tuples.
    def prepare(self,a):
        copies={};p0=self.pulse.prepare;h0=self.heat.prepare
        had_p='prepare' in self.pulse.__dict__;had_h='prepare' in self.heat.__dict__
        def pulse(actor):
            v=p0(actor);copies['v']=v;return v
        def heat(actor):
            h=h0(actor);copies['h']=h;return h
        self.pulse.prepare=pulse;self.heat.prepare=heat
        try:out=prior(self,a)
        finally:
            # Remove instance wrappers, restoring inherited bound methods.
            if had_p:self.pulse.prepare=p0
            else:del self.pulse.prepare
            if had_h:self.heat.prepare=h0
            else:del self.heat.prepare
        v=copies.get('v');h=copies.get('h');phase=getattr(a,'_r3_phase',None)
        if out is None or v is None or h is None or phase not in ('open','core','close') or phase not in cfg.get('phases',('open','core','close')):return out
        base=self.cfg();alpha=float(base.get('pulse_blend_'+phase,base.get('pulse_blend',0.)))
        if not 0<alpha<=1:return out
        G=v[1];N=float(G[self.pulse.gn.index('headcount_gateway')]);peak=max(1.,float(self.pulse.day_peak),N)
        trend=(N-peak)/peak if phase=='close' else 0.
        z=adaptive_fusion(v,h,alpha,getattr(a,'_r3_flow_gap',None),getattr(a,'_r3_flow_count',None),cfg,phase,trend)
        if z is None:return out
        mu,p,q=z
        count=globals().get('V82_COUNTER')
        if count is not None:
            count['fusion_frames']+=1;count['fusion_change_scaled']+=float(np.abs(p-out[4]).sum())
        return (out[0],out[1],out[2],mu,p,np.array([0,6]),np.stack([mu,mu]),np.stack([p,q]))
    cls.prepare=prepare
