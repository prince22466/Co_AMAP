"""Transactional room-confidence history. Public estimates only.
A streak admits a limited extra release candidate, not an occupancy oracle
or authorization to bypass native emergency, physical and recovery guards.
"""
import numpy as np
V82_STREAK_CONFIG={}
def next_streak(p,prev,consecutive,threshold):
    p=np.asarray(p,float)
    if p.ndim!=1 or not np.isfinite(p).all():return None
    prev=np.asarray(prev)
    if not consecutive or prev.shape!=p.shape:prev=np.zeros(len(p),dtype=np.int16)
    return np.where(p<=threshold,np.minimum(prev+1,720),0).astype(np.int16)
def install_streak(cls):
    p0=cls.prepare;c0=cls.commit;r0=cls.reset
    def prepare(self,a):
        a._v82_streak_conf=None;a._v82_streak_pending=None
        v=p0(self,a);cfg=globals().get('V82_STREAK_CONFIG',{})
        if not cfg or v is None:return v
        p=np.asarray(v[4],float);last=getattr(self,'_v82_streak_clock',None);now=self.last_clock
        consecutive=last is not None and now is not None and (now-last)%2016==1
        z=next_streak(p,getattr(self,'_v82_streak',None),consecutive,float(cfg.get('threshold',.1)))
        if z is None:return v
        a._v82_streak_pending=z
        phase=getattr(a,'_r3_phase',None)
        if phase in cfg.get('phases',('close',)):
            a._v82_streak_conf=z>=int(cfg.get('streak',3))
        return v
    def commit(self,a):
        result=c0(self,a);cfg=globals().get('V82_STREAK_CONFIG',{})
        if cfg:
            z=getattr(a,'_v82_streak_pending',None)
            self._v82_streak=None if result is None or z is None else z.copy()
            self._v82_streak_clock=self.last_clock if self._v82_streak is not None else None
        return result
    def reset(self):
        r0(self);self._v82_streak=None;self._v82_streak_clock=None
    cls.prepare=prepare;cls.commit=commit;cls.reset=reset
