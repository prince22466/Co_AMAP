"""Minimal fail-closed corrections identified in the promoted V81 code audit.
Transform only pinned research source; fail loudly if the expected text differs.
"""
def once(s,old,new):
    if s.count(old)!=1:raise ValueError('review patch anchor mismatch: '+old[:130])
    return s.replace(old,new,1)

def patch_helper(name,s):
    if name=='flow_occupancy':
        s=once(s,'self.pending_solve=False\n def observe','self.pending_solve=False;self.valid=False;self.overflow=False\n def observe')
        s=once(s,'self.margin[:]=30.;self.pending_solve=False;return self.last_count.copy(),self.last_alt.copy()','self.margin[:]=30.;self.pending_solve=False;self.valid=True;self.overflow=False;return self.last_count.copy(),self.last_alt.copy()')
        s=once(s,'if likelihood.shape!=(n,5) or N<0 or N>n*8:return None','if likelihood.shape!=(n,5) or N<0 or N>n*8 or not np.isfinite(likelihood).all():\n   self.valid=False;return None\n  if self.overflow:\n   self.valid=False;return None')
        s=once(s,'if not refresh and not self.pending_solve:return self.last_count.copy(),self.last_alt.copy()','if not refresh and not self.pending_solve:\n    return (self.last_count.copy(),self.last_alt.copy()) if self.valid and int(self.last_count.sum())==N else None')
        s=once(s,'self.N.append(N);self.P.append(likelihood.copy());self.last_N=N','if len(self.N)>=self.max_events:\n    # No valid starting count after truncation: abstain until an observed reset.\n    self.overflow=True;self.valid=False;self.failed+=1;self.N.clear();self.P.clear();self.Pstate.clear();self.state_count.clear();return None\n   self.N.append(N);self.P.append(likelihood.copy());self.last_N=N;self.valid=False')
        s=once(s,'if not solve:\n    self.pending_solve=True\n    return None','if not solve:\n    self.pending_solve=True;self.valid=False\n    return None')
        s=once(s,'if not solve:\n   self.pending_solve=True\n   return None','if not solve:\n   self.pending_solve=True;self.valid=False\n   return None')
        s=once(s,'self.failed+=1;return None\n  C=int(max','self.failed+=1;self.valid=False;return None\n  C=int(max')
        s=once(s,'if sol is None:self.failed+=1;return None','if sol is None:self.failed+=1;self.valid=False;return None')
        s=once(s,'self.solve_count+=1\n  return','self.solve_count+=1;self.valid=True\n  return')
    elif name=='hybrid_context':
        s=once(s,'if preview is not None and preview[3] is not None:','if preview is not None and preview[3] is not None and getattr(preview[3],"valid",False):')
    return s

def patch_actor(s):
    guard=" or not getattr(a,'mpc_enabled',False) or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a.baseline,'_v73_complete_mapping',False)"
    s=once(s,"if not cfg.get('prior_state',False) or b is None or a.holiday_mode or a.ctx_eod_off or a.ctx_empty or not (a.ctx_now or a.ctx_soon):return idle,None","if not cfg.get('prior_state',False) or b is None or a.holiday_mode or a.ctx_eod_off or a.ctx_empty or not (a.ctx_now or a.ctx_soon)"+guard+":return idle,None")
    s=once(s,'if out<lo or np.any(current<lo+.03) or np.any(idle<lo+.03):return idle,None','if not math.isfinite(out) or not np.isfinite(np.r_[current,idle,low,high]).all() or out<lo or np.any(current<lo+.03) or np.any(idle<lo+.03):return idle,None')
    # Only the actual enabled release function needs this gate; other research
    # alternatives are disabled by the winning configuration.
    s=once(s,"if not cfg.get('release',False) or forecast_risk or not a.ctx_now or a.ctx_empty or a.ctx_eod_off or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False):return None","if not cfg.get('release',False) or forecast_risk or not a.ctx_now or a.ctx_empty or a.ctx_eod_off or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a.baseline,'_v73_complete_mapping',False):return None")
    s=once(s,"if not cfg.get('coast',False) or sl is None or flush or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or not a.ctx_now or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not d[u['run']] or np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base","if not cfg.get('coast',False) or sl is None or flush or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or not a.ctx_now or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a,'mpc_enabled',False) or not getattr(a.baseline,'_v73_complete_mapping',False) or not d[u['run']] or np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base")
    s=once(s,'if not np.isfinite(np.r_[t,F,g,m]).all() or np.any(t<lo+.03) or np.any(F<lo+.03) or o<lo:return base','if not math.isfinite(o) or not np.isfinite(np.r_[t,F,g,m]).all() or np.any(g<=0) or np.any(t<lo+.03) or np.any(F<lo+.03) or o<lo:return base')
    s=once(s,'if cost<dis+rec+max(cost*.03,1.e-7):return base','if not np.isfinite([cost,dis,rec]).all() or cost<dis+rec+max(cost*.03,1.e-7):return base')
    s=once(s,"if not cfg.get('r4_open',False) or sl is None or flush or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled:return base","if not cfg.get('r4_open',False) or sl is None or flush or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled or not getattr(a.baseline,'_v73_complete_mapping',False):return base")
    s=once(s,'if out<lo or np.any(current<lo+.03) or np.any(F<lo+.03) or any(a._emergency_risk(current,F,np.ones(n,bool),lo,hi,False)):return base','if not math.isfinite(out) or not np.isfinite(np.r_[current,F,g,m,a.response.sigma[sl]]).all() or np.any(g<=0) or out<lo or np.any(current<lo+.03) or np.any(F<lo+.03) or any(a._emergency_risk(current,F,np.ones(n,bool),lo,hi,False)):return base')
    return s
