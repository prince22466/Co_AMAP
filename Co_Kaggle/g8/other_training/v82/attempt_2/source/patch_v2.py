"""Deterministic exact-match source transformation of V81 opening LP."""
def patch(src,addon,mode):
    assert mode in ('late','risk','close','combined','late_strong','late_risk','close_wide','off','late_known','late_known_risk','risk_balanced','close_direct','close_adaptive')
    old=" slots=(slot+np.arange(1,H+1))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)"
    new=old+"\n extra_hold=_a2_hold_cost(A,g,m,cur,out,we,max(0,N-1),a.COOL_COP) if _a2_late_enabled() and (V82_A2_MODE not in ('late_known','late_known_risk') or (hist is not None and len(hist.days[int(not a.ctx_weekday)])>=1)) else None"
    assert src.count(old)==1;src=src.replace(old,new)
    old="""  if soft:return solve_soft(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma)
  return r4_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal)"""
    new="""  if soft and (extra_hold is not None or _a2_risk_enabled()):
   C['a2_open_modified_lp']+=1
   return _a2_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma,hold=extra_hold,risk=_a2_risk_enabled())
  if not soft and extra_hold is not None:
   C['a2_open_modified_lp']+=1
   return _a2_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal,hold=extra_hold)
"""+old
    assert src.count(old)==1;src=src.replace(old,new)
    addon=addon.replace('V82_A2_MODE = "combined"',f'V82_A2_MODE = {mode!r}',1)
    return src+'\n'+addon+'\n'
