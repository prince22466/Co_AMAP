"""Research patches: keep the V81 baseline and all native equipment guards."""
def patch(src,addon,mode):
    modes={'base','fast','fast_immediate','soft','soft_cautious','weighted','weighted_full','fast_soft','soft_weighted','all','weighted_floor','soft_broad','bands','bands_vacant','bands_weighted','bands_release','bands_mild','bands_close','weighted_primary','primary_mild','primary_strong','primary_release','primary_bands','weighted_exact','soft_menu','soft_menu_cautious','soft_menu_close','soft_menu_guarded','soft_menu_weighted','soft_menu_mild','soft_tail','soft_tail_mild','soft_menu_tail','soft_menu_tail_close','soft_menu_tail_guarded','soft_menu_tail_weighted','bands_tail','primary_future','primary_future_mild','primary_terminal','primary_future_terminal','soft_menu_multi','soft_menu_multi_tail','soft_menu_multi_close','soft_menu_multi_guarded','soft_menu_multi_tail_weighted','soft_marginal','soft_marginal_tail','soft_menu_marginal','soft_menu_marginal_tail','soft_menu_marginal_close','soft_menu_marginal_guarded','soft_menu_marginal_tail_weighted','soft_menu_nativecheck','soft_menu_tail_nativecheck','soft_menu_marginal_tail_nativecheck','soft_menu_multi_tail_nativecheck','soft_menu_tail_nativecheck_expected','soft_menu_marginal_tail_nativecheck_expected','soft_menu_tail_nativecheck_close','r3_room_checked','r3_joint_checked','r3_room_expected','r3_joint_expected','r3_room_direct','r3_close_checked','r3_room_tight','r3_joint_tight','ahu_coast','ahu_coast_expected','ahu_coast_strict','ahu_coast_future','ahu_coast_wide','exact_expected','exact_expected_future','exact_expected_blend','exact_expected_close','exact_expected_terminal','ahu_coast_bounded','ahu_coast_bounded_strict','ahu_coast_bounded_wide','ahu_coast_adaptive','ahu_coast_adaptive_strict','ahu_coast_adaptive_wide','primary_no_decline','primary_rise','primary_mild_no_decline','exact_expected_no_decline','exact_expected_rise','soft_menu_no_decline','soft_menu_rise','soft_menu_tail_no_decline','soft_menu_marginal_tail_no_decline','primary_terminal_no_decline','primary_future_no_decline','ahu_coast_diagnostic','ahu_coast_passive','ahu_coast_passive_wide','native_soft','native_soft_tail','native_soft_close','native_soft_recovery','native_recovery_guarded','native_recovery_high','native_recovery_adaptive','ahu_coast_deadline','ahu_coast_deadline_strict','soft_menu_confidence','soft_menu_tail_confidence','soft_menu_confidence_strict'}
    assert mode in modes
    assert src.count('def _v83_release(a,unit,outside,returning,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run,sat,recirc,peak,dampers,air,valve,labels,costs,best,forecast_risk):')==1
    # In the actual release candidate, replace hard room admission with bounded,
    # monotonic posterior permissions. Keep native hot/cold/recovery checks.
    old='    if not np.any(eligible):return None\n    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)'
    new='''    soft=_a4_soft_enabled()
    if soft:
        allowance=_a4_allowance(a,sl,prob,confirmed)
        if A4_MODE.startswith('native_soft'):
            eligible &= (allowance>0.)&(current>=real_low+.1)&(idle>=real_low)
        else:eligible=(allowance>0.)&(current>=real_low+.1)&(idle>=real_low)
    if not np.any(eligible):return None
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)'''
    assert src.count(old)==1
    src=src.replace(old,new)
    old='    target=np.maximum(nativeT,real_high+slack-safe_margin)'
    new='''    target=np.maximum(nativeT,real_high+slack-safe_margin)
    if soft:
        # Smoothly approach the native band edge or bounded vacancy slack.
        # If occupancy is certain, the target cannot be relaxed.
        slack=np.minimum(hard,.65*ability)*allowance
        slack=np.where(confirmed,slack,np.minimum(slack,float(cfg.get('flow_unconfirmed_K',.08))))
        target=nativeT+allowance*np.maximum(0.,real_high+slack-safe_margin-nativeT)
        V82_COUNTER['a4_soft_rooms']+=int(eligible.sum())
        V82_COUNTER['a4_soft_permission_sum']+=float(np.sum(allowance[eligible]))'''
    assert src.count(old)==1;src=src.replace(old,new)
    needle='    ar=np.where(eligible,np.maximum(minflow,np.minimum(a0,req)),a0)'
    assert src.count(needle)==1
    src=src.replace(needle,needle+'\n    if soft and "marginal" in A4_MODE:\n        ar=_a4_marginal_ar(a,sl,a0,ar,idle,current,gain,mem,hotF,hotS,S,s0,r0,p0,returning,outside,real_low,real_high,safe_margin,recovery_air,cold,prob,w,eligible)')
    # Modify only the linear small-excursion part of native robust score.
    for fn,family in [('_rollout_score','primary'),('_v74_rollout_score','secondary')]:
        start=src.index('    def '+fn+'(')
        end=src.index('\n    def ',start+1)
        body=src[start:end]
        old='        w_comf = self.comfort_risk_mult * 0.6 / (5.0 * n_occ_rooms)'
        assert body.count(old)==1
        body=body.replace(old,old+'\n        a4_weights=None if forecast_risk else _a4_score_weights(self,sl,n_occ_rooms,n_z,'+repr(family)+')')
        line='shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)'
        assert body.count(line)==2
        body='\n'.join(l+'\n'+l[:len(l)-len(l.lstrip())]+'if a4_weights is not None:shortfall=_a4_weight_shortfall(shortfall,dev_occ,x_next,real_low,real_high,a4_weights,occ_mask,h)' if line in l else l for l in body.split('\n'))
        terminal='            if any_vacant:\n                term *= occ_mask[None, :, :]'
        assert body.count(terminal)==1
        body=body.replace(terminal,'            a4_terminal=None if forecast_risk else _a4_terminal_weights(self,sl,n_z,occ_mask)\n            if a4_terminal is not None:\n                term *= a4_terminal[None,None,:]\n            elif any_vacant:\n                term *= occ_mask[None, :, :]')
        src=src[:start]+body+src[end:]
    # Native and posterior release candidates share the same state and score.
    sig='def _v83_release(a,unit,outside,returning,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run,sat,recirc,peak,dampers,air,valve,labels,costs,best,forecast_risk):'
    assert src.count(sig)==1
    src=src.replace(sig,sig.replace('_v83_release','_a4_release_inner'))
    end=src.index('\n\n"""Research adaptive room target permissions',src.index('def _a4_release_inner('))
    src=src[:end]+'\n\ndef _v83_release(a,*args,**kwargs):\n    return _a4_release_menu(a,*args,**kwargs)\n'+src[end:]
    if mode in ('soft_menu_guarded','soft_menu_tail_guarded','soft_menu_multi_guarded','soft_menu_marginal_guarded','native_soft_recovery','native_recovery_guarded','native_recovery_high','native_recovery_adaptive'):
        old="*float(cfg.get('recovery_weight',1.))"
        # Both candidates receive the same higher recovery-cost price.
        start=src.index('def _a4_release_inner(');end=src.index('def _v83_release(a,*args',start)
        region=src[start:end];assert region.count(old)==1
        extra='*2.5' if mode=='native_recovery_high' else '*(1.+8.*float(np.mean(sig[eligible])))' if mode=='native_recovery_adaptive' else '*1.65'
        src=src[:start]+region.replace(old,old+extra)+src[end:]
    # Reuse the dormant V81 differentiable service optimizer as an
    # alternate candidate generator, not a forced replacement.
    if mode.startswith('r3_'):
        old="    # Candidate grid and physical breakpoint temperatures."
        # The source uses one-space indentation for this research method.
        old=" # Candidate grid and physical breakpoint temperatures."
        assert src.count(old)==1
        menu=" family=cfg.get('family','joint')"
        k=src.index('def _r3_service(a,u,');j=src.index('_v83_release=_r3_service',k)
        region=src[k:j];assert region.count(menu)==1
        src=src[:k]+region.replace(menu,menu+"\n if A4_MODE.startswith('r3_room'):svals=np.array([sb]);rvals=[rb]")+src[j:]
        anchor='_v83_release=_r3_service'
        assert src.count(anchor)==1
        src=src.replace(anchor,'_A4_R3_OPT=_r3_service\ndef _r3_service(a,*args,**kwargs):\n    return _a4_r3_candidate(a,*args,**kwargs)\n'+anchor)
    return src+'\nA4_MODE='+repr(mode)+'\n'+addon+'\n'

