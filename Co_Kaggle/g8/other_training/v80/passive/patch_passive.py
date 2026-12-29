"""Append V80 experimental passive-first, whole-AHU coast counterfactual to V78."""
import argparse, json
from pathlib import Path

PASSIVE_SOURCE = r'''
# --- v80_passive.py ---
# Explicit experimental activation; disabled is exact V78 behavior. A diagnostic
# callback can independently evaluate the proposal without committing commands.
V80_PASSIVE_ENABLED = False
V80_PASSIVE_AUDIT = None

def _v80_primary_note(actor, unit, label, **data):
    audit=globals().get('V80_PASSIVE_AUDIT')
    if callable(audit):
        sl=actor.slices.get(id(unit))
        audit('primary_'+label,dict(ahu_slice_start=None if sl is None else sl.start,**data))


def _v80_passive_note(actor, label, **data):
    audit = globals().get('V80_PASSIVE_AUDIT')
    if callable(audit):
        audit(label, data)
    if globals().get('V80_PASSIVE_ENABLED', False) is True:
        actor._v73_note('v80_passive_' + label)

def _v80_passive_compare(actor, unit, outside, current, demand, lower, low, high,
                         continuous, native, sl):
    """Compare final native running command against immediate OFF, native continuation.

    Only ordinary in-service dry cooling with complete mapping, uncertainty
    support and no safety/planner veto. Every served room must be safe over
    the current/pending and two-step unforced envelope; no vacancy permission.
    """
    r = actor.response
    lo, hi = map(float, actor.baseline.comfort)
    n = len(current)
    gain = r.gain[sl]
    sigma = r.sigma[sl]
    memory = r.memory[sl]
    idle = low-gain*lower
    if not (math.isfinite(outside) and math.isfinite(actor.ctx_tank) and
            310. <= actor.ctx_tank <= 350. and hi > lo and
            all(np.shape(x)==(n,) and np.isfinite(x).all()
                for x in (current,idle,gain,sigma,memory,r.last[sl],demand,low,high,*native)) and
            np.all(gain>0.) and np.all(sigma>=0.) and np.all(low<=high)):
        _v80_passive_note(actor,'invalid_input'); return False
    if np.any(native[2]!=0.) or np.any(demand>0.):
        _v80_passive_note(actor,'not_dry_cooling'); return False
    if any(actor._emergency_risk(current,idle,np.ones(n,dtype=bool),lo,hi,True)):
        _v80_passive_note(actor,'native_emergency'); return False
    if not np.all(v74_coast_support(r.last[sl],current,idle,memory,sigma,lo,hi,n)):
        _v80_passive_note(actor,'coast_envelope_reject'); return False
    limits = actor._running_limits()
    area = actor.areas[id(unit)]
    sat = 295.+10.*float(continuous[unit['supply']])
    recirc = min(.7,limits.max_recirc if limits else .7,
                 (1.+float(continuous[unit['recirc']]))*.5)
    peak = math.sqrt(max(0.,5.*(1.+float(continuous[unit['pressure']]))))
    damp = np.array([(1.+float(continuous[z['damper']]))*.5 for z in unit['zones']])
    mixed = recirc*float(np.dot(area,current))+(1.-recirc)*outside
    supply = min(sat,mixed)
    air, intercept, valve = native
    if (peak<=0. or not np.isfinite(area).all() or not np.isfinite(damp).all()
            or np.any(air<=0.) or not np.allclose(air,actor.AIR*peak*damp,rtol=2e-6,atol=2e-6)
            or not np.allclose(intercept,air*supply,rtol=2e-6,atol=2e-6)):
        _v80_passive_note(actor,'native_physics_mismatch'); return False
    # Keep native target bands and occupied schedule unchanged. By requiring
    # all rooms safe even if admitted vacant, the OFF option cannot exploit an
    # uncertain room occupancy prediction.
    vacant=(low<lo-.5)&(high>hi+.5)
    safe_margin=np.clip(actor.base_margin+actor.sigma_mult*sigma,.015,.095)
    we,wg,occ,te,tg,ts=actor._step_weights(actor.horizon,actor.ctx_now,actor.ctx_soon)
    zeros=np.zeros(n,dtype=float)
    scores,resources,cold,hot=actor._v74_rollout_score(
        np.array([True,False]),np.array([sat,305.]),np.array([recirc,.7]),
        np.array([peak,1.]),np.stack((air,zeros)),np.stack((valve,zeros)),outside,
        area,current,idle,gain,memory,lo,hi,low,high,safe_margin,vacant,
        we,wg,occ,te,tg,ts,sl,False)
    if not all(np.isfinite(a).all() for a in (scores,resources,cold,hot)):
        _v80_passive_note(actor,'score_nonfinite'); return False
    if (np.any(resources[1]>resources[0]+1e-12) or
        np.any(cold[1]>cold[0]+1e-10) or np.any(hot[1]>hot[0]+1e-10)):
        _v80_passive_note(actor,'native_guard_reject'); return False
    if not scores[1] < scores[0]*(1.-actor.min_gain_frac)-1e-8:
        _v80_passive_note(actor,'gain_reject',native=float(scores[0]),off=float(scores[1])); return False
    _v80_passive_note(actor,'qualified',native=float(scores[0]),off=float(scores[1]))
    return True


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,
                                continuous,discrete,flush_only=flush_only)
        enabled=globals().get('V80_PASSIVE_ENABLED',False) is True
        audit=globals().get('V80_PASSIVE_AUDIT')
        if not enabled and not callable(audit):
            return result
        sl=self.slices.get(id(unit))
        if (sl is None or flush_only or not self.coast_enabled or not self.mpc_enabled or
            not self.ctx_now or self.ctx_empty or self.ctx_eod_off or self.holiday_mode or
            getattr(self,'_v73_planner_blocked',True) or getattr(self,'_dayrx_failed',False) or
            not getattr(self.baseline,'_v73_complete_mapping',False) or
            getattr(self,'_v73_planning_intent',None) is None or
            getattr(getattr(self,'_v77_history',None),'forecast',None) is not None):
            _v80_passive_note(self,'context_veto'); return result
        if not discrete[unit['run']]:
            _v80_passive_note(self,'already_off'); return result
        try:
            choice=_v80_passive_compare(self,unit,outside,current,demand,lower,low,high,
                                         continuous,result,sl)
        except Exception:
            _v80_passive_note(self,'comparison_exception'); return result
        if not choice or not enabled:
            return result
        # Same transaction as native idle: set AHU bit and normalized
        # continuous fields, return zero flow/intercept/valves for the
        # shared pending thermal response and parent water transaction.
        discrete[unit['run']]=0
        continuous[unit['pressure']]=-1.
        continuous[unit['supply']]=1.
        continuous[unit['recirc']]=1.
        for zone in unit['zones']:
            continuous[zone['damper']]=-1.
        _v80_passive_note(self,'selected')
        zeros=np.zeros_like(current)
        return zeros,zeros.copy(),zeros.copy()
'''

def patch_source(source: str) -> str:
    assert source.count('V77_SHADOW = False') == 1, 'Expected V78 final block'
    assert '# --- v80_passive.py ---' not in source, 'Already patched'
    # Observe the actual primary route; never modify its menu, guards or ranking.
    inserts = [
        ('        if not self.mpc_enabled or not (self.ctx_now or self.ctx_soon) or self.ctx_empty or self.ctx_eod_off:\n',
         "            _v80_primary_note(self,unit,'bypass_context')\n"),
        ('            if current_risk or (forecast_risk and not self.prevent_emergencies):\n',
         "                _v80_primary_note(self,unit,'bypass_emergency',current_risk=bool(current_risk),forecast_risk=bool(forecast_risk))\n"),
        ('        if len(run0) == 1:\n',
         "            _v80_primary_note(self,unit,'single_row',off_present=bool(not run0[0]),forecast_risk=bool(forecast_risk))\n"),
        ('        label = labels[best_idx]\n',
         "        if callable(globals().get('V80_PASSIVE_AUDIT')):\n"
         "            off_idx=next((k for k,r in enumerate(run0) if not r),None)\n"
         "            _v80_primary_note(self,unit,'choice',selected=label,selected_run=bool(run0[best_idx]),off_present=off_idx is not None,off_finite=bool(np.isfinite(costs[off_idx])) if off_idx is not None else False,off_cost=float(costs[off_idx]) if off_idx is not None and np.isfinite(costs[off_idx]) else None,best_before_gain=labels[int(np.argmin(costs))],forecast_risk=bool(forecast_risk))\n"),
        ('            if (not flush_only) and float(np.max(np.abs(u_demand))) < 0.06 and not pre_cool_check:\n',
         "                _v80_primary_note(self,unit,'dispatch_skipped_low_demand')\n"),
        ('                if rec is None:\n                    continue\n',
         ""),  # Separate replacement avoids inserting after continue.
    ]
    for anchor,add in inserts[:-1]:
        assert source.count(anchor)==1, anchor
        source=source.replace(anchor,anchor+add)
    anchor=inserts[-1][0]
    assert source.count(anchor)==1, anchor
    source=source.replace(anchor,"                if rec is None:\n                    _v80_primary_note(self,unit,'dispatch_skipped_recovery')\n                    continue\n")
    out = source.rstrip() + '\n\n' + PASSIVE_SOURCE.lstrip()
    compile(out, 'V80 passive generated cell', 'exec')
    return out

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    obj=json.loads(a.input.read_text())
    cell=next(c for c in obj['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source']))
    cell['source']=patch_source(''.join(cell['source'])).splitlines(keepends=True)
    a.output.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
