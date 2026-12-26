"""Read-only evaluator instrumentation of native and chosen service action.

No future labels or trace data enter the policy. Only aggregate outputs are
intended for research handoff. Reconstruct actual shared water command using
native parent mapping and float32 projection, at each matched causal state.
"""
import numpy as np
import math
class ActuationAudit:
    def __init__(self,cls):
        self.module=cls.get_action.__globals__
        actor=self.module['AdaptiveBuildingActor']
        native=actor.dispatch
        compare=actor._v74_compare_service
        self.step={}
        self.report=dict(selected_steps=0,selected_ahus=0,water_native_proxy_increases=0,
            water_quantized_proxy_increases=0,water_quantized_sum_increases=0,water_quantized_max_increases=0,
            changed_status_vs_native=False,air_changed_units=0,water_actual_disagrees=0,
            maximum_native_quantization_absolute_flow_error=0.,maximum_chosen_quantization_absolute_flow_error=0.,
            maximum_emitted_vs_proposed_flow_error=0.,maximum_postquantized_proxy_increase=0.)
        audit=self
        def compare_hook(a,unit,outside,current,demand,lower,low,high,c,d,native,sl):
            audit.step[id(unit)]={'native':np.array(native[2],copy=True),'c0':c.copy(),'d0':d.copy()}
            res=compare(a,unit,outside,current,demand,lower,low,high,c,d,native,sl)
            audit.step[id(unit)]['changed']=res is not None
            return res
        def dispatch_hook(a,unit,*args,**kwargs):
            result=native(a,unit,*args,**kwargs)
            q=audit.step.setdefault(id(unit),{'native':np.array(result[2],copy=True),'changed':False})
            q['chosen']=np.array(result[2],copy=True)
            return result
        actor._v74_compare_service=compare_hook
        actor.dispatch=dispatch_hook
    def before(self,t,match_tick):
        self.step.clear()
        if match_tick is not None:
            self.module['V74_SERVICE_ENABLED']=bool(t==match_tick)
    @staticmethod
    def quantized(v,smart):
        peak=float(np.max(v))
        if peak==0:return np.zeros_like(v)
        scale=max(1e-3 if smart else .1,peak)
        p=float(np.float32(np.clip(2.*scale**2-1.,-1.,1.)))
        x=np.clip(2.*v/scale-1.,-1.,1.).astype(np.float32)
        return math.sqrt(np.clip((p+1.)/2.,0.,1.))*np.clip((x.astype(float)+1.)/2.,0.,1.)
    @staticmethod
    def proxy(v):
        return float(v.sum()*v.max()**2)
    def after(self,policy,action):
        changed=[q for q in self.step.values() if q.get('changed')]
        if not changed:return
        a=policy.actor;b=policy.baseline
        before=[];after=[];valve_indices=[]
        for unit in b.ahus:
            q=self.step.get(id(unit));n=len(unit['zones'])
            before.extend(q['native'] if q else np.zeros(n))
            after.extend(q['chosen'] if q else np.zeros(n))
            valve_indices.extend(z['valve'] for z in unit['zones'])
        x=np.array(before);y=np.array(after)
        qx=self.quantized(x,a.smart_boiler);qy=self.quantized(y,a.smart_boiler)
        emitted=a._normalized_flow(action['continuous_action'],valve_indices,b.water_pressure) if action['discrete_action'][b.water_run] else np.zeros_like(y)
        r=self.report;r['selected_steps']+=1;r['selected_ahus']+=len(changed)
        r['air_changed_units']+=sum(not np.array_equal(q['c0'],action['continuous_action']) for q in changed) # any final command differs, not isolated AHU claim
        r['water_native_proxy_increases']+=int(self.proxy(y)>self.proxy(x)+1e-12)
        r['water_quantized_proxy_increases']+=int(self.proxy(qy)>self.proxy(qx)+1e-12)
        r['water_quantized_sum_increases']+=int(qy.sum()>qx.sum()+1e-12)
        r['water_quantized_max_increases']+=int(qy.max()>qx.max()+1e-12)
        r['maximum_postquantized_proxy_increase']=max(r['maximum_postquantized_proxy_increase'],self.proxy(qy)-self.proxy(qx))
        r['changed_status_vs_native'] |= bool(np.any(x>0.) != np.any(y>0.))
        r['maximum_native_quantization_absolute_flow_error']=max(r['maximum_native_quantization_absolute_flow_error'],float(np.max(np.abs(qx-x))))
        r['maximum_chosen_quantization_absolute_flow_error']=max(r['maximum_chosen_quantization_absolute_flow_error'],float(np.max(np.abs(qy-y))))
        err=float(np.max(np.abs(emitted-qy)))
        r['maximum_emitted_vs_proposed_flow_error']=max(r['maximum_emitted_vs_proposed_flow_error'],err)
        r['water_actual_disagrees']+=int(err>1e-12)
