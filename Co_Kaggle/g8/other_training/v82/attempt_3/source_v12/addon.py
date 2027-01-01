"""V82 attempt_3 isolated public observation estimator and experimental arms."""
import numpy as np
from _g8v82_attempt3 import AlignedRLS,NativeResidualRLS,native_standardized,set_mode as _a3_set_mode,mode_has as _a3_enabled
A3_MODE = "collect"
_a3_set_mode(A3_MODE)
class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        T=np.asarray(temperature,float)
        if outdoor is None or np.shape(outdoor)!=T.shape:
            O=np.asarray(self.last_outdoor,float) if self.last_outdoor is not None else T
        else:O=np.asarray(outdoor,float)
        prevO=np.asarray(self.last_outdoor,float) if self.last_outdoor is not None else O
        if not hasattr(self,'_a3_estimator'):
            self._a3_estimator=AlignedRLS(self.gain,self.memory,self.ua_env,self.slab_coupling)
        est=self._a3_estimator
        if _a3_enabled('aug_pulse') or _a3_enabled('aug_heat') or _a3_enabled('cond_heat'):
            tick=getattr(self,'_a3_tick',None);pt=getattr(self,'_a3_native_tick',None)
            if pt is None or tick is None or (tick-pt)%2016!=1:self._a3_z1=self._a3_z2=None
            self._a3_native_tick=tick
            if self.prev_current is None:
                self._a3_native_feat=np.full((len(T),6),np.nan,np.float32)
            else:
                self._a3_native_feat=native_standardized(T,self.prev_current,self.sigma,getattr(self,'_a3_z1',None),getattr(self,'_a3_z2',None))
            self._a3_z2=getattr(self,'_a3_z1',None);self._a3_z1=self._a3_native_feat[:,0].copy()
        oi,oa=(np.asarray(x,float) for x in self.observed)
        pi,pa=(np.asarray(x,float) for x in self.pending)
        Q=oi-oa*T
        slab=self.slab_temp.copy()
        try:
            est.observe(T,self.last.copy(),self.last_delta.copy(),self.last_power.copy(),oi,oa,pi,pa,prevO,slab,getattr(self,'_a3_head',np.nan),getattr(self,'_a3_tick',None),skip_adapt,self.prev_current)
        except (ValueError,TypeError,ArithmeticError,AttributeError,np.linalg.LinAlgError):
            V82_COUNTER['a3_estimator_error']+=1
            est.feat[:]=np.nan;est.trust[:]=False
        re=None
        if _a3_enabled('id_residual') or _a3_enabled('cov_residual') or _a3_enabled('cov_variance') or _a3_enabled('cov_adaptive'):
            if not hasattr(self,'_a3_residual'):self._a3_residual=NativeResidualRLS(len(T))
            re=self._a3_residual
            try:re.observe(T,self.last.copy(),self.last_delta.copy(),self.last_power.copy(),oi,oa,prevO,slab,getattr(self,'_a3_head',np.nan),getattr(self,'_a3_tick',None),skip_adapt,self.prev_current)
            except (ValueError,TypeError,ArithmeticError,AttributeError,np.linalg.LinAlgError):re.trust[:]=False;V82_COUNTER['a3_residual_error']+=1
        cur,idle=super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        if re is not None and _a3_enabled('id_residual') and not skip_adapt and np.any(re.trust):
            dc,di=re.corrections(T,self.last_delta,Q,pi,pa,cur,idle,O,slab)
            tr=re.trust&np.isfinite(dc)&np.isfinite(di)
            cur=cur+np.where(tr,.5*dc,0.)
            idle=idle+np.where(tr,.5*di,0.)
            self._v72_predict_contract['cur']=cur.copy();self._v72_predict_contract['idle']=idle.copy()
            re.applied+=int(tr.sum());V82_COUNTER['a3_residual_id_trusted_rooms']+=int(tr.sum())
            V82_COUNTER['a3_residual_id_abs_delta_K']+=float(np.abs(np.where(tr,.5*di,0.)).sum())

        if (_a3_enabled('id') or _a3_enabled('id_aggressive')) and np.any(est.trust) and not skip_adapt:
            try:
                cp,ip=est.forecast(T,self.last_delta,Q,pi,pa,O,slab)
                # Compare the same physical time and preserve native emergency
                # behavior. Bounded correction; native gain/limit/safety remain.
                tr=est.trust&np.isfinite(cp)&np.isfinite(ip)&(np.abs(cp-cur)<.6)&(np.abs(ip-idle)<.6)
                if _a3_enabled('id_aggressive'):blend=.70;limit=.20
                else:blend=.35;limit=.10
                dc=np.where(tr,np.clip(blend*(cp-cur),-limit,limit),0.)
                di=np.where(tr,np.clip(blend*(ip-idle),-limit,limit),0.)
                cur=cur+dc;idle=idle+di
                # The last native forecast remains the immutable reference
                # for future prequential qualification; output contract matches.
                self._v72_predict_contract['cur']=cur.copy();self._v72_predict_contract['idle']=idle.copy()
                est.applied+=int(tr.sum());V82_COUNTER['a3_id_trusted_rooms']+=int(tr.sum())
                V82_COUNTER['a3_id_abs_delta_K']+=float(np.abs(di).sum())
            except (ValueError,TypeError,ArithmeticError,AttributeError,np.linalg.LinAlgError):
                V82_COUNTER['a3_id_error']+=1
        return cur,idle

# Optional model weights for research are numeric arrays, not a simulator or
# historical trajectory. Models are loaded from an explicitly specified
# approved artifact; frozen prior remains unchanged.
if any(_a3_enabled(x) for x in ('norm_pulse','norm_heat','raw_pulse','raw_heat','aug_pulse','aug_heat','cond_heat')):
    import os as _a3_os,json as _a3_json
    from _g8v81_adaptive_portable_hgb import FrozenHGB as _a3_FrozenHGB,FrozenIsotonic as _a3_FrozenIso
    _a3_model_path=_a3_os.environ['V82_A3_MODEL_PATH']
    with np.load(_a3_model_path,allow_pickle=False) as _arr:
        _a3_arrays={k:_arr[k] for k in _arr.files}
    _a3_meta=_a3_json.loads(_a3_arrays['metadata'].tobytes())
    _a3_assets={'pulse':_v81_pulse_model,'heat':_v81_heat_model,'opening_prior':_v81_prior_model,'pulse_base':_v81_pulse_model,'heat_base':_v81_heat_model}
    if _a3_enabled('norm_pulse') or _a3_enabled('raw_pulse') or _a3_enabled('aug_pulse'):
        prefix='norm_pulse' if _a3_enabled('norm_pulse') else ('aug_pulse' if _a3_enabled('aug_pulse') else 'raw_pulse')
        _a3_assets['pulse']=_a3_FrozenHGB(_a3_arrays,prefix,_a3_meta[prefix])
    if _a3_enabled('norm_heat') or _a3_enabled('raw_heat') or _a3_enabled('aug_heat'):
        prefix='norm_heat' if _a3_enabled('norm_heat') else ('aug_heat' if _a3_enabled('aug_heat') else 'raw_heat')
        info=_a3_meta[prefix]
        _a3_assets['heat']={'clf':_a3_FrozenHGB(_a3_arrays,prefix+'_clf',_a3_meta[prefix+'_clf']),
          'reg':_a3_FrozenHGB(_a3_arrays,prefix+'_reg',_a3_meta[prefix+'_reg']),
          'iso':_a3_FrozenIso(_a3_arrays[prefix+'_iso_x'],_a3_arrays[prefix+'_iso_y']),
          'idx':_v81_heat_model['idx'],'feature_names':_v81_heat_model['feature_names'],'heat_names':_v81_heat_model['heat_names']}
    if _a3_enabled('cond_heat'):
        _a3_assets['heat']={'clf':_a3_FrozenHGB(_a3_arrays,'aug_heat_clf',_a3_meta['aug_heat_clf']),
          'reg':_a3_FrozenHGB(_a3_arrays,'cond_heat_reg',_a3_meta['cond_heat_reg']),
          'iso':_a3_FrozenIso(_a3_arrays['aug_heat_iso_x'],_a3_arrays['aug_heat_iso_y']),
          'idx':_v81_heat_model['idx'],'feature_names':_v81_heat_model['feature_names'],'heat_names':_v81_heat_model['heat_names'],'conditional':True}
    _v81_asset_module.load=_a3_assets.__getitem__
