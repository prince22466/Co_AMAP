from pathlib import Path
import json,hashlib,sys
src=Path(sys.argv[1]);out=Path(sys.argv[2])
assert hashlib.sha256(src.read_bytes()).hexdigest()=='5163f170644649f976580aafea3009362adc245e8941b1272caab8cf785b6f8f'
j=json.loads(src.read_bytes());c=j['cells'][1];s=''.join(c['source']);k="        intent=self._v73_planning_intent\n        if not ((now or soon) and people==0."
assert s.count(k)==1;s=s.replace(k,"""        d=getattr(self,'_dose_day',None)
        tick=getattr(self,'_v72_call_tick',None)
        if d is not None and (tick is None or tick//288!=d):
            self._dose_closed=True
        if getattr(self,'_dose_closed',False):return low,high
"""+k)
k='            self._day_first=(ah,ac,';assert s.count(k)==1;s=s.replace(k,"""            if not np.any(ah|ac):return low,high
            if d is None:
                if not isinstance(tick,(int,np.integer)):return low,high
                self._dose_day=tick//288
                w=q[:min(len(q),12)]
                mass=np.max((1.-w[:,:,0]).mean(axis=0))
                out=np.asarray(self.ctx_outdoor,dtype=float)
                self._dose_features=[float(np.maximum(lo-current,0.).mean()),float(np.maximum(current-hi,0.).mean()),
                     float(mass),float(np.median(out)),float(np.mean(r.sigma)),float((ah|ac).mean())]
                self._v73_note('dose_activated')
"""+k)
compile(s,'dose','exec');c['source']=s.splitlines(keepends=True);out.write_text(json.dumps(j,indent=1,ensure_ascii=False)+'\n')
