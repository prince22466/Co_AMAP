"""Build independent tank-retention + causal service-reference experiment."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--hold-source',type=Path,required=True);a=p.parse_args()
assert hashlib.sha256(a.source.read_bytes()).hexdigest()=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
assert hashlib.sha256(a.hold_source.read_bytes()).hexdigest()=='441fbdb5daff8b122c37f61a40d978d7dc39c3810070d7d8175c8cda88e10e10'
doc=json.loads(a.source.read_text());c=[x for x in doc['cells'] if x.get('cell_type')=='code' and 'class TransferPolicy(' in ''.join(x['source'])];assert len(c)==1
s=''.join(c[0]['source']); h=a.hold_source.read_text()
def replace_once(src,old,new):
 assert src.count(old)==1,(old,src.count(old));return src.replace(old,new)
# Only planning-capacity reads, no alteration of measured ctx_tank, history,
# thermal identification or V68 sample evidence.
old='self.hvac_id.estimate_next_tank(self.ctx_tank, self.instant_boiler)';assert s.count(old)==2;s=s.replace(old,'self.hvac_id.estimate_next_tank(self._service_tank_for_planning(), self.instant_boiler)')
for default,count in ((345,1),(350,2)):
 old=f'self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else {default}.0';assert s.count(old)==count;s=s.replace(old,f'self._service_tank_for_planning() if (310.0 <= self._service_tank_for_planning() <= 350.0) else {default}.0')
s=replace_once(s,'np.minimum(350.0, self.ctx_tank)','np.minimum(350.0, self._service_tank_for_planning())')
# Extend exact V70 hold class; the native V68 planning method is called with
# a separate conservative reference budget, never with a rewritten observation.
h=replace_once(h,'        self.tank_hold_steps = 0','''        self.tank_hold_steps = 0
        self._service_reference=None
        self._service_native=None
        self._service_rise=[]
        self._service_fall=[]
        self._service_rates=None
        self._service_pending=None
        self.service_compensated_steps=0
        self.service_max_reference_gap_K=0.
        self.service_max_coil_error_kw=0.''')
h=replace_once(h,'        if tick is None or previous is None or (tick-previous)%(7*288)!=1 or self.baseline is not b:',"""        contiguous=(tick is not None and previous is not None and (tick-previous)%(7*288)==1 and self.baseline is b)
        if not contiguous:""")
h=replace_once(h,'            self._tank_hold_days.clear()\n            self._tank_hold_rates.clear()','''            self._tank_hold_days.clear()
            self._tank_hold_rates.clear()
            self._service_reference=None
            self._service_native=None
            self._service_rise.clear()
            self._service_fall.clear()
            self._service_rates=None
            self._service_pending=None''')
h=replace_once(h,'        self._tank_hold_tick=tick\n        result=super().apply(b,obs,nominal)','''        self._tank_hold_tick=tick
        actual=b._value(obs,b.fields.get("hws_supply_water_temperature_sensor")) if b.fields.get("hws_supply_water_temperature_sensor") is not None else math.nan
        if contiguous:self._service_prepare(actual,b)
        result=super().apply(b,obs,nominal)
        self._service_allocate(b,result)''')
h=replace_once(h,'        native=super()._water_supply_command(b,peak,outdoor,temperature,tank,now,soon)','''        native=super()._water_supply_command(b,peak,outdoor,temperature,self._service_tank_for_planning(),now,soon)
        self._service_native=330.+20.*native''')
h=replace_once(h,'        if peak>0. or len(self._tank_hold_rates)<3 or not any(v[1] for v in days.values()):return native','''        if (peak>0. or len(self._tank_hold_rates)<3 or self._service_rates is None
                or not any(v[1] for v in days.values())):return native''')
# Original V70's no-flow logic remains otherwise unchanged. Add methods to its class.
h += '\n'+(HERE/'methods.py').read_text()
source=s+'\n\n'+(HERE/'service.py').read_text()+'\n\n'+h
compile(source,'service-reference','exec');c[0]['source']=source.splitlines(keepends=True);a.out.write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n');print(hashlib.sha256(a.out.read_bytes()).hexdigest())
