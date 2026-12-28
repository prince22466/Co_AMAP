"""Small deterministic tests; no simulator and no evaluator records."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import subprocess
import sys
import os
import numpy as np
from public_tools import PublicArchive, Registry
from physics import Building, RHO_CP, tariffs, CARBON_KG_PER_MWH
from adaptive import Adaptive
from cli import clean


def synthetic(path, steps=125):
    # Noncontiguous room IDs catch lexical/device association errors.
    rooms=["room_2","room_10"]
    vavs=["VAV_2","VAV_10"]
    continuous=[]
    discrete=[]
    def con(device,cmd,unit,low,high):
        continuous.append(dict(index=len(continuous),device=device,command=cmd,unit=unit,min_native_value=low,max_native_value=high,min_normalized_value=-1.,max_normalized_value=1.))
    def disc(device,cmd):
        discrete.append(dict(index=len(discrete),device=device,command=cmd,unit="binary",allowed_values=[0,1]))
    con("ahs","ahu_1_supply_air_temperature_setpoint","K",285,305)
    con("ahs","ahu_1_supply_air_static_pressure_setpoint","Pa",0,2000)
    con("ahs","ahu_1_recirculation_percentage_command","fraction",0,1)
    con("hws","supply_water_temperature_setpoint","K",310,350)
    con("hws","differential_pressure_setpoint","bar",0,20)
    # Deliberately lexical wire order: VAV_10 before VAV_2.
    for v in reversed(vavs):
        con(v,"supply_air_damper_percentage_command","fraction",0,1)
        con(v,"reheat_valve_percentage_command","fraction",0,1)
    disc("ahs","ahu_1_supervisor_run_command");disc("hws","supervisor_run_command")
    ids=["ahs_ahu_1_"+k for k in ("supply_air_static_pressure_sensor","supply_air_flowrate_sensor","supply_air_temperature_setpoint","recirculation_percentage_command","outside_air_temperature_sensor","supervisor_run_command")]
    for v in vavs:
        ids += [v+"_"+k for k in ("zone_air_temperature_sensor","supply_air_damper_percentage_command","reheat_valve_percentage_command",
                                  "supply_air_flowrate_setpoint","zone_air_heating_temperature_setpoint_sensor","zone_air_cooling_temperature_setpoint_sensor")]
    ids += ["hws_supervisor_run_command","hws_supply_water_temperature_sensor","hws_differential_pressure_sensor","num_occupants","comfort_mode_now","comfort_mode_soon"]
    contract={"run_id":"synthetic","planned_steps":8640,"step_simulated_seconds":300,"actions":{"continuous":continuous,"discrete":discrete},"observations":[{"id":i} for i in ids],
              "building":{"ahu_zone_assignments":{"ahu_1":rooms},"comfort_temp_window":[294,297],"eco_temp_window":[289,298],"morning_start_hour":6,"evening_start_hour":19}}
    r=Registry(contract)
    for d in ("readings","history"): (path/d).mkdir()
    def write(file,d): file.write_text(json.dumps(clean(d),allow_nan=False))
    write(path/"contract.json",contract)
    prev=None;temps=np.array([296.,296.]);delta=np.zeros(2)
    for t in range(steps+1):
        hour=(5.+t/12)%24; count=3 if hour>=6 else 0
        # Current equipment effective state reflects previous executed action.
        p=200. if prev is None else max(200,prev["continuous_native"][1])
        sat=290. if prev is None else prev["continuous_native"][0]
        dam=np.array([.1,.1]) if prev is None else np.array([max(.1,prev["continuous_native"][7]),max(.1,prev["continuous_native"][5])])
        q=dam*2*np.sqrt(p/2000.)
        outside=296+4*np.sin(t/45)
        sensors=[p,float(q.sum()),sat,.7,outside,1]
        for j in range(2):sensors += [temps[j],dam[j],0.,2.,294.,297.]
        sensors += [0.,325.,0.,count,int(hour>=6),int(hour>=5)]
        packet=dict(run_id="synthetic",step=t,request_id=f"{t:032x}",readings_native=clean(sensors),
                    previous_action=prev,clock={"hour_of_day":hour,"weekday_monday_0":0},history={"completed_steps":t})
        if t==2: packet["previous_reward_components"]={"secret":42} # must be stripped
        write(path/"readings"/f"{t:05d}.json",packet)
        raw={"continuous_native":[289+.5*np.sin(t/6),100+300*int(t%9<5),.8,310.,0.,.1+.2*int(t%7<3),0.,.05+.3*int(t%5<2),0.],"discrete":[1,0]}
        _,applied=r.convert(clean(raw))
        write(path/"history"/f"{t:05d}.json",dict(run_id="synthetic",step=t,request_id=packet["request_id"],applied_native=applied))
        # Arithmetic thermal fixture, not a simulator; sensor responds to prior command.
        next_delta=.55*delta+.02*(outside-temps)+.12*q*(min(.7*np.mean(temps)+.3*outside,sat)-temps)
        temps=temps+next_delta;delta=next_delta;prev=applied
    write(path/"history_index.json",{"run_id":"synthetic","completed_steps":steps})
    return contract


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)
        self.contract=synthetic(self.path)
        self.archive=PublicArchive(self.path,100)
        self.registry=Registry(self.contract)

    def tearDown(self):
        self.temp.cleanup()

    def test_release(self):
        with self.assertRaises(ValueError):self.archive.read(101)
        with self.assertRaises(ValueError):self.archive.transition(100)
        self.assertNotIn("previous_reward_components",self.archive.read(2))
        self.assertEqual(self.archive.packets(10)[-1]["step"],100)
        self.assertEqual(self.archive.packets(10)[0]["step"],90)
        with self.assertRaises(ValueError):PublicArchive(self.path,126)
        path=self.path/"contract.json"
        path.write_text(json.dumps({**self.contract,"reward_feedback":True}))
        with self.assertRaisesRegex(ValueError,"loss-blind"):
            PublicArchive(self.path,100)

    def test_tariff_next_scored_interval(self):
        for hour,day,offset,price,carbon_hour in [(5.916667,0,1,.18,6),(11.916667,0,1,.20,12),
                                               (18.916667,0,1,.16,19),(23.916667,4,1,.16,0),
                                               (23.916667,6,1,.16,0),(5.916667,6,1,.16,6)]:
            p,c=tariffs({"hour_of_day":hour,"weekday_monday_0":day},offset)
            self.assertAlmostEqual(p,price)
            self.assertAlmostEqual(c,CARBON_KG_PER_MWH[carbon_hour]/1000)
        # 83 five-minute steps from 05:00 is 11:55. A candidate is scored
        # at 12:00, even though its request-time price is 0.18 USD/kWh.
        a=PublicArchive(self.path,83);b=Building(a)
        forecast=Adaptive(b,a.packets(83)).candidate(self.registry.compile(a.current,[])["gateway_roundtrip_native"],1)
        kwh=forecast["predicted_ahu_electric_kWh"]
        self.assertTrue(np.isfinite(kwh) and kwh>0)
        self.assertAlmostEqual(forecast["predicted_ahu_cost_USD"]/kwh,.20)
        self.assertAlmostEqual(forecast["predicted_ahu_carbon_kg"]/kwh,CARBON_KG_PER_MWH[12]/1000)

    def test_named_delta(self):
        a=self.archive.current;name="VAV_2:supply_air_damper_percentage_command"
        i=self.registry.rows[name][1];self.assertEqual(i,7)
        p=self.registry.compile(a,[dict(name=name,unit="fraction",op="add",value=.01)])
        wire,old=self.registry.convert(a["previous_action"])
        changed=[j for j,(x,y) in enumerate(zip(wire["continuous_action"],p["wire_preview"]["continuous_action"])) if x!=y]
        self.assertEqual(changed,[i])
        self.assertAlmostEqual(p["gateway_roundtrip_native"]["continuous_native"][i],old["continuous_native"][i]+.01,places=7)

    def test_bad_commands(self):
        a=self.archive.current
        for intent in [
          dict(name="VAV_3:supply_air_damper_percentage_command",unit="fraction",op="set",value=.1),
          dict(name="VAV_2:supply_air_damper_percentage_command",unit="percent",op="set",value=.1),
          dict(name="VAV_2:supply_air_damper_percentage_command",unit="fraction",op="set",value=2.),
          dict(name="VAV_2:supply_air_damper_percentage_command",unit="fraction",op="set",value=float("nan")),
          dict(name="VAV_2:supply_air_damper_percentage_command",unit="fraction",op="add",value=1e-12),
          dict(name="hws:supervisor_run_command",unit="binary",op="set",value=True),
          dict(name="hws:supervisor_run_command",unit="binary",op="set",value=1.0)]:
            with self.subTest(intent=intent),self.assertRaises(ValueError): self.registry.compile(a,[intent])
        i=dict(name="VAV_2:supply_air_damper_percentage_command",unit="fraction",op="set",value=.1)
        with self.assertRaises(ValueError): self.registry.compile(a,[i,i])
        with self.assertRaises(ValueError): self.registry.compile(a,[],dict(continuous_native=[0],discrete=[0]))
        with self.assertRaises(ValueError): self.registry.compile(PublicArchive(self.path,0).current,[])

    def test_physics(self):
        b=Building(self.archive,{"fan_efficiency":.8,"cooling_cop":4.})
        s=b.unpack(self.archive.current)
        e=b.energy(s,s["temp"]);q=s["q"][0];p=s["p"][0];r=s["r"][0]
        self.assertAlmostEqual(e["ahus"]["ahu_1"]["fan_W"],q*p*(2-r)/.8,places=9)
        mix=r*np.mean(s["temp"])+(1-r)*s["out"][0]
        self.assertAlmostEqual(e["ahus"]["ahu_1"]["cooling_W"],q*RHO_CP*max(0,mix-s["sat"][0])/4.,places=9)
        self.assertIsNone(e["boiler_gas_kWh"])
        s["q"][0]=np.nan
        self.assertIsNone(clean(b.energy(s,s["temp"]))["ahu_electric_kWh"])

    def test_adaptive(self):
        b=Building(self.archive)
        m=Adaptive(b,self.archive.packets(100))
        self.assertTrue(all(x is not None for x in m.models))
        self.assertAlmostEqual(m.flow[0]["scale"],1.0,places=6)
        self.assertAlmostEqual(b.recirc_cap[0],.7,places=6)
        self.assertEqual(b.limit_calibration["recirc_cap"]["ahu_1"]["source"],"observed clipping")
        self.assertTrue(b.pressure_floor[0]>=200)
        c=self.registry.compile(self.archive.current,[])
        f=m.candidate(c["gateway_roundtrip_native"],3)
        self.assertEqual(len(f["trajectory"]),3)
        self.assertFalse(f["whole_building_energy_known"])
        self.assertEqual(m.diagnostics()["history_last_step"],100)
        # New runs have no learned model and must abstain, not assert a safe forecast.
        a=PublicArchive(self.path,0); cold=Adaptive(Building(a),a.packets(1))
        self.assertTrue(all(x is None for x in cold.models))

    def test_cli(self):
        cli=Path(__file__).with_name("cli.py")
        prefix=[sys.executable,str(cli),"--agent-io",str(self.path),"--archive-step","100"]
        env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}
        data={k:self.archive.current[k] for k in ("step","request_id","run_id")}
        source=self.path/"request-intents.json";source.write_text(json.dumps({**data,"intents":[]}))
        out=json.loads(subprocess.check_output(prefix+["compile","--input",str(source)],env=env))
        self.assertFalse(out["writes_or_submits_commands"])
        self.assertEqual(out["reply"]["step"],100)
        source.write_text(json.dumps({**data,"candidates":[{"label":"warmer","intents":[{"name":"ahs:ahu_1_supply_air_temperature_setpoint","unit":"K","op":"add","value":.1}]}]}))
        out=json.loads(subprocess.check_output(prefix+["compare","--input",str(source),"--horizon","2"],env=env))
        self.assertEqual(len(out["candidates"]),2)
        self.assertFalse(out["candidates"][1]["forecast"]["whole_building_energy_known"])
        self.assertFalse((self.path/"commands").exists())
        source.write_text(json.dumps({**data,"step":101,"intents":[]}))
        rc=subprocess.run(prefix+["compile","--input",str(source)],env=env,capture_output=True)
        self.assertEqual(rc.returncode,2)

if __name__=="__main__":
    unittest.main()
