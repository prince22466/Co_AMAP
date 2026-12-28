import json
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import time
import unittest
import numpy as np
from protocol import make_contract, native_observation, decode_reply, encode_action, atomic_json, response_schema, readable_clock
from run import wait_reply
from compare import compare
from submit_command import publish
from history import init_history, load_history, record_history, history_pointer

def fixture():
    meta={"n_continuous_action":2,"n_discrete_action":1,
          "observation_field_names":["ahu_1_temperature","num_occupants","comfort_mode_now","bad_sensor"],
          "observation_normalization_metadata":{"temperature":{"sample_mean":290.,"sample_std":5.},"bad":{"sample_mean":3.,"sample_std":0.}},
          "action_normalization_metadata":{
              "sat":{"min_native_value":285.,"max_native_value":305.,"min_normalized_value":-1.,"max_normalized_value":1.},
              "valve":{"min_native_value":0.,"max_native_value":1.,"min_normalized_value":-1.,"max_normalized_value":1.}}}
    pairs={"ahu_1_temperature":("ahu_1","temperature"),"bad_sensor":("zone","bad")}
    return make_contract(meta,[("ahu_1","sat"),("ahu_1","run"),("zone","valve")],pairs,lambda x:x=="run",125.)

class Tests(unittest.TestCase):
    def test_interleaved_and_native_decoding(self):
        c=fixture()
        self.assertEqual(native_observation([1.,(10-125)/126.,1.,0.],c),[295.,10.,1.,None])
        self.assertEqual(native_observation([float("nan"),0.,0.,0.],c)[0],None)
        r={"run_id":"A","step":3,"request_id":"R","continuous_native":[295.,0.],"discrete":[1]}
        a=decode_reply(r,c,"A",3,"R")
        np.testing.assert_array_equal(a["continuous_action"],[0.,-1.])
        self.assertEqual(a["continuous_action"].dtype,np.float32)
        self.assertEqual(a["discrete_action"].dtype,np.int32)
        self.assertEqual(encode_action(a,c),{"continuous_native":[295.,0.],"discrete":[1]})
    def test_output_schema_and_clock(self):
        c=fixture();c.update(run_id="A",planned_steps=8640)
        schema=response_schema(c)
        self.assertEqual(schema["properties"]["continuous_native"]["minItems"],2)
        self.assertEqual(schema["properties"]["continuous_native"]["prefixItems"][0]["minimum"],285.)
        self.assertEqual(schema["properties"]["discrete"]["maxItems"],1)
        self.assertEqual(schema["properties"]["run_id"]["const"],"A")
        t={"observations":[{"id":x} for x in ("hod_sin_000","hod_cos_000","dow_sin_000","dow_cos_000")]}
        self.assertEqual(readable_clock([1.,0.,0.,1.],t),{"hour_of_day":6.,"weekday_monday_0":0})
        self.assertEqual(readable_clock([0.,0.,0.,0.],t),{"hour_of_day":None,"weekday_monday_0":None})
    def test_optional_comment_has_no_actuator_effect(self):
        c=fixture()
        r={"run_id":"A","step":3,"request_id":"R","continuous_native":[295.,0.],"discrete":[1]}
        a=decode_reply(r,c,"A",3,"R")
        b=decode_reply(dict(r,comment="Room below its comfort band; request modest reheat."),c,"A",3,"R")
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        for bad in (None,42,["comment"],"x"*501):
            with self.assertRaises(ValueError):decode_reply(dict(r,comment=bad),c,"A",3,"R")
    def test_history_is_causal_complete_and_comment_preserved(self):
        c=fixture();c.update(run_id="A",planned_steps=8640)
        with tempfile.TemporaryDirectory() as td:
            io=Path(td);(io/"readings").mkdir();init_history(io,"A")
            request={"run_id":"A","step":0,"request_id":"R","clock":{"hour_of_day":6},
                     "readings_native":[295.,10.,1.,None],"readings_normalized":[1.,0.,1.,0.],
                     "history":history_pointer(0)}
            reply={"run_id":"A","step":0,"request_id":"R","continuous_native":[295.,0.],"discrete":[1],"comment":"Hold SAT; leave reheat closed."}
            atomic_json(io/"readings"/"00000.json",request)
            self.assertEqual(load_history(io,[]),[])
            with self.assertRaises(ValueError):load_history(io,[0])
            a=decode_reply(reply,c,"A",0,"R")
            record_history(io,c,request,reply,a,[2.,0.,1.,0.],encode_action(a,c))
            # Extra evaluator fields cannot cross this public query boundary.
            atomic_json(io/"readings"/"00000.json",dict(request,previous_reward_components={"loss":.99},scoring_diagnostics={"private":1}))
            hpath=io/"history"/"00000.json"
            transition=json.loads(hpath.read_text())
            atomic_json(hpath,dict(transition,reward=.99,scoring_diagnostics={"private":1}))
            [entry]=load_history(io,[0]);self.assertEqual(entry["reading_before"],request)
            tr=entry["transition"];self.assertEqual(tr["comment"],reply["comment"])
            self.assertEqual(tr["next_readings_native"][0],300.)
            self.assertEqual(tr["applied_native"],encode_action(a,c))
            self.assertNotIn("reward",tr);self.assertNotIn("scoring_diagnostics",tr)
            with self.assertRaises(ValueError):load_history(io,[1])
            with self.assertRaises(ValueError):record_history(io,c,request,reply,a,[2.,0.,1.,0.],encode_action(a,c))
    def test_illegal_rejected(self):
        c=fixture();good={"run_id":"A","step":3,"request_id":"R","continuous_native":[295.,0.],"discrete":[1]}
        for k,v in [("step",2),("step",True),("run_id","B"),("request_id","old"),("continuous_native",[306.,0.]),
                    ("continuous_native",[float("nan"),0.]),("continuous_native",[True,0.]),("continuous_native",[295.]),("continuous_native",[10**999,0.]),
                    ("discrete",[0.]),("discrete",[2]),("discrete",[True])]:
            with self.subTest(k=k,v=v),self.assertRaises(ValueError): decode_reply(dict(good,**{k:v}),c,"A",3,"R")
    def test_atomic_transport_and_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"command.json"; record={"run_id":"A","step":0}
            t=threading.Thread(target=lambda:atomic_json(p,record));t.start()
            got,_=wait_reply(p,1,time.monotonic()+1);t.join();self.assertEqual(got,record)
            with self.assertRaises(TimeoutError):wait_reply(p.with_name("absent.json"),.02,time.monotonic()+1)
            p.write_text('{"step":0,"step":1}')
            with self.assertRaises(ValueError):wait_reply(p,1,time.monotonic()+1)
            with self.assertRaises(TimeoutError):wait_reply(p,1,time.monotonic()-1)
    def test_submit_guard_no_overwrite(self):
        c=fixture();c.update(run_id="A",planned_steps=8640)
        with tempfile.TemporaryDirectory() as td:
            io=Path(td);(io/"readings").mkdir();(io/"commands").mkdir()
            atomic_json(io/"contract.json",c)
            init_history(io,"A")
            atomic_json(io/"readings"/"00000.json",{"run_id":"A","step":0,"request_id":"R"})
            reply={"run_id":"A","step":0,"request_id":"R","continuous_native":[295.,.2],"discrete":[1]}
            with self.assertRaises(ValueError):publish(io,0,dict(reply,continuous_native=[306.,.2]))
            self.assertFalse((io/"commands"/"00000.json").exists())
            dest=publish(io,0,reply);self.assertEqual(json.loads(dest.read_text()),reply)
            with self.assertRaises(FileExistsError):publish(io,0,dict(reply,continuous_native=[285.,.2]))
            self.assertEqual(json.loads(dest.read_text()),reply)
            # Even an absent historical file cannot reopen an already committed step.
            dest.unlink()
            atomic_json(io/"history_index.json",{"run_id":"A",**history_pointer(1)})
            with self.assertRaisesRegex(ValueError,"not the outstanding"):
                publish(io,0,reply)
            self.assertFalse(dest.exists())
            # The next current request is still accepted.
            atomic_json(io/"readings"/"00001.json",{"run_id":"A","step":1,"request_id":"S"})
            self.assertTrue(publish(io,1,dict(reply,step=1,request_id="S")).exists())
    def test_astra_reward_feedback_rejected_before_start(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"run"
            proc=subprocess.run([sys.executable,str(Path(__file__).with_name("run.py")),"--repo",td,"--out",str(out),
                                 "--mode","astra","--model-id","fixture","--wall-minutes","1","--reward-feedback"],
                                capture_output=True,text=True)
            self.assertEqual(proc.returncode,2)
            self.assertIn("must remain loss-blind",proc.stderr)
            self.assertFalse(out.exists())
    def test_comparison_rejects_different_horizons_and_prefix(self):
        a={"case":"X","seed":1,"target_steps":8640,"completed_steps":8640,"reward_feedback":False,
           "occupancy_normalization":0.,"mode":"baseline","status":"complete","fallback_actions":0,
           "mean_weighted_energy_carbon_discomfort":[.02,.03,.01],"max_occupied_excursion_K":1.}
        b=dict(a,mode="astra",mean_weighted_energy_carbon_discomfort=[.01,.02,.01])
        self.assertTrue(compare(a,b)["candidate_is_better_without_increasing_any_cost"])
        with self.assertRaises(ValueError):compare(a,dict(b,completed_steps=288))
        a.update(target_steps=288,completed_steps=288);b.update(target_steps=288,completed_steps=288)
        with self.assertRaises(ValueError):compare(a,b)
        self.assertEqual(compare(a,b,True)["steps"],288)

if __name__=="__main__":unittest.main()
