"""Pure reference-history tests; no simulator and no diagnostic case values in policy."""
import math,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
here=Path(__file__).parent
scope={'np':np,'math':math};exec((here/'service.py').read_text(),scope);exec('class StubParent:\n    def reconcile_pending_heat(self,b,m): self.fallback=True\nclass Actor(StubParent):\n'+(here/'methods.py').read_text(),scope)
A=scope['Actor']
def mk():
 a=A();a.previous_tank=340.;a.last_tank_cmd=350.;a.hvac_id=SimpleNamespace(is_ashp=False);a.instant_boiler=None
 a._service_reference=None;a._service_native=None;a._service_rise=[];a._service_fall=[];a._service_rates=None;a.service_max_reference_gap_K=0.;a.ctx_tank=340.
 b=SimpleNamespace(building_meta_data={});return a,b
class History(unittest.TestCase):
 def test_partial_before_mode_confirmation(self):
  a,b=mk();a._service_prepare(342.5,b);self.assertEqual(a._service_rise,[2.5]);self.assertIsNone(a._service_rates);self.assertEqual(a.ctx_tank,340.)
  a.instant_boiler=False
  for prev,now in [(342.5,345.),(345.,347.5),(347.5,350.)]:a.previous_tank=prev;a._service_prepare(now,b)
  self.assertEqual(a._service_rise,[2.5,2.5,2.5]);self.assertIsNone(a._service_rates)
  a.last_tank_cmd=310.
  for prev,now in [(350.,349.5),(349.5,349.),(349.,348.5)]:a.previous_tank=prev;a._service_native=310.;a._service_prepare(now,b)
  self.assertEqual(a._service_rates,(2.5,.5));self.assertEqual(a._service_reference,348.5)
 def test_reference_not_sensor(self):
  a,b=mk();a.instant_boiler=False;a._service_rise=[2.5]*3;a._service_fall=[.5]*3;a._service_reference=348.5;a.previous_tank=348.5;a.last_tank_cmd=348.5;a._service_native=310.;a.ctx_tank=348.5;a._service_prepare(348.5,b)
  self.assertEqual(a._service_reference,348.);self.assertEqual(a._service_tank_for_planning(),348.);self.assertEqual(a.ctx_tank,348.5);self.assertEqual(a.previous_tank,348.5);self.assertEqual(a.last_tank_cmd,348.5)
 def test_unsupported_header_and_mode(self):
  a,b=mk();a._service_rise=[2.5]*3;a._service_fall=[.5]*3;a.instant_boiler=None;a._service_prepare(342.5,b);self.assertIsNone(a._service_rates)
  a.instant_boiler=False;b.building_meta_data={'header_resistance':.01};a._service_prepare(342.5,b);self.assertIsNone(a._service_rates)
 def test_pending_reconciles_actual_precommand_input(self):
  a,b=mk();a.baseline=b;a.response=SimpleNamespace(pending=None);a.WATER=.561;a.DISCHARGE=308.15;a._service_pending=(np.array([.5]),np.array([285.]),np.array([.1]),337.5);a.previous_valves=np.array([.1]);a.reconcile_pending_heat(b,340.)
  q=min(.561*.1*(337.5-285),.5*(308.15-285));np.testing.assert_allclose(a.response.pending[0],[.5*285+q]);self.assertIsNone(a._service_pending);self.assertIsNone(a.previous_valves)
if __name__=='__main__':unittest.main()
