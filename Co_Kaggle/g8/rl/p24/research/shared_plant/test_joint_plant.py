"""Verify shared projection, pressure theorem and hot-water inventory accounting."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np
from joint_plant import (WaterPlant, allocate_shared_water, assemble_global_water,
                         evaluate_joint)


class SharedWaterTests(unittest.TestCase):
    def setUp(self):
        self.air=np.array([.6,.5,.5])
        self.inlet=np.array([285.,283.,286.])
        self.heat=np.array([4.,1.,0.])
        self.plant=WaterPlant()
        self.tank=349.

    def test_exact_delivery_and_header_bound(self):
        for resistance in (0.,.5,50.):
            p=replace(self.plant,header_resistance=resistance)
            a=allocate_shared_water(self.heat,self.air,self.inlet,self.tank,plant=p)
            self.assertIsNotNone(a)
            np.testing.assert_allclose(a.delivered_kw,self.heat)
            self.assertAlmostEqual(a.valve_openings.max(),1.)
            u=3600*a.flow_m3_s
            minimum=float(np.max(u/.108))**2+resistance*float(u.sum())**2
            self.assertAlmostEqual(a.pressure_bar,minimum)
            # Formula independent of the allocation solver: one full-open coil
            # becomes infeasible at strictly lower pressure.
            lower=minimum-1e-4
            required_max_valve=float(np.max(u/.108))/np.sqrt(lower-resistance*u.sum()**2)
            self.assertGreater(required_max_valve,1.)
            self.assertAlmostEqual(a.pump_kw,a.pressure_bar*100*a.flow_m3_s.sum()/.98)

    def test_global_not_sum_of_pump_power(self):
        x,y=np.array([.6,.1]),np.array([.2,.3])
        pressure,command,v,kw=assemble_global_water((x,y))
        _,_,_,x_p=assemble_global_water((x,))
        _,_,_,y_p=assemble_global_water((y,))
        self.assertAlmostEqual(pressure,7.2)
        self.assertAlmostEqual(command,-.28)
        np.testing.assert_allclose(v*np.sqrt(pressure/20),np.r_[x,y])
        self.assertGreater(kw,x_p+y_p)

    def test_infeasible_and_off(self):
        self.assertIsNone(allocate_shared_water(self.heat,self.air*.01,self.inlet,self.tank))
        self.assertIsNone(allocate_shared_water(self.heat,self.air,self.inlet,self.tank,
                                              plant=replace(self.plant,max_pressure_bar=.1)))
        a=allocate_shared_water(np.zeros(3),self.air,self.inlet,self.tank)
        self.assertFalse(a.run)
        np.testing.assert_array_equal(a.valve_commands,[-1.,-1.,-1.])

    def test_inventory_debt_not_hidden(self):
        a,b = [SimpleNamespace(run=True,airflow=np.array([.7]),supply=278.,peak=1.,recirc=.7,
                               intercept=np.array([.7*278.+q]),chiller_kw=0.) for q in (4.,5.)]
        fixed=evaluate_joint([a,b],349,349,260.)
        cold=evaluate_joint([a,b],349,348.6,260.,min_terminal_tank_k=349)
        self.assertIsNotNone(fixed)
        self.assertIsNotNone(cold)
        self.assertAlmostEqual(cold.inventory_deficit_kwh,1.5*4180/3600*.4)
        self.assertAlmostEqual(cold.inventory_change_kwh,-cold.inventory_deficit_kwh)
        self.assertGreater(cold.pump_kw,fixed.pump_kw)
        self.assertLess(cold.thermal_minimum_gas_kwh,fixed.thermal_minimum_gas_kwh)
        # Discharging stored hot water is not a drop in physical input
        # while matching terminal storage; only tiny real standby reduction remains.
        self.assertLess(abs(cold.inventory_debited_gas_kwh-fixed.thermal_minimum_gas_kwh),.001)
        self.assertIsNone(evaluate_joint([a,b],349,348.6,260.,min_terminal_tank_k=349,strict_terminal=True))


if __name__=="__main__":
    unittest.main()
