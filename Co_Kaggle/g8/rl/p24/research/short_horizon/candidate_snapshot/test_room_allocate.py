"""Standalone unit tests and independent linear-program feasibility comparison."""
import math
import unittest

import numpy as np
from scipy.optimize import linprog

from room_allocate import Plant, allocate_off, allocate_stage, realize, recovery_floor


def lp(idle, g, lo, hi, supply, tank, plant, minimize):
    """Independently solve the full LP in conductance, heat, pressure-scaled flow."""
    n = len(idle)
    eye = np.eye(n)
    zero = np.zeros_like(eye)
    peak = np.ones((n, 1)) * plant.air_per_peak
    rows = np.concatenate((
        np.column_stack((-(max(0.0, plant.discharge_k-supply))*eye, eye, np.zeros(n))),
        np.column_stack(((lo-supply)[:,None]*eye, -eye, np.zeros(n))),
        np.column_stack(((supply-hi)[:,None]*eye, eye, np.zeros(n))),
        np.column_stack((-eye, zero, plant.min_damper*peak)),
        np.column_stack((eye, zero, -peak)),
        np.r_[np.ones(n),np.zeros(n+1)][None,:],
    ))
    rhs = np.r_[np.zeros(n),(idle-lo)/g,(hi-idle)/g,np.zeros(2*n),plant.max_airflow]
    water = plant.water_per_valve * max(0.0, tank - supply)
    bounds = [(0,None)]*n + [(0,water)]*n + [(plant.min_peak,plant.max_peak)]
    cost = np.r_[np.ones(n) if minimize == "air" else np.zeros(n), np.zeros(n), float(minimize == "peak")]
    return linprog(cost,A_ub=rows,b_ub=rhs,bounds=bounds,method="highs")


class RoomAllocateTests(unittest.TestCase):
    def setUp(self):
        self.p = Plant(0.7635,0.56)
        self.x = np.array([293.,294.5,293.9])
        self.g = np.array([.39,.38,.35])

    def test_exact_cold_dispatch_and_gateway_codec(self):
        a = allocate_stage(self.x,self.x,self.g,294.,296.,260.,294.,350.,plant=self.p,
                           allow_chiller=False)
        self.assertIsNotNone(a)
        np.testing.assert_allclose(a.predicted_zone_k,[294,294.19831372,294],rtol=0,atol=1e-8)
        self.assertEqual(a.peak,1.0)
        self.assertGreater(a.boiler_kw,5.47)
        self.assertLess(a.boiler_kw,5.48)
        self.assertEqual(a.chiller_kw,0.0)
        n,s,r,p,d = a.normalized_air()
        self.assertEqual(n,1)
        self.assertEqual(s,1.0)
        self.assertAlmostEqual(r,0.4)
        self.assertEqual(p,-0.8)
        np.testing.assert_allclose(0.5*(d+1),a.damper)
        np.testing.assert_allclose(realize(a,self.x,self.g,260,294,350,plant=self.p)[0],
                                   a.predicted_zone_k)
        # One-dimensional nominal optimality is not robust feasibility.
        self.assertLess(realize(a,self.x,self.g,260,294,348,plant=self.p)[0][0],294)

    def test_infeasible_without_bound_relaxation(self):
        kw = dict(plant=Plant(.7635,.56,max_airflow=.12))
        self.assertIsNone(allocate_stage(self.x,self.x,self.g,294,296,260,294,350,**kw))
        self.assertIsNone(allocate_stage(self.x,self.x,self.g,294,296,260,294,270,plant=self.p))
        self.assertIsNone(allocate_stage(self.x,self.x,self.g,294,296,260,294,350,plant=self.p,
                                         recovery_floor=np.full(3,296.1)))
        self.assertIsNone(allocate_stage(self.x,self.x,self.g,294,296,310,304,350,plant=self.p,
                                         sat_candidates=(285,),allow_chiller=False))
        with self.assertRaises(ValueError):
            allocate_stage(self.x,self.x,self.g,294,296,260,294,350,plant=self.p,
                           recirc_candidates=(0.71,))

    def test_off_and_recovery(self):
        idle = np.array([293.2,294.4])
        target = recovery_floor(294.,2,[.45,.3])
        off = allocate_off(idle,.4,293,296,recovery_floor=target)
        self.assertIsNotNone(off)
        self.assertEqual(off.normalized_air()[0],0)
        np.testing.assert_array_equal(off.predicted_zone_k,idle)
        self.assertIsNone(allocate_off(idle,.4,293,296,recovery_floor=recovery_floor(294.,1,[.45,.3])))

    def test_full_linear_program_oracle(self):
        rng=np.random.default_rng(41130)
        passed=0
        for case in range(72):
            n=int(rng.integers(1,8))
            free=rng.uniform(285.,308.,size=n)
            if case % 4 == 0:
                free=rng.uniform(293,296,size=n)
            g=rng.uniform(.09,.9,size=n)
            lo=rng.uniform(292,294,size=n)
            hi=lo+rng.uniform(.65,5.5,size=n)
            supply=float(rng.uniform(274.,306.))
            tank=float(rng.uniform(303.,349.9))
            p=Plant(.7635,.56,min_damper=float(rng.choice([.0,.1,.25])),
                    max_airflow=float(rng.uniform(.16,12)))
            # recirc 0 and SAT 305 set the realized supply to min(305,outdoor).
            allocation=allocate_stage(free,free,g,lo,hi,supply,296,tank,plant=p,recirc_candidates=(0,))
            oracle=lp(free,g,lo,hi,min(305.,supply),tank,p,"air")
            self.assertEqual(allocation is not None, oracle.success, f"LP feasibility mismatch on {case}")
            if allocation is not None:
                passed += 1
                self.assertAlmostEqual(float(allocation.airflow.sum()),oracle.fun,places=7)
                pmin=lp(free,g,lo,hi,min(305.,supply),tank,p,"peak")
                self.assertAlmostEqual(allocation.peak,pmin.fun,places=7)
        self.assertGreater(passed,15)
        self.assertLess(passed,60)


if __name__ == "__main__":
    unittest.main()
