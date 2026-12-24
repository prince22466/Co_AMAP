"""Pure test of strict paired prefix criteria. No simulator or test outcome."""
import copy
from pathlib import Path
import sys
import unittest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'evaluation'))
from compare_tank_pairs import evaluate_pair,evaluate_panel

def sample():
    stat={'occupied_room_steps':10,'cold_steps':1,'hot_steps':0,'worst_cold_K':.25,'worst_hot_K':0.}
    phys={'physical_source_heat_proxy_kwh':100.,'physical_raw_coil_kwh':90.,'physical_shell_kwh':2.,
          'physical_signed_inventory_delta_kwh':3.,'physical_floor_cooling_release_residual_kwh':5.}
    inv={'cvs':10.,'interior_mass':20.,'tank':30.}
    return dict(case='fictional',steps=288,start='t0',end='t1',occupancy_and_time_sha256='same',
      approval_lock_sha256='same',loss=.01,energy=.003,carbon=.004,comfort=.003,total_raw_kwh=100.,
      action_sha256='same',physical_thermal_sums=phys,
      by_room={'room1':dict(stat)},by_room_opening={'room1':dict(stat)},
      by_room_individual_opening={'room1':[{'start_step':100,'metrics':dict(stat)}]},
      terminal_start_inventory=dict(inv),terminal_end_inventory=dict(inv),
      storage_safety={'hold_steps':0,'learned_hold_steps':0,'unprotected_active_gap_steps':0,'unverified_steps':0,
                     'cumulative_budget_exhaustions':0,'learned_cumulative_overshoot_steps':0})
def candidate(b):
    c=copy.deepcopy(b);c['loss']-=.001;c['energy']-=.0004;c['carbon']-=.0006;c['total_raw_kwh']-=1.
    c['action_sha256']='changed';c['storage_safety']['learned_hold_steps']=1
    c['physical_thermal_sums']['physical_raw_coil_kwh']-=1.
    c['physical_thermal_sums']['physical_source_heat_proxy_kwh']-=1.
    return c
class StrictTankPairTests(unittest.TestCase):
    def test_exact_noop_never_qualifies(self):
        b=sample();p=evaluate_panel([(b,copy.deepcopy(b))])
        self.assertFalse(p['qualified_research_prefix']);self.assertFalse(p['gates']['aggregate_loss_lower'])
        self.assertFalse(p['gates']['positive_learned_storage_action'])
    def test_exact_room_and_individual_opening_gate(self):
        b=sample();c=candidate(b)
        self.assertTrue(evaluate_panel([(b,c)])['qualified_research_prefix'])
        # One ULP regression in one opening even when full room aggregate stays equal.
        c['by_room_individual_opening']['room1'][0]['metrics']['worst_cold_K']+=2**-15
        x=evaluate_pair(b,c)
        self.assertFalse(x['strict_case_no_regression']);self.assertEqual(len(x['room_violations']),1)
    def test_cumulative_overshoot_and_inventory_depletion_fail(self):
        b=sample();c=candidate(b)
        c['storage_safety']['learned_cumulative_overshoot_steps']=1
        self.assertFalse(evaluate_pair(b,c)['gates']['zero_storage_safety_violations'])
        c=candidate(b);c['terminal_end_inventory']['tank']-=2.
        self.assertFalse(evaluate_pair(b,c)['gates']['no_adjusted_physical_heat_regression'])
    def test_mismatch_refused(self):
        b=sample();c=candidate(b);c['occupancy_and_time_sha256']='different'
        with self.assertRaises(AssertionError):evaluate_pair(b,c)
if __name__=='__main__':unittest.main(verbosity=2)
