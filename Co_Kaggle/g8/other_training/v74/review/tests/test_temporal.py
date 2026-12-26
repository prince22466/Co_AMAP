"""V74 first-arrival history regression through the organizer's actual gateway.

Run with CO_AMAP_REPO, V74_ORIGINAL_NOTEBOOK and V74_REVIEWED_NOTEBOOK set.
Use the shared test_planner.py gateway fixture in this directory; this test
generates fictional gateway observations and never reads private telemetry.
""" 
import os
from pathlib import Path
from unittest import TestCase,main
import numpy as np

ORIGINAL=Path(os.environ['V74_ORIGINAL_NOTEBOOK'])
REVIEWED=Path(os.environ['V74_REVIEWED_NOTEBOOK'])
assert ORIGINAL.is_file() and REVIEWED.is_file()
# The shared historical V73 fixture imports this variable at module load.
# Only its gateway utilities are used below, never the V72 notebook.
os.environ.setdefault('V72_FIXTURE_NOTEBOOK',str(ORIGINAL))
import test_planner as t

class TestArrivalHistory(TestCase):
    def run_prefix(self,g,n):
        water=350.
        for i in range(n):
            x=t.obs(i,water=water)
            a=t.call(g,x,start=i==0)
            water=330.+20.*float(a['continuous_action'][3])
        actor=g[0]._policy.actor
        self.assertEqual(len(actor._dayrx_runs),2)
        self.assertEqual(actor._dayrx_tick,n-1)
        return actor,water

    def test_gateway_duplicate_clock_resets_parallel_bank(self):
        for note,expect in [(ORIGINAL,False),(REVIEWED,True)]:
            with self.subTest(notebook=note.name),t.gateway(note,'duplicate'+note.stem) as g:
                n=2*288+80
                actor,water=self.run_prefix(g,n)
                self.assertFalse(actor._dayrx_seen)
                self.assertEqual(actor._dayrx_runs,[(0,84),(1,84)])
                dup=t.obs(n-1,water=water,people=3.)
                t.call(g,dup)
                actor=g[0]._policy.actor
                self.assertFalse(actor._v72_ready)
                self.assertEqual(actor._dayrx_runs==[],expect)
                self.assertEqual(actor._dayrx_tick is None,expect)
                t.call(g,t.obs(n,water=water))
                actor=g[0]._policy.actor
                self.assertEqual(actor._dayrx_runs==[],expect)
                print(note.name,'after duplicate + 1 subsequent',actor._dayrx_runs,'first=',actor._dayrx_first,'seen=',actor._dayrx_seen)

    def test_gateway_fractional_count_resets_parallel_bank(self):
        for note,expect in [(ORIGINAL,False),(REVIEWED,True)]:
            with self.subTest(notebook=note.name),t.gateway(note,'fractional'+note.stem) as g:
                n=2*288+80
                actor,water=self.run_prefix(g,n)
                t.call(g,t.obs(n,water=water,people=.4))
                actor=g[0]._policy.actor
                self.assertEqual(actor._dayrx_runs==[],expect)
                self.assertEqual(actor._dayrx_first is None,expect)
                print(note.name,'after fractional',actor._dayrx_runs,'first=',actor._dayrx_first,'seen=',actor._dayrx_seen)

    def test_normal_parity(self):
        with t.gateway(ORIGINAL,'normal_original') as a,t.gateway(REVIEWED,'normal_reviewed') as b:
            w=350.
            for i in range(4*288):
                old=t.call(a,t.obs(i,water=w),start=i==0)
                new=t.call(b,t.obs(i,water=w),start=i==0)
                t.parity(old,new)
                oldstate=a[0]._policy.actor;newstate=b[0]._policy.actor
                for field in ('_dayrx_runs','_dayrx_tick','_dayrx_first','_dayrx_length','_dayrx_seen'):
                    self.assertEqual(getattr(oldstate,field),getattr(newstate,field))
                w=330.+20.*float(old['continuous_action'][3])

if __name__=='__main__':main(verbosity=2)
