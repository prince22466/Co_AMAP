import os,sys,types,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import test_planner as t

class PlantMapTests(unittest.TestCase):
    def test_gateway_abstains_for_raw_plant_alias_and_casts(self):
        for mode,field,index,value in [('ahu_alias','pressure_indices',0,0),
              ('boiler_alias','pressure_indices',1,3),('fractional','temp_indices',0,0.5),
              ('boolean','temp_indices',0,False),('string','temp_indices',0,'0')]:
            m=t.metadata();m[field][index]=value
            with self.subTest(mode=mode),patch.object(t,'metadata',lambda:m), \
                    t.gateway(t.V72,mode+'_72') as a,t.gateway(t.V73,mode+'_73') as b:
                water=350.
                for i in range(4*288):
                    x=t.obs(i,water=water)
                    old=t.call(a,x.copy(),i==0);new=t.call(b,x.copy(),i==0)
                    t.parity(old,new)
                    p=b[0]._policy
                    self.assertIsNone(p.get_planning_intent())
                    water=330.+20.*float(new['continuous_action'][3])
                self.assertFalse(p.baseline._v73_complete_mapping)
                self.assertGreater(p.v73_planner_statistics.get('room_mapping',0),0)
                self.assertEqual(p.v73_planner_statistics.get('supported_calls',0),0)
    def test_metadata_helper_range_and_optional_empty_roles(self):
        with t.gateway(t.V73,'helper') as g:
            t.call(g,t.obs(72),True);b=g[0]._policy.baseline
            f=g[2]._v73_complete_zone_map
            self.assertTrue(f(b))
            for i in [-1,9]:
                b.building_meta_data['temp_indices']=[i];b.supply_indices=[i]
                self.assertFalse(f(b))
            b.building_meta_data['temp_indices']=[np.int64(0)];b.supply_indices=[0]
            self.assertTrue(f(b))
            b.building_meta_data['water_indices']=[];b.water_indices=[]
            b.building_meta_data['recirculation_indices']=[];b.recirc_indices=[]
            self.assertTrue(f(b),'optional empty arrays should not fail uniqueness check')
if __name__=='__main__':unittest.main(verbosity=2)
