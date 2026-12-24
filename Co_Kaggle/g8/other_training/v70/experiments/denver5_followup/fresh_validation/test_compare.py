import copy, unittest
from compare import summarize,PINS
def row(v,case,loss=1.,steps=8640):
    return {'scenario':case,'version':v,'phase':'holdout','steps':steps,'full_episode':steps==8640,'loss':loss,'energy':loss*.4,'carbon':loss*.4,'comfort':loss*.2,'total_raw_kwh':loss*50,'start':'start','end':'end','terminated':False,'truncated':False,'panel_sha256':'p','bench_sha256':'x','simulator_source_tree_sha256':'x','input_sha256':{},'versions':{},'occupancy_and_time_sha256':'occ','opening_hour_windows':1,'room_safety':{k:{'occupied_room_steps':52,'cold':1,'hot':2,'worst_cold_K':.2,'worst_hot_K':.4} for k in ('all','opening_hour')},'by_room':{'r':[52,1,2,.2,.4]},'by_room_opening_hour':{'r':[52,1,2,.2,.4]},'per_room_peak_first_timestamp':{k:{'r':[None,None]} for k in ('all','opening_hour')},'source_sha256':PINS.get(v,'z'),'shadow_67':{'all_steps_exact':True,'notebook_sha256':PINS[67],'first_mismatch_zero_based':None}}
class T(unittest.TestCase):
    def setUp(self):
        self.panel={'dev':[],'holdout':['a','b']}
        self.rows=[row(68,'a',1.),row(70,'a',.8),row(68,'b',2.),row(70,'b',1.8)]
    def test_exact_shadow_ratio(self):
        q=summarize(self.rows,'holdout',self.panel)
        self.assertAlmostEqual(q['aggregate']['vs67']['relative_loss_reduction'],1-1.3/1.5)
        self.assertTrue(q['passes_local_holdout_target'])
    def test_exact_ten_percent_threshold(self):
        rows=[row(68,'a',1.),row(70,'a',.9),row(68,'b',1.),row(70,'b',.9)]
        self.assertTrue(summarize(rows,'holdout',self.panel)['passes_local_holdout_target'])
        rows[1]=row(70,'a',.90000000000001)
        self.assertFalse(summarize(rows,'holdout',self.panel)['passes_local_holdout_target'])
    def test_shadow_divergence(self):
        self.rows[0]['shadow_67']['all_steps_exact']=False
        with self.assertRaises(ValueError): summarize(self.rows,'holdout',self.panel)
    def test_explicit_v67_differs(self):
        self.rows.append(row(67,'a',.75)); q=summarize(self.rows,'holdout',self.panel)
        self.assertFalse(q['passes_local_holdout_target']);self.assertTrue(q['aggregate']['vs68']['passes_evaluated_set'])
    def test_require_complete(self):
        with self.assertRaises(ValueError): summarize(self.rows[:2],'holdout',self.panel)
    def test_mismatch_hash(self):
        self.rows[1]['occupancy_and_time_sha256']='bad'
        with self.assertRaises(ValueError): summarize(self.rows,'holdout',self.panel)
    def test_safety(self):
        self.rows[1]['room_safety']['opening_hour']['hot']=100
        self.assertFalse(summarize(self.rows,'holdout',self.panel)['passes_local_holdout_target'])
    def test_room_specific_worse_peak_reported(self):
        self.rows[1]['by_room']['r'][3]+=.01
        q=summarize(self.rows,'holdout',self.panel)
        self.assertTrue(q['passes_local_holdout_target'])
        self.assertFalse(q['passes_stronger_per_room_peak_gate'])
    def test_separate_stress_noop_passes(self):
        p={'dev':[],'holdout':['a','b'],'stress':['s']}
        rr=[row(68,'s',1), row(70,'s',1)]
        for x in rr:x['phase']='stress'
        q=summarize(rr,'stress',p)
        self.assertTrue(q['passes_separate_stress'])
        self.assertFalse(q['passes_local_holdout_target'])
    def test_different_candidate(self):
        self.rows[-1]['source_sha256']='moved'
        with self.assertRaises(ValueError): summarize(self.rows,'holdout',self.panel)
if __name__=='__main__': unittest.main()
