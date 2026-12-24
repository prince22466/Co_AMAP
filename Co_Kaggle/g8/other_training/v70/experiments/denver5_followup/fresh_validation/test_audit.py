import csv,gzip,hashlib,json,struct,tempfile,unittest
from pathlib import Path
from audit import audit
class AuditTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        d=Path(self.temp.name);self.path=d/'receipt.json';self.trace=d/'trace.csv.gz'
        self.rows=[
            [0,'2023-01-01T10:00:00Z','1'*64,-.25,.25,0.,0.,1,1,0,.2,0.,1],
            [1,'2023-01-01T10:05:00Z','2'*64,-.5,0.,.5,0.,0,0,0,0.,0.,0],
        ]
        ah=hashlib.sha256();rh=hashlib.sha256()
        for row in self.rows: ah.update(bytes.fromhex(row[2]));rh.update(struct.pack('!dddd',*row[3:7]))
        self.record={'steps':2,'action_sha256':ah.hexdigest(),'reward_sha256':rh.hexdigest(),'mean_reward':-.375,'loss':.375,'energy':.125,'carbon':.25,'comfort':0.,'kwh':{'electric_total':.1,'gas_boiler':.25},'total_raw_kwh':.35,'room_safety':{p:{'occupied_room_steps':1,'cold':1,'hot':0,'worst_cold_K':.2,'worst_hot_K':0.} for p in ('all','opening_hour')}}
        self.save()
    def save(self):
        self.path.write_text(json.dumps(self.record))
        with gzip.open(self.trace,'wt',newline='') as f:
            w=csv.writer(f);w.writerow('step utc_end action_sha256 reward energy carbon comfort occupied_rooms cold hot worst_cold_K worst_hot_K opening_hour'.split());w.writerows(self.rows)
    def test_hash_and_reconciliation(self):self.assertTrue(audit(self.path)['trace_totals_match'])
    def test_broken_time(self):
        self.rows[1][1]='2023-01-01T10:10:00Z';self.save()
        with self.assertRaises(ValueError):audit(self.path)
    def test_mutated_action(self):
        self.rows[1][2]='3'*64;self.save()
        with self.assertRaises(ValueError):audit(self.path)
    def test_mutated_safety(self):
        self.record['room_safety']['all']['cold']=0;self.save()
        with self.assertRaises(ValueError):audit(self.path)
