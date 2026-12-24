import csv,gzip,tempfile,unittest
from pathlib import Path
from service_compare import compare_service,KEYS
class T(unittest.TestCase):
 def setUp(self):
    self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
    self.a,self.b=self.p/'a',self.p/'b';self.a.mkdir();self.b.mkdir()
    self.rows=[[0,'2023-01-01T10:00:00Z','r',1,294,297,1,.1,.02,100.,-10.],
               [0,'2023-01-01T10:00:00Z','s',0,294,297,0,.2,.04,0.,20.]]
    self.save(self.a,self.rows);self.save(self.b,self.rows)
 def save(self,d,rows):
    with gzip.open(d/'room_trace.csv.gz','wt',newline='') as h:
       w=csv.writer(h);w.writerow(['step','utc_end','room','occupants','heating_K','cooling_K','opening_hour',*KEYS]);w.writerows(rows)
 def test_parity(self):
    self.assertTrue(compare_service(self.a,self.b)['scopes']['all']['exact_delivery_parity'])
 def test_occupied_shortfall(self):
    self.rows[0][8]=.01;self.save(self.b,self.rows)
    q=compare_service(self.a,self.b)['scopes'];self.assertEqual(q['opening_hour_occupied']['outdoor_shortfall_room_steps'],1)
    self.assertEqual(q['all']['changed_rows'],1);self.assertAlmostEqual(q['occupied']['max_outdoor_shortfall_m3_s'],.01)
 def test_changed_occupancy_rejected(self):
    self.rows[0][3]=0;self.save(self.b,self.rows)
    with self.assertRaises(ValueError):compare_service(self.a,self.b)
if __name__=='__main__':unittest.main()
