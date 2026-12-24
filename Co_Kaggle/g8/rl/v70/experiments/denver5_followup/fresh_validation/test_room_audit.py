"""Small independent room- and occupancy-audit fixture; no simulator work."""
import csv,gzip,hashlib,json,struct,tempfile,unittest
from pathlib import Path
from room_audit import audit_room


class T(unittest.TestCase):
 def setUp(self):
    self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
    s='2023-01-01T10:00:00Z';self.main=[[0,s,1,1,0,.5,0,1]]
    self.rooms=[[0,s,'a',1,293.5,294,297,1,.1,.02,100.,-10.],[0,s,'b',0,300,294,297,1,.2,.04,0.,20.]]
    h=hashlib.sha256();h.update(s.encode()+b'\0')
    h.update(b'a\0'+struct.pack('!d',1.));h.update(b'b\0'+struct.pack('!d',0.))
    ss=hashlib.sha256()
    ss.update(b'a\0'+struct.pack('!dddd',.1,.02,100.,-10.));ss.update(b'b\0'+struct.pack('!dddd',.2,.04,0.,20.))
    self.r={'delivered_service_sha256':ss.hexdigest(),'steps':1,'by_room':{'a':[1,1,0,.5,0.],'b':[0,0,0,0.,0.]},
       'by_room_opening_hour':{'a':[1,1,0,.5,0.],'b':[0,0,0,0.,0.]},
       'per_room_peak_first_timestamp':{k:{'a':[{'step':0,'reward_timestamp':s},None],'b':[None,None]} for k in ('all','opening_hour')},
       'occupancy_and_time_sha256':h.hexdigest()}
    self.save()
 def save(self):
    self.path=self.p/'receipt.json';self.path.write_text(json.dumps(self.r))
    for f,heads,rows in [('trace.csv.gz','step utc_end occupied_rooms cold hot worst_cold_K worst_hot_K opening_hour',self.main),
                          ('room_trace.csv.gz','step utc_end room occupants temp_K heating_K cooling_K opening_hour delivered_airflow_m3_s delivered_outdoor_m3_s delivered_reheat_W delivered_airside_W',self.rooms)]:
       with gzip.open(self.p/f,'wt',newline='') as h:w=csv.writer(h);w.writerow(heads.split());w.writerows(rows)
 def test_passes(self):self.assertTrue(audit_room(self.path)['all_room_peaks_verified'])
 def test_occupancy_change(self):
    self.rooms[1][3]=.1;self.save()
    with self.assertRaises(ValueError):audit_room(self.path)
 def test_occupancy_digest_change(self):
    self.rooms[0][3]=2;self.save()
    with self.assertRaises(ValueError):audit_room(self.path)
 def test_mismatch_room_peak(self):
    self.r['by_room_opening_hour']['a'][3]=.4;self.save()
    with self.assertRaises(ValueError):audit_room(self.path)


if __name__=='__main__':unittest.main()
