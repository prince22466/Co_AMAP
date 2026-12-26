import unittest, numpy as np
from census import window
class TestPhases(unittest.TestCase):
    def test_partition(self):
        day=np.array([0]*80+[1]*4);occ=np.zeros(84,dtype=bool);occ[[40,41,44,55,56]]=True
        p=window(day,occ,None)
        assert set(p[80:])=={'no_observed_occupancy_day'}
        assert p[3]=='preopen_gt180' and p[4]=='preopen_65to180' and p[27]=='preopen_65to180'
        assert p[28]=='preopen_le60' and p[40]=='first60_occupied' and p[43]=='within_day_vacancy'
        assert p[55]=='later_occupied' and p[57]=='postclose_le60' and p[69]=='postclose_65to180'
    def test_midnight(self):
        p=window(np.array([0,0,1,1]),np.array([True,False,False,True]),None)
        assert list(p)==['first60_occupied','postclose_le60','preopen_le60','first60_occupied']
if __name__=='__main__':unittest.main()
