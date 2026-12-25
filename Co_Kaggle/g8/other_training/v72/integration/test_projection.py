"""Pure V72 safety projection tests; fictional model outputs, no replay labels."""
import unittest
import numpy as np
from projection import project_v72_vacancies

def prediction(scores=(.99,.1),supported=True,admit=None):
 s=np.asarray(scores,float)
 return dict(supported=supported,admission_score=s,vacancy_now=s,vacancy_action=s,
             threshold=.95,admit_vacant=admit)

class ProjectionTests(unittest.TestCase):
 def test_valid_direct_not_native_intersection(self):
  out,why=project_v72_vacancies(prediction(),1,True,True,[True,True]);self.assertEqual(out.tolist(),[True,False]);self.assertEqual(why,'learned_direct')
 def test_no_fixed_count_cap(self):
  out,why=project_v72_vacancies(prediction(),15,True,True,[True,True]);self.assertEqual(out.tolist(),[True,False])
 def test_unsupported_gap_and_missing_aggregate_conservative(self):
  for p,people,service,ready in [(prediction(supported=False),1,True,True),(prediction(),1,True,False),(prediction(),np.nan,True,True),(prediction(),1.2,True,True),(prediction(),1,False,True)]:
   out,_=project_v72_vacancies(p,people,service,ready,[True,True]);self.assertFalse(out.any())
 def test_room_feature_missing_and_backend_reserve(self):
  out,_=project_v72_vacancies(prediction(),1,True,True,[False,True]);self.assertFalse(out.any())
  out,_=project_v72_vacancies(prediction((.99,.99),admit=[True,False]),1,True,True,[True,True]);self.assertEqual(out.tolist(),[True,False])
 def test_all_vacant_contradiction_fails_closed(self):
  out,why=project_v72_vacancies(prediction((.99,.99)),1,True,True,[True,True]);self.assertFalse(out.any());self.assertEqual(why,'aggregate_contradiction')
 def test_nonfinite_model_never_admits(self):
  out,_=project_v72_vacancies(prediction((np.nan,.99)),1,True,True,[True,True]);self.assertEqual(out.tolist(),[False,True])
if __name__=='__main__':unittest.main()
