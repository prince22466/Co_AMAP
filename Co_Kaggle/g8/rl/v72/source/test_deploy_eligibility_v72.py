"""Root-approved pre-FIT exposure correction: purely synthetic fixture."""
import unittest,numpy as np
import train_v72_final as D
class TestDeploymentEligibility(unittest.TestCase):
 def test_positive_outside_native_and_critical_history_masks(self):
  e={'now':np.zeros((4,2)), 'total':np.array([0.,2.,3.,1.]),'service':np.array([False,False,True,False]),'event_supported':np.array([[True,True],[True,True],[True,True],[True,False]]),'deploy_room':np.array([[False,False],[False,False],[True,False],[True,True]])}
  o={'supported':np.ones(4,bool)}
  np.testing.assert_equal(D.deploy_eligible(e,o),[[False,False],[False,False],[True,False],[True,False]])
  np.testing.assert_equal(D.deploy_eligible(e,o,True),[[False,False],[False,False],[True,False],[False,False]])
  # The off-native-service positive count at tick 3 must participate in the
  # global CAL false-score threshold if critical history is valid.
  self.assertTrue(D.deploy_eligible(e,o)[3,0]);self.assertFalse(D.deploy_eligible(e,o,True)[3,0])
if __name__=='__main__':unittest.main()
