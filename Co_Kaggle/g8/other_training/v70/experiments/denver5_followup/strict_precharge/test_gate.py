import unittest,math
from evidence_gate import NativePrechargeEvidence as E

def replay(nlead,low=310.,rate=2.5):
 e=E();t=0
 # Genuine cooldown with a native command and a measured falling tank.
 for tank in [350.,340.,330.,320.,low]:
  e.observe(t,310.,tank,0.);t+=1;assert not e.authorize()
 # First no-flow max target begins now; exact observations count causal ticks.
 for i in range(nlead):
  e.observe(t,350.,min(350.,low+i*rate),0.);t+=1;assert not e.authorize()
 e.observe(t,350.,min(350.,low+nlead*rate),.1);t+=1
 return e,t

class GuardTests(unittest.TestCase):
 def test_denver_short_lead(self):
  e,i=replay(11);assert e.completed[0]['lead']==11
  assert e.completed[0]['tank_before_valve']==337.5 and not e.completed[0]['confirmed_safe']
  e.observe(i,310.,350.,0.);assert not e.authorize()
 def test_safe_and_unproven_distinct(self):
  e,i=replay(20);assert e.completed[0]['confirmed_safe'] and e.completed[0]['lead']==20
  e.observe(i,310.,350.,0.);assert e.authorize()
  e.mark_hold()
  # Hold cannot become a positive native cycle, only potential invalidating evidence.
  for j in range(1,12):e.observe(i+j,350.,350.,0.)
  e.observe(i+12,350.,350.,.1);assert len(e.completed)==1 and e.after_hold[0]['short']
  e.observe(i+13,310.,350.,0.);assert not e.authorize()
 def test_control_anticipation(self):
  e,i=replay(16);e.observe(i,310.,350.,0.);assert not e.authorize() # observed target exactly, no uncertainty lead
 def test_partial_cooldown_not_full_span(self):
  e,i=replay(10,low=330.);e.observe(i,310.,350.,0.);assert not e.authorize()
 def test_positive_without_precharge(self):
  e=E();e.observe(0,310.,350.,0.);e.observe(1,310.,340.,0.);e.observe(2,350.,340.,.01)
  assert len(e.completed)==1 and not e.completed[0]['confirmed_safe']
 def test_gaps_and_invalid(self):
  e,i=replay(20);e.observe(i,310.,350.,0.);assert e.authorize()
  e.observe(i+2,310.,349.,0.);assert not e.authorize() and not e.completed
  e.observe(i+3,float('nan'),349.,0.);assert not e.authorize()
 def test_slew_uncertainty(self):
  e,i=replay(20,rate=2.);assert not e.completed[0]['confirmed_safe'];e.observe(i,310.,350.,0.);assert not e.authorize()

if __name__=='__main__':unittest.main()
