import unittest,math
from pathlib import Path
ns={}
exec(Path('rejoin.py').read_text().split('class AdaptiveBuildingActor(AdaptiveBuildingActor):')[0],ns);L=ns['NativeLeadWitness'];j=ns['_rejoin_no_flow_target']
def native(e,t,high,lead,cool=True):
 if cool:
  for T in (350.,340.,330.,320.,310.):
   e.observe(t,310.,T,T,0.);t+=1
 else:
  e.observe(t,340.,340.,340.,0.);t+=1
 start=310. if cool else 340.
 for i in range(lead):
  w=min(350.,start+2.5*i);e.observe(t,350.,w,w,0.);t+=1
 w=min(350.,start+2.5*lead);e.observe(t,350.,w,w,.02);t+=1
 return t
def slew(w,c):return min(c,w+2.5) if c>=w else max(c,w-.5)
class Tests(unittest.TestCase):
 def test_bounded_floor(self):
  e=L();t=native(e,0,350.,11)
  assert len(e.native_full)==1
  assert 22.49<e.max_extra_K([2.5]*3)<22.5
  t=native(e,t,350.,9)
  assert 17.49<e.max_extra_K([2.5]*3)<17.5
 def test_partial_only_veto(self):
  e=L();t=native(e,0,350.,5,cool=False)
  assert e.max_extra_K([2.5]*3)==0 and len(e.native_other)==1
  t=native(e,t,350.,11)
  assert 7.49<e.max_extra_K([2.5]*3)<7.5 # partial lead caps directly; not a full-cycle variance sample
 def test_full_rejoin(self):
  reference=310.;actual=332.49945
  for i in range(9):
   cmd=j(350.,reference,actual,2.5,.5);assert cmd is not None and cmd<=350.
   reference=slew(reference,350.);actual=slew(actual,cmd)
   assert actual>=reference
  assert reference==actual==332.5
  assert j(350.,reference,actual,2.5,.5)==335.
 def test_unrejoined_early_demand(self):
  reference=310.;actual=330.
  for i in range(3):
   cmd=j(350.,reference,actual,2.5,.5);reference=slew(reference,350.);actual=slew(actual,cmd)
  assert actual-reference==12.5 # cannot call this service invariant
 def test_no_positive_training_from_hold(self):
  e=L();t=native(e,0,350.,11)
  e.observe(t,310.,350.,350.,0.);e.mark_change();t+=1
  e.observe(t,350.,330.,310.,0.);t+=1
  e.observe(t,350.,330.,312.5,.1)
  assert len(e.native_full)==1 and len(e.adverse_after_hold)==1
  assert e.max_extra_K([2.5]*3)==0
 def test_gap_and_invalid(self):
  e=L();t=native(e,0,350.,11);e.observe(t+1,310.,350.,350.,0.)
  assert e.max_extra_K([2.5]*3)==0
  assert j(350.,310.,305.,2.5,.5) is None
if __name__=='__main__':unittest.main()
