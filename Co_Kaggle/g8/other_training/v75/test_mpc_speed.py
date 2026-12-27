"""Public fictional gateway, no physical simulation or hidden data."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from patch_speed import patch_source, HELPERS
import gateway_fixture as g

BASE=Path(os.environ['V75_BASE_NOTEBOOK'])

def render(out, enabled):
    nb=json.loads(BASE.read_bytes())
    cell=next(c for c in nb['cells'] if c['cell_type']=='code' and 'V74_VACANCY_ENABLED=True' in ''.join(c['source']))
    cell['source']=patch_source(''.join(cell['source']), enabled=enabled).splitlines(keepends=True)
    out.write_text(json.dumps(nb))
    return out

class TestSpeed(unittest.TestCase):
    def test_duplicates(self):
        ns={'np':np};exec(HELPERS,ns)
        f=ns['_v75_candidate_equal']
        rng=np.random.default_rng(42)
        for width in (2,4,8,16):
            for _ in range(1000):
                a=(297.,.7,1.,rng.random(width),None,rng.random(width),'a')
                e=float(rng.choice([0.,5e-11,1e-10,2e-10]))
                b=(a[0]+e,a[1],a[2],a[3].copy(),None,a[5].copy(),'b')
                if rng.random()<.5:
                    b[3][0]+=e
                    b[5][-1]-=e
                ns['V75_MPC_SPEED_ENABLED']=False
                old=f(a,b)
                ns['V75_MPC_SPEED_ENABLED']=True
                self.assertEqual(old,f(a,b))

    def test_gateway_parity_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            new=render(Path(tmp)/'speed.ipynb',True)
            with g.gateway(BASE,'speed_off') as a, g.gateway(new,'speed_on') as b:
                counts=[0,0]
                times=[0.,0.]
                originals=[x[2].Version23Policy.get_action for x in (a,b)]
                def wrap(i):
                    def count(self,obs):
                        counts[i]+=1
                        return originals[i](self,obs)
                    return count
                water=350.
                with patch.object(a[2].Version23Policy,'get_action',wrap(0)),patch.object(b[2].Version23Policy,'get_action',wrap(1)):
                    for t in range(576):
                        x=g.obs(t,water=water,room1=293.7 if t%2 else 295.1,room2=298.2 if t%2 else 296.,outdoor=275. if t<288 else 305.)
                        if t in (91,92,225):
                            x[6]=np.nan
                        actions=[]
                        for i,q in enumerate((a,b)):
                            start=time.perf_counter()
                            actions.append(g.call(q,x.copy(),start=t==0))
                            times[i]+=time.perf_counter()-start
                        g.parity(*actions)
                        water=330.+20.*float(actions[0]['continuous_action'][3])
                self.assertLess(counts[1],counts[0])
                self.assertGreaterEqual(counts[1],3)
                print('Paired decisions 576 all exact; nominal calls',counts,'ms/call',[1000*v/576 for v in times])

if __name__=='__main__':unittest.main(verbosity=2)
