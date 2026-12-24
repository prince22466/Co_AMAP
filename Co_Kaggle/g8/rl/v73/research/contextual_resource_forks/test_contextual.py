"""Pure/real organizer-fixture tests, no simulator or future labels."""
from pathlib import Path
import tempfile,unittest,types
from unittest.mock import patch
import numpy as np
from test_v73_gateway import gateway,obs,call,PARENT,V73
import collect_contextual as C
import v73_metrics as M
class ContextTests(unittest.TestCase):
    def test_native_vertex_challengers_mask_and_gain_floor(self):
        with gateway(V73,'ctx-vertex') as g:
            f=g[2]._ctx_native_vertex_challengers
            cost=np.array([1.,1.02,2.,1.01])
            feats=np.array([[0.,0.,0.,0.,0.],[-1.,-1.,-1.,-1.,-1.],[1.,1.,1.,1.,1.],[-1.,-1.,-1.,-1.,-1.]])
            legal=np.array([True,True,True,False])
            x=f(cost,feats,legal,0,.001)
            self.assertIn(1,x);self.assertNotIn(3,x);self.assertNotIn(0,x)
            for j,(bias,result) in x.items():
                self.assertEqual(g[2]._v73_native_index(result,.001),j)
                self.assertLessEqual(np.abs(bias).max(),1.)
            self.assertFalse(f(cost,feats,np.array([True,False,False,False]),0,.001))
    def test_organizer_fixture_passive_anchor_exact(self):
        with gateway(PARENT,'native-anchor') as a,gateway(V73,'logger-anchor') as b:
            for t in range(80):
                x=obs(t,room=296.97,outside=310.,tank=350.)
                aa=call(a,x.copy(),t==0);bb=call(b,x.copy(),t==0)
                if t==0:b[0]._policy.configure_contextual_fork('anchor')
                for k in aa:self.assertEqual(aa[k].tobytes(),bb[k].tobytes())
                self.assertEqual(a[0]._policy.storage_safety.report(),b[0]._policy.storage_safety.report())
            d=b[0]._policy.v73_diagnostics
            self.assertEqual(len(d['observation_sha256']),79);self.assertIsNone(d['actual_intervention'])
    def test_mismatch_prefix_fails_before_action(self):
        with gateway(V73,'logger-prefix') as b:
            call(b,obs(0),True);p=b[0]._policy
            p.configure_contextual_fork('fork',{'step':0,'prefix_obs_sha256':['wrong']})
            with self.assertRaisesRegex(ValueError,'FORK_ABORT'):call(b,obs(1))
            self.assertEqual(p.v73_diagnostics['actual_action_sha256'],[])
    def test_plan_sampling_reads_only_causal_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for c in C.CASES:
                p=root/c;p.mkdir()
                ca=np.array([0],np.float32);di=np.array([1],np.int32)
                ah=C.E.actual_command_hash({'continuous_action':ca,'discrete_action':di})
                q={'events':[],'event_days':[],'observation_sha256':['obs'],'actual_action_sha256':[ah]}
                if c=='tr04':
                    ch=[dict(candidate=j,bias=[1.]*5,expected_score_digest='cost',resource_delta=[0.]*5) for j in (1,2,3)]
                    q['events']=[dict(step=0,ahu=0,public_day=0,incumbent=0,menu_sha256='menu',decision_state_sha256='state',public_obs_sha256='obs',native_action_sha256=ah,context={'causal':True},choices=ch,anchor_continuous_action=ca.tolist(),anchor_discrete_action=di.tolist())];q['event_days']=[0]
                M.write(p/'causal-menu.json',q)
            a=C.select_plans(root);b=C.select_plans(root)
            self.assertEqual(a,b);self.assertEqual(len(a),2)
            self.assertEqual(set(x['case'] for x in a),{'tr04'})
            self.assertFalse(any('actual_score' in x for x in a))
    def test_actual_selected_command_veto_outside_ahu(self):
        # Technical selected-action fixture: exercise the exact contextual
        # wrapper's post-native invariants, not a simulator or fitted model.
        with gateway(V73,'ctx-final-invariant') as g:
            call(g,obs(0),True);p=g[0]._policy;a=p.actor;b=p.baseline
            cont=np.array([-.1,-.2,.3,.2,-.8,-.4,-1.],np.float32);disc=np.array([1,0],np.int32)
            obs0=obs(1);sw=p.storage_safety
            unit=b.ahus[0];j=unit['supply']
            h0=g[2]._ctx_digest(np.asarray(obs0));ah=g[2]._ctx_action_digest({'continuous_action':cont,'discrete_action':disc})
            plan={'step':0,'ahu':0,'candidate':1,'prefix_obs_sha256':[h0],'prefix_action_sha256':[],'anchor_continuous_action':cont.tolist(),
              'anchor_discrete_action':disc.tolist(),'native_action_sha256':ah,'menu_sha256':'m','decision_state_sha256':'s'}
            p.configure_contextual_fork('fork',plan)
            parent=type(p).__mro__[1]
            new=cont.copy();new[j]=np.float32(.1)
            def legal(self,xx):
                self.actor._ctx_pending_selected={'airside_expected':{str(j):g[2]._ctx_hex_f32(new[j])}}
                self.storage_safety.previous=None
                return {'continuous_action':new.copy(),'discrete_action':disc.copy()}
            with patch.object(parent,'get_action',legal):
                result=p.get_action(obs0)
            self.assertTrue(p.v73_diagnostics['actual_intervention']['different'])
            self.assertEqual(result['continuous_action'][j],new[j])
            # Independent fresh artificial fixture, attempting same AHU
            # change plus a global boiler target change must abort.
            with gateway(V73,'ctx-illegal-plant') as u:
                call(u,obs(0),True);p2=u[0]._policy
                p2.configure_contextual_fork('fork',plan)
                parent2=type(p2).__mro__[1]
                def illegal(self,xx):
                    new2=new.copy();new2[self.baseline.water_supply]=np.float32(.8)
                    self.actor._ctx_pending_selected={'airside_expected':{str(j):u[2]._ctx_hex_f32(new[j])}}
                    self.storage_safety.previous=None
                    return {'continuous_action':new2,'discrete_action':disc.copy()}
                with patch.object(parent2,'get_action',illegal):
                    with self.assertRaisesRegex(ValueError,'FORK_ABORT'):p2.get_action(obs0)
    def test_fixed_cap(self):
        self.assertEqual(C.MAX_EPISODES,20);self.assertEqual(C.MAX_TICKS,23040)
        self.assertEqual(C.ELIGIBLE_PREFIX,576)
if __name__=='__main__':unittest.main()
