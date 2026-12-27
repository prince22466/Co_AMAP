"""Small deterministic, pure-CPU, synthetic selection parity tests; no simulator needed."""
import json
import os
from pathlib import Path
import math
import sys
import types
import unittest
import numpy as np
from patch_selector import patch_source

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['V76_BASE_NOTEBOOK']).resolve()

def module(name,src):
    m=types.ModuleType(name)
    sys.modules[name]=m
    m.smart_buildings_inference_server=types.SimpleNamespace(Policy=object)
    src=src.replace('from kaggle_evaluation import smart_buildings_inference_server\n','')
    exec(compile(src,'<'+name+'>','exec'),m.__dict__)
    return m

def actor(mod,n,rng):
    a=mod.AdaptiveBuildingActor(None,horizon=10)
    m=n+2
    ex=rng.random(m); sh=rng.random((m,m))
    w=mod.WallExchange(ex,sh)
    w.rates=rng.uniform(0.,.2,(2,m)); w.weights=rng.random((4,m))
    a.response=types.SimpleNamespace(walls=w,prev_current=rng.normal(295.,1.,m),sigma=rng.uniform(.03,.095,m),
                                     geometry_control=True,wall_forecast=object(),
                                     gain=rng.uniform(.14,.92,m),memory=rng.uniform(.35,.68,m))
    a.adaptive_hvac=False;a.ctx_tank=331.;a.instant_boiler=False;a._effective_occ_rooms=lambda:2
    return a

class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=next(''.join(c['source']) for c in json.loads(BASE.read_text())['cells']
                    if 'class AdaptiveBuildingActor' in ''.join(c['source']))
        cls.old=module('_v76_orig',source)
        cls.new=module('_v76_fast',patch_source(source))
    def test_batch_projection(self):
        limits=types.SimpleNamespace(min_peak=1.28,min_damper=.33,max_recirc=.52)
        for n in (1,2,9):
            old=actor(self.old,n,np.random.default_rng(98)); new=actor(self.new,n,np.random.default_rng(98))
            rng=np.random.default_rng(44+n)
            r,p,aa,s=rng.random(7),rng.uniform(.8,2.,7),rng.uniform(0.,1.5,(7,n)),rng.uniform(285.,305.,7)
            pars=(298.,278.,rng.uniform(-1.,1.,n),rng.uniform(291.,295.,n))
            expected=list(zip(*(old._project_running(limits,r[i],p[i],aa[i],s[i],*pars) for i in range(len(r)))))
            got=new._v76_project_rows(limits,r,p,aa,s,*pars)
            for x,y in zip(expected,got): np.testing.assert_array_equal(x,y)
    def test_scores(self):
        for n,c in ((1,4),(2,8),(9,12)):
            sl=slice(1,1+n)
            a,b=[actor(m,n,np.random.default_rng(177)) for m in (self.old,self.new)]
            for tag in ('occupied','pre','closing','unoccupied','all-coast','future-terminal','extreme'):
                rng=np.random.default_rng(903+n)
                occ=np.ones(a.horizon+1,dtype=bool)
                if tag=='pre':occ[:4]=False
                if tag=='closing':occ[-7:]=False
                if tag=='unoccupied':occ[:]=False
                if tag=='future-terminal':occ[1:-1]=False
                v=rng.random(n)>.8
                cur=rng.uniform(292.5,298.5,n); idle=cur+rng.normal(0.,.2,n)
                r=rng.random(c)>.25; ar=rng.uniform(.1,.8,(c,n)); vl=rng.uniform(0.,.4,(c,n)); ar[~r]=0; vl[~r]=0
                low=np.where(v,290.,294.1); high=np.where(v,301.,296.9)
                if tag=='all-coast':
                    cur[:]=295.; idle[:]=295.; ar[:]=0; vl[:]=0
                ns=(r,rng.uniform(285.,305.,c),rng.uniform(.1,.7,c),rng.uniform(1.,1.5,c),
                    ar,vl,274. if n!=2 else 309.,np.ones(n)/n,cur,idle,a.response.gain[sl],
                    a.response.memory[sl],294.,297.,low,high,np.full(n,.05),v,
                    np.linspace(.001,.002,a.horizon+1),np.linspace(.0008,.001,a.horizon+1),occ,
                    .0012,.001,1. if occ[-1] else 0.,sl,tag=='extreme')
                for method in ('_rollout_score','_v74_rollout_score'):
                    e=getattr(a,method)(*ns);g=getattr(b,method)(*ns)
                    if method=='_rollout_score': e=(e,);g=(g,)
                    for x,y in zip(e,g):
                        np.testing.assert_array_equal(x,y,err_msg=f'{n}, {tag}, {method}')
    def test_secondary(self):
        unit={'supply':0,'recirc':1,'pressure':2,'zones':[{'damper':3},{'damper':4}]}
        n=2; sl=slice(1,3)
        for adaptive in (False,True):
            traces=[];all_results=[]
            for mod in (self.old,self.new):
                a=actor(mod,n,np.random.default_rng(2))
                a._v73_planning_intent={'urgency':np.array([.3,.4,.7,.2])}; a.baseline=types.SimpleNamespace(comfort=(294.,297.))
                a.areas={id(unit):np.ones(n)/n};a._emergency_risk=lambda *x:(False,False)
                a._v73_note=lambda *args:None
                a.ctx_now=True;a.ctx_soon=True;a._step_weights=lambda *x:(None,)*6
                if adaptive:
                    limits=types.SimpleNamespace(min_peak=1.3,min_damper=.2,max_recirc=.55)
                    a._running_limits=lambda:limits
                cur=np.array([293.,293.2]); low=np.array([294.2,294.2]);high=np.array([296.8,296.8])
                demand=np.array([.2,.3]); lower=demand.copy()
                c=np.array([.1,.4,-.8,0.,0.]); pk=math.sqrt(5*(float(c[2])+1.)); native=(np.full(n,a.AIR*pk*.5),None,np.array([1.,1.]))
                def menu(*unused):
                    s=np.array([295.,295.,295.,294.,294.,294.,307.,294.,296.,294.]);nr=len(s)
                    r=np.array([True,False]+[True]*(nr-2)); rc=np.linspace(.4,.6,nr);rc[2]=rc[0]
                    p=np.ones(nr);d=np.full((nr,n),.6);v=np.full((nr,n),.1)
                    d[3,1]=1.01; d[4,0]=np.nan; v[5,0]=1.01;v[7,0]=0.;p[-1]=0.
                    return r,s,rc,p,list(d),a.AIR*p[:,None]*d,v,list(map(str,range(nr)))
                a._build_candidates=menu
                def spy(*args):
                    traces.append([np.copy(x) for x in args[:6]])
                    k=len(args[0]);return np.linspace(1.,.6,k),np.zeros((k,2)),np.zeros((k,2,10,2)),np.zeros((k,2,10,2))
                a._v74_rollout_score=spy
                orig_tighten=mod._v73_tighten_band
                mod._v73_tighten_band=lambda *args: (None,'test')
                try:
                    result=a._v74_compare_service(unit,275.,cur,demand,lower,low,high,c,native,sl)
                    self.assertIsNotNone(result);all_results.append(result)
                finally:mod._v73_tighten_band=orig_tighten
            self.assertEqual(len(traces),2)
            self.assertGreater(len(traces[0][0]),2)
            for x,y in zip(*traces):np.testing.assert_array_equal(x,y)
            for x,y in zip(*all_results):np.testing.assert_array_equal(x,y)
if __name__=='__main__':unittest.main(verbosity=2)
