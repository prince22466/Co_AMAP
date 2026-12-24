"""Property tests: execute each frozen notebook overlay's dispatch, no scenario labels."""
from pathlib import Path
import math
from types import SimpleNamespace
import numpy as np
W=Path(__file__).parent
def execute(variant):
    class Native:
        def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
            self.decisions['emergency_tail_safe' if self.danger else 'p10']=1+self.decisions.get('emergency_tail_safe' if self.danger else 'p10',0)
            return self.src
        def _running_limits(self):return self.limits
        def _ahu_index(self,u):return 0
        def _emergency_risk(self,*arg):return self.danger,False
        def _step_weights(self,n,*arg):return np.ones(n+1),np.ones(n+1)*.5,None,None,None,None
    d=dict(AdaptiveBuildingActor=Native,np=np,math=math);exec((W/f'{variant}.py').read_text(),d);return d['AdaptiveBuildingActor']
def init(C,rng,i):
    a=C();a.AIR=.70;a.WATER=.75;a.DISCHARGE=308.15;a.COOL_COP=3.5;a.FAN_EFF=.9;a.AIR_RHO_CP=1.2072
    n=rng.integers(3,10)
    u=dict(pressure=0,recirc=1,supply=2,run=0,zones=[dict(damper=j+3) for j in range(n)])
    a.limits=SimpleNamespace(min_peak=1.25,max_recirc=.55,min_damper=.19) if i%2 else None
    a.hvac_id=None;a.MAX_FLOW_M3_S=18.5;a.mpc_enabled=True;a.ctx_now=True;a.ctx_empty=a.ctx_eod_off=False;a.tail_safe=True;a.ctx_soon=True
    a.response=SimpleNamespace(gain=rng.uniform(.015,.07,n),sigma=rng.uniform(.02,.07,n));a.slices={id(u):np.arange(n)};a.areas={id(u):np.ones(n)/n}
    a.baseline=SimpleNamespace(comfort=(294.,298.));a.ctx_tank=rng.uniform(320,349);a.instant_boiler=False;a.decisions={};a.danger=i%19==0
    low,high=np.full(n,294.),np.full(n,298.);cur=rng.uniform(294.15,297.85,n);out=rng.uniform(281,306)
    lo=.19 if a.limits is not None else .10;floor=1.25 if a.limits is not None else 1.;rmax=.55 if a.limits is not None else .7
    rec=rng.uniform(0,rmax);pk=rng.uniform(floor,1.53);sat=rng.uniform(285.,305.);dm=rng.uniform(lo,1,n);v=np.zeros(n) if i%3 else .22*rng.random(n)
    cont=np.r_[.2*pk**2-1,2*rec-1,(sat-295.)/10,2*dm-1].astype('float32');dis=np.array([1],dtype=np.int32)
    # Construct native flow from sent float32 commands, as an actual decoder would.
    pk=math.sqrt(5*(1+float(cont[0])));rec=.5*(1+float(cont[1]));sat=295+10*float(cont[2]);dm=(1+cont[3:].astype('float64'))/2
    air=a.AIR*pk*dm;s=min(sat,rec*np.mean(cur)+(1-rec)*out);h=np.minimum(v*a.WATER*(350.-s),air*(a.DISCHARGE-s))
    a.src=air,air*s+h,v
    free=cur+rng.uniform(-.13,.13,n);lower=(low-free)/a.response.gain
    return a,u,out,cur,lower,low,high,cont,dis

def check(variant,n=160):
    rng=np.random.default_rng(20261224);C=execute(variant);changes=0;maxT=0.;oa_short=0.;min_delta=0.
    for i in range(n):
        a,u,out,cur,lower,lo,hi,cont,dis=init(C,rng,i);base=cont.copy();orig=a.src
        tx=a.dispatch(u,out,cur,np.zeros_like(cur),lower,lo,hi,cont,dis)
        if np.array_equal(cont,base):continue
        changes+=1
        if variant in ('equal2','mix_guarded'):assert not a.danger
        r,r0=(1+np.array((float(cont[1]),float(base[1]))))*.5
        assert np.isfinite(cont).all() and (abs(cont)<=1.).all()
        def xyz(new,c):
            ar,b,v=new; ret=np.mean(cur);rec=(1.+float(c[1]))/2;s=min(295+10*float(c[2]),rec*ret+(1-rec)*out)
            h=np.minimum(v*a.WATER*(a.ctx_tank-s),ar*(a.DISCHARGE-s))
            f=lo-lower*a.response.gain;T=(f+a.response.gain*(ar*s+h))/(1.+a.response.gain*ar)
            return T,ar*(1-rec)
        t1,oa1=xyz(orig,base);t2,oa2=xyz(tx,cont)
        maxT=max(maxT,float(abs(t1-t2).max()));oa_short=max(oa_short,float((oa1-oa2).max()))
        assert np.all(oa2>=oa1-2e-6),(variant,i,'room OA shortfall',oa1-oa2)
        assert np.all(abs(t2-t1)<=2e-5),(variant,i,'room heat changed')
        if variant=='equal2' and np.all(orig[2]==0):assert np.all(tx[2]==0)
        if variant.startswith('mix'):
            assert r<r0;assert np.array_equal(cont[0:1],base[0:1]);assert np.array_equal(cont[2:],base[2:])
            for dx in (-.25,0,.25):
                m=lambda rc:rc*(np.mean(cur)+dx)+(1-rc)*out
                s=295+10*float(base[2])
                assert abs(min(s,m(r))-min(s,m(r0)))<2e-5
                pa=1000*(1.+float(base[0]));L=lambda rc:pa*(2-rc)/(1000*a.FAN_EFF*a.AIR_RHO_CP)+(m(rc)-min(s,m(rc)))/a.COOL_COP
                assert L(r)<L(r0)+2e-6
    assert changes>0
    print(variant,n,'fixtures',changes,'positive; max mapped T delta',maxT,'K; worst nominal OA shortfall',oa_short)
if __name__=='__main__':
    for variant in ('equal2','mixonly','mix_guarded'):check(variant)
