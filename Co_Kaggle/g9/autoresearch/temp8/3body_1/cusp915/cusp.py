"""One fixed contrast using pinned strip915 helpers. Import does not run a fit."""
from model import *
import time
clk=time.process_time
PIN={
    'model.py':'fec5f624aba83db09c56807e2b335cc67ba0e9d37ec473e150e5fa364605e214',
    'trial.py':'7e470693b240bc9442a10c10e5057e86ccbe6d9f8eed08bcd3235eb6ae75cb48',
    'out/source.json':'a901dec7d85edcc328304d4dbbcc993263b75a2c9e8a7c3da3a6f1eada4d5440',
    'out/trial.json':'40069cfeb729c8368d1f4f9a52440329c174cbee2f56f4772f670b8c9c2b2955'}
SIGNS={'plus':.001,'minus':-.001}
def controls(prev):
    for fn,h in PIN.items():assert sha((prev/fn).read_bytes())==h
    t=json.loads((prev/'out/trial.json').read_text())
    assert t['stop']=='completed' and t['num_lp']==18
    refs={'guard':t['guard']}
    for name in ['zero']+[k+'_small_'+sg for k in ('gradient','constant') for sg in SIGNS]:
        arm=t['arms'][name]
        assert len(arm['steps'])==2 and all(r['optimal'] and not r['status'] for r in arm['steps'])
        refs[name]=arm['end']
    out={}
    for name,a in refs.items():
        assert a['valid'] and all(row['reason']=='ok'for row in a['v20'].values())
        assert a['sha']==sha((prev/'out'/(name+'.csv')).read_bytes())
        out[name]=a['side']
    return out

class Cusp(Source):
    def __init__(self,file):
        super().__init__(file)
        p=self.p;i,j=self.i,self.j
        internal=self.m[i]&self.m[j]&(self.gap<=T)
        boundary=(self.m[i]^self.m[j])&(self.gap<=T)
        d=p[i,2]-p[j,2]
        aligned=internal&(abs(fold(np.rad2deg(d)))<1e-6)
        assert (internal.sum(),boundary.sum(),aligned.sum())==(71,39,49)
        _,lab=connected_components(coo_matrix((np.ones(sum(aligned)),(i[aligned],j[aligned])),shape=(N,N)),directed=False)
        groups=[np.where(lab==k)[0] for k in sorted(set(lab[self.m]))]
        assert sorted(map(len,groups))==[1]*6+[7,7,14]
        y=np.array([p[lab==k,1].mean()for k in lab[self.m]])
        self.g=(y-y.mean())/y.std()
        assert abs(y.std()-2.17303770256)<1e-10 and abs(abs(self.g).max()-1.49121589)<1e-8
        delta={}
        for name,field in [('constant',1.),('smooth',self.stripe),('cusp',self.g)]:
            v=np.zeros(N);v[self.m]=field
            h=.001*(v[i]-v[j])
            plus=half(d+h)-half(d);minus=half(d-h)-half(d)
            avg=(plus+minus)/2
            delta[name]=dict(aligned=avg[aligned].sum(),internal=avg[internal].sum(),
                    boundary=avg[boundary].sum(),positive_internal=int(sum(avg[internal]>1e-7)),
                    internal_plus=plus[internal].sum(),internal_minus=minus[internal].sum())
        assert delta['cusp']['aligned']==0 and abs(delta['cusp']['internal']-.000455185142)<1e-12
        assert abs(delta['smooth']['internal']-.007311260473)<1e-12
        self.summary=dict(groups=groups,aligned_pairs=np.c_[i[aligned],j[aligned]],g=self.g,ids=self.ids,
                          sd=y.std(),rms=np.mean(self.g**2)**.5,deltaH=delta)
    def planned(self,name):
        if name=='guard':return super().planned(name)
        mag=SIGNS[name]
        p=self.p.copy();p[self.m,2]+=mag*self.g
        assert abs(p[:,2]-self.p[:,2]).max()<=.016
        assert abs(np.linalg.norm(p[:,2]-self.p[:,2])-abs(mag)*math.sqrt(34))<1e-12
        return p

def comparison(t):
    c={k:Decimal(v) for k,v in t['controls'].items()}
    report={}
    for name,a in t['arms'].items():
        if not a.get('end',{}).get('valid'):continue
        end=a['end']
        w=Decimal(end['side'])
        diffs={k:str(w-b)for k,b in {'literal':L,**c}.items()if k in ('literal','zero','guard')or k.endswith(name)}
        broken=[axis['physical_loss_count'] for axis in end['profile']['axis']]
        report[name]=dict(cusp_minus=diffs,broken=broken,
            meets_mechanism_gate=w<=min(L,min(c.values()))-PRACTICAL and min(broken)>0)
    return report

def run(file,out,prev):
    t=dict(arms={},num_lp=0,pins=PIN,stop='pending')
    def log():
        t['cpu']=clk(); save(out/'trial.json',t)
    def stop(message):
        t['stop']=message; t['comparison']=comparison(t);log()
        print(message,t['comparison'],clk())
    t['controls']=controls(prev)
    base=Cusp(file)
    meta=base.metadata()
    assert dump(meta)==dump(json.loads((prev/'out/source.json').read_text()))
    t['raw']=meta['raw_v20'];t['static']=base.summary
    guard=base.encode(base.p)
    assert guard==(prev/'out/guard.csv').read_bytes()
    (out/'guard.csv').write_bytes(guard)
    t['guard']=inspect((out/'guard.csv').read_bytes(),base,'guard',float(L))
    print('guard',t['guard']['valid'],t['guard']['side'],clk())
    if not t['guard']['valid'] or t['guard']['side']!=t['controls']['guard']:return stop('guard failure')
    log()
    from trial import hardlp
    for name in SIGNS:
        a=t['arms'][name]=dict(steps=[])
        p=base.planned(name)
        for stage in range(2):
            assert t['num_lp']<4
            if clk()>37:return stop('insufficient CPU remaining')
            t['num_lp']+=1
            r,p,ev=hardlp(base,p)
            a['steps'].append(r)
            if ev:np.savez_compressed(out/(name+'_'+str(stage)+'.npz'),**ev)
            print(name,stage,r['status'],r.get('width'),r.get('loaded_through'),clk())
            log()
            if p is None or r['cpu']>=2:return stop('LP cap or failure')
        dest=out/(name+'.csv')
        dest.write_bytes(base.encode(p))
        a['end']=inspect(dest.read_bytes(),base,name,r['width'])
        print('end',name,a['end']['valid'],a['end']['side'],clk())
        log()
        if not a['end']['valid']:return stop('invalid endpoint')
    stop('completed')
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
