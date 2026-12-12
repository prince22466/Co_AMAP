"""Static check only. No optimizer. Optional independent re-run of v20 on saved CSVs."""
from model import *
import os
def chart(base):
    p=base.abs_p;i,j=base.i,base.j;mask=base.m
    out=[]
    for a,b in [(25,26),(73,81),(81,82),(26,34)]:
        row=np.where((i==a)&(j==b))[0].item()
        assert base.eligible[row].sum()==1 and mask[a]!=mask[b]
        own=a if base.owner[row]<2 else b
        other=a+b-own
        d=p[other,2]-p[own,2]
        sd,cd=math.sin(d),math.cos(d)
        assert abs(sd*cd)>.001
        hp=(np.sign(sd)*cd-np.sign(cd)*sd)*.5
        nx,ny=base.u[row]
        rel=nx*(p[b,1]-p[a,1])-ny*(p[b,0]-p[a,0])
        deriv=rel+hp if mask[own] else -hp
        factor=base.stripe[np.where(base.ids==(own if mask[own]else other))[0].item()]
        out.append([a,b,int(base.eligible[row].argmax()),float(round(deriv,7)),float(round(deriv*factor,7))])
    return out

def verify_saved(file,out):
    base=Source(file)
    s=json.loads((out/'source.json').read_text())
    t=json.loads((out/'trial.json').read_text())
    assert dump(base.metadata())==dump(s)
    assert t['stop']=='completed' and t['num_lp']==18 and t['cpu']<90
    expected=['zero']+[k+'_'+v+'_'+q for v in ['small','large']for q in ['plus','minus']for k in ['gradient','constant']]
    assert sorted(t['arms'])==sorted(expected)
    scores={}
    widths={}
    diag={}
    minpair=minwall=1.
    for name in ['guard']+expected:
        p=base.planned(name)
        if name!='guard':
            arm=t['arms'][name]
            assert len(arm['steps'])==2
            for stage,r in enumerate(arm['steps']):
                assert r['status']==0 and r['optimal']
                z=np.load(out/(name+'_'+str(stage)+'.npz'),allow_pickle=False)
                q=z['p']; i,j=base.i,base.j
                normal,h,_,selected,_,_=axes(p,i,j)
                assert np.array_equal(selected,z['selected']) and np.array_equal(q[:,2],p[:,2])
                assert (abs(q[:,:2]-base.p[:,:2])<=C+1.01e-9).all()
                assert min(old_projection(q,i,j,normal))>=-1.01e-9
                assert walls(q).max()<=r['width']/2+1.01e-9
                dual=z['dual'];wp=dual[len(i):].reshape(N,4)
                assert min(dual)>=-1e-8
                net=wp[:,1::2]-wp[:,::2]
                np.add.at(net,i,normal*dual[:len(i),None])
                np.add.at(net,j,-normal*dual[:len(i),None])
                net-=(z['up'][:-1]+z['lo'][:-1]).reshape(N,2)
                assert abs(net).max()<2e-7 and abs(wp.sum()-2.)<1e-7
                assert max(abs(wp.sum(0)-r['dual_wall_sums']))<1e-10
                assert np.array_equal(((dual[:len(i)]>1e-7)[:,None]&base.eligible).sum(0),r['loaded_through'])
                p=q
            entry=arm['end']
            W=r['width']
            charged=(dual[:len(i)]>1e-7)
            lost=(old_projection(q,i,j,base.u)<=-1e-6)
            diag[name]=dict(last_lp_through=r['loaded_through'],
                old_lost_and_new_loaded=((charged&lost)[:,None]&base.eligible).sum(0),
                descriptive_xy_shares=np.round(wp[:,::2].sum(0),10))
        else:
            entry=t['guard'];W=float(L)
        raw=(out/(name+'.csv')).read_bytes()
        assert base.encode(p)==raw and sha(raw)==entry['sha']
        assert entry['valid'] and not entry['strict'] and not entry['practical']
        assert W*(1+ETA)==entry['box']
        paths=parsed(raw)
        for k,rte in paths.items():
            a=hard_check(rte,base,base.planned(name),entry['box'])
            assert a['pass_all'] and dump(a)==dump(entry['physical'][k])
            minpair=min(minpair,a['nearest_gap']);minwall=min(minwall,a['wall_margin'])
        assert dump(profile(base,paths['decimal']))==dump(entry['profile'])
        v=entry['v20']
        if os.environ.get("RECHECK","0")=="1":assert dump(verify(raw,N))==dump(v)
        assert all(w['reason']=='ok'for w in v.values())
        worst=max(Decimal(w['side'])for w in v.values())
        assert worst==Decimal(entry['side']) and worst>L
        widths[name]=worst
        scores[name]=str(worst)
    diffs={k[9:]:str(x-widths['constant_'+k[9:]]) for k,x in widths.items()if k.startswith('gradient_')}
    assert len(diffs)==4 and all(Decimal(x)>0 for x in diffs.values())
    print(dump(dict(checked_exports=len(widths),arms=9,verified_lp_systems=18,worst_widths=scores,minimum_separation=minpair,
       minimum_wall=minwall,root=str(L),gradient_minus_constant=diffs,descriptive_multipliers=diag,
       fixed_center_gap_slopes=chart(base),score_offer=False)))
if __name__=='__main__':verify_saved(sys.argv[1],Path(sys.argv[2]))
