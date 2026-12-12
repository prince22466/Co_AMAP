"""Static check. No LP calls. RECHECK=1 re-evaluates the group CSVs through v20."""
from cusp import *
import os

def independently_check_field(base):
    # Rebuild the graph without using sparse component labels.
    groups=[{int(k)}for k in base.ids]
    edges=set()
    for i,j,gap in zip(base.i,base.j,base.gap):
        if not (base.m[i] and base.m[j] and gap<=T):continue
        d=math.degrees(base.p[i,2]-base.p[j,2])
        if abs(math.remainder(d,90.))>=1e-6:continue
        edges.add((int(i),int(j)))
        u=next(g for g in groups if i in g)
        v=next(g for g in groups if j in g)
        if u!=v:u.update(v);groups.remove(v)
    assert sorted(map(sorted,groups))==sorted(map(list,base.summary['groups']))
    assert edges==set(map(tuple,base.summary['aligned_pairs'])) and len(edges)==49
    y={k:math.fsum(base.p[list(g),1])/len(g) for g in groups for k in g}
    avg=math.fsum(y.values())/len(y)
    std=math.sqrt(math.fsum((v-avg)**2 for v in y.values())/len(y))
    assert max(abs((y[k]-avg)/std-v)for k,v in zip(base.ids,base.g))<1e-13

def audit(file,out,prev):
    t=json.loads((out/'trial.json').read_text())
    assert t['pins']==PIN and controls(prev)==t['controls']
    base=Cusp(file)
    independently_check_field(base)
    assert dump(base.summary)==dump(t['static'])
    assert dump(base.metadata())==dump(json.loads((prev/'out/source.json').read_text()))
    assert t['raw']==base.info['raw_v20']
    assert t['stop']=='completed' and t['num_lp']==4 and t['cpu']<45
    assert set(t['arms'])==set(SIGNS) and comparison(t)==t['comparison']
    records={}
    for name in ['guard',*SIGNS]:
        p=base.planned(name)
        diag={}
        if name=='guard':
            e=t['guard'];width=float(L)
            assert (out/'guard.csv').read_bytes()==(prev/'out/guard.csv').read_bytes()
        else:
            arm=t['arms'][name]
            assert len(arm['steps'])==2
            i,j=base.i,base.j
            for stage,r in enumerate(arm['steps']):
                assert r['optimal'] and r['status']==0 and r['cpu']<2
                z=np.load(out/(name+'_'+str(stage)+'.npz'),allow_pickle=False)
                q=z['p'];a,_,_,sel,_,_=axes(p,i,j)
                assert np.array_equal(sel,z['selected']) and np.array_equal(p[:,2],q[:,2])
                assert abs(q[:,:2]-base.p[:,:2]).max()<=C+1.01e-9
                width=r['width']
                gaps=old_projection(q,i,j,a)
                assert gaps.min()>=-1.01e-9 and walls(q).max()<=width/2+1.01e-9
                dual=z['dual'];wp=dual[len(i):].reshape(N,4)
                assert dual.min()>=-1e-8
                net=wp[:,1::2]-wp[:,::2]
                np.add.at(net,i,a*dual[:len(i),None])
                np.add.at(net,j,-a*dual[:len(i),None])
                net-=(z['up'][:-1]+z['lo'][:-1]).reshape(N,2)
                assert abs(net).max()<2e-7 and abs(wp.sum()-2.)<1e-7
                assert max(abs(wp.sum(0)-r['dual_wall_sums']))<1e-10
                assert abs(dual@np.r_[gaps,(width/2-walls(q)).ravel()])<1e-7
                p=q
            diag=dict(descriptive_wall_xy=wp[:,::2].sum(0),relocked_xy=[u['relocked'] for u in arm['end']['profile']['axis']])
            e=arm['end']
        raw=(out/(name+'.csv')).read_bytes()
        assert sha(raw)==e['sha'] and raw==base.encode(p)
        assert e['box']==width*(1+ETA) and e['valid']
        paths=parsed(raw)
        for k,rte in paths.items():
            r=hard_check(rte,base,base.planned(name),e['box'])
            assert r['pass_all'] and dump(r)==dump(e['physical'][k])
            assert r['pair_count']==418155
        assert dump(profile(base,paths['decimal']))==dump(e['profile'])
        v=e['v20']
        if os.environ.get('RECHECK','0')=='1':assert dump(verify(raw,N))==dump(v)
        assert all(w['reason']=='ok'for w in v.values())
        worst=max(Decimal(w['side'])for w in v.values())
        assert worst==Decimal(e['side']) and worst>L
        if name!='guard':
            co=t['controls']
            assert Decimal(co['constant_small_'+name])<worst<Decimal(co['gradient_small_'+name])
        records[name]=dict(max_side=str(worst),hash=e['sha'],diag=diag,
            minimum_gap=min(k['nearest_gap']for k in e['physical'].values()),
            minimum_wall=min(k['wall_margin']for k in e['physical'].values()))
    delta=t['static']['deltaH']
    dl=sum(Decimal(t['controls']['gradient_small_'+k])-L for k in SIGNS)
    dc=sum(Decimal(records[k]['max_side'])-L for k in SIGNS)
    print(dump(dict(exports=records,comparisons=t['comparison'],literal=str(L),controls=t['controls'],
               fractional_internal_H_reduction=1-delta['cusp']['internal']/delta['smooth']['internal'],
               fractional_smooth_width_penalty_recovered=float(1-dc/dl),verified_lp_records=4,offer=False)))
if __name__=='__main__':audit(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
