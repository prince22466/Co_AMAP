"""Static check only. No optimizer, target submission or fitted source pose used."""
from pathlib import Path
import numpy as np
import csv, io, json, hashlib, sys, time
from transfer_patch import verify,serialize
from math import sqrt,atan,pi

H=lambda x:hashlib.sha256(x).hexdigest()
idx=np.stack(np.triu_indices(72,k=1),axis=1)
theta=atan((9-sqrt(77))/2)

def slab(p):
    # Rebuild actual vertices and project their intervals pair by pair.
    cs=np.cos(p[:,2]);sn=np.sin(p[:,2])
    e=np.c_[cs,sn];f=np.c_[-sn,cs]
    axis=np.stack([e,f],axis=1)
    vertices=p[:,None,:2]+.5*np.stack([e+f,e-f,-e-f,-e+f],axis=1)
    a,b=idx.T
    normal=np.concatenate([axis[a],axis[b]],axis=1)
    A=vertices[a]@normal.swapaxes(1,2)
    B=vertices[b]@normal.swapaxes(1,2)
    gap=np.maximum(B.min(axis=1)-A.max(axis=1),A.min(axis=1)-B.max(axis=1)).max(axis=1)
    ext=np.c_[vertices.max(axis=1),-vertices.min(axis=1)]
    return gap,ext,vertices

def again(path,ref,original):
    raw=(path/ref['file']).read_bytes()
    assert H(raw)==ref['sha256'] and verify(raw,72)==ref['v20']
    assert all(v['reason']=='ok' for v in ref['v20'].values()) and not ref['reaches']
    rows=list(csv.DictReader(io.StringIO(raw.decode())))
    assert [int(r['square_id']) for r in rows]==list(range(72))
    p=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows])
    assert np.max(abs(p[:,:2]-original[:,:2]*(1+3e-8)))<2e-13
    assert np.max(abs(p[:,2]-original[:,2]))<2e-14
    gaps,ext,_=slab(p)
    assert gaps.min()>2.99e-8
    sides=ext.max(axis=0).reshape(2,2).sum(axis=0)
    assert all(abs(float(v['side'])-max(sides))<2e-13 for v in ref['v20'].values())
    return float(gaps.min())

def geometry(path,p,z):
    gap,ext,corners=slab(p)
    assert abs(gap.min()-z['min_gap'])<1e-12
    wall=ext-4.49
    assert (gap< -1e-8).sum()==z['conflicts'] and (wall>1e-8).sum()==z['outside']
    assert np.max(abs(ext.max(axis=0).reshape(2,2).sum(axis=0)-z['box']))<1e-12
    bad=np.maximum(0,np.r_[-gap,wall.ravel()])
    assert abs(float(bad@bad)-z['sq'])<1e-11
    for j,k in enumerate(z['worst']):
        if len(k['ids'])==2:
            q=np.flatnonzero((idx==k['ids']).all(axis=1))[0]
        else:
            q=2556+4*k['ids'][0]+['+x','+y','-x','-y'].index(k['wall'])
        assert abs(bad[q]-k['error'])<1e-12 and abs(np.sort(bad)[-1-j]-k['error'])<1e-12
    assert ('verified' in z)==(gap.min()>=-1e-10)
    if 'verified' in z:again(path,z['verified'],p)
    return corners

def audit_rails(p,corn,seed,rails):
    out=[]
    for r,log in enumerate(rails):
        # The unique rows each have all nine columns in this q9 strip.
        line=[i*8+r+int(i>=9-seed) for i in range(9)]
        assert line==log['idx']
        changes=[]
        for n,(a,b) in enumerate(zip(line,line[1:])):
            u=[];v=[]
            for j in (a,b):
                # nearest longitudinal normal, using all four square normals
                ang=p[j,2]
                t=min([ang+n*pi/2 for n in range(-2,3)],key=lambda x:(abs(x-theta),x))
                d=np.array([np.cos(t),np.sin(t)])
                u.append((corn[b]@d).min()-(corn[a]@d).max())
                f=np.array([-d[1],d[0]])
                A=corn[a]@f;B=corn[b]@f
                v.append(max(B.min()-A.max(),A.min()-B.max()))
            assert abs(max(u)-log['longitudinal'][n])<1e-12
            assert abs(max(v)-log['transverse'][n])<1e-12
            if max(u)<=-.01 and max(v)>=-.001:changes.append(n+1)
        assert changes==log['switched_at']
        out.append(changes)
    return out

def main(o):
    data=json.loads((o/'result.json').read_text())
    assert data['board']=='bae430860954e31d696763edc1b53dc8bcf0f99d'
    assert not data['gate'] and not data['selected'] and 'finish' not in data
    assert data['calls']==15840 and data['cpu']<75 and len(data['states'])==44
    assert H((o/'states.npz').read_bytes())==data['states_sha']
    files=np.load(o/'states.npz');assert len(files.files)==132
    approved={9:range(1,5),8:range(1,7),7:range(1,5),6:[1,2],5:[0,1],4:[1,2]}
    counts={9:2,8:2,7:2,6:2,5:3,4:4}
    meta={};refs={};margins=[]
    for q,ks in approved.items():
        a=atan((q-sqrt(q*q-4))/2)
        c=np.cos(a);s=np.sin(a);P=q*s
        assert abs(c*P-1)<1e-13
        meta[q]=dict(x=float(9*c+s),y=float(c+8*P),cuts={})
        for k in ks:
            ref=data['guide'][f'{q}_{k}']
            p=np.array([[(i-4)*c,(j*q+(i+k)%q-(8*q-1)/2)*s,a] for i in range(9) for j in range(8)])
            refs[q,k]=p
            assert max(abs(p[:,0]))<=4.49 and max(abs(p[:,1]))<=4.49
            assert (abs(abs(p[:,0])-4*c)<1e-10).sum()==16
            assert (abs(abs(p[:,1])-(8*q-1)*s/2)<1e-10).sum()==counts[q]
            assert abs(slab(p)[0].min())<1e-12
            assert np.max(abs(np.array(ref['box'])-[9*c+s,c+8*P]))<1e-12
            real=again(o,ref['verified'],p);margins.append(real)
            # Directly infer carried seams from inversion of the vertical rank.
            carried=(1+np.flatnonzero(np.diff(p[::8,1])<0)).tolist()
            assert carried==ref['seams'] and len(carried)==(2 if q==4 else 1)
            meta[q]['cuts'][k]=carried
            if q==9:
                band=c+s-2*c*s*(8.98/9)
                assert band<min(8*s,c) and np.min(np.diff(np.sort(p[:,1])))>band/8
                for j in range(8):
                    i=carried[0]*8+j
                    dx,dy=p[i,:2]-p[i-8,:2]
                    assert abs(dx*c+dy*s-(1-s/c))<1e-12 and abs(dx*(-s)+dy*c+1)<1e-12
                meta[q].update(band=float(band),eight_pitch=float(8*s),switched_deficit=float(s/c))
    assert len(data['guide'])==len(refs)==20
    results=[];npars=0
    for z in data['states']:
        q=z['q'];k=z['k'];seed=z['seed'];tag=z['tag'];mode=z['mode']
        ref=refs[q,k];a=ref[0,2]
        assert z['eval']==[120,240]
        start=ref.copy()
        if q<9:
            prev=f's{seed}_{mode if q<8 else "common"}_q{q+1}'
            old=next(t for t in data['states'] if t['tag']==prev)
            S=meta[q+1]['cuts'][old['k']]
            def rank(m):
                s=meta[q]['cuts'][m]
                d=len(s)+len(S)-2*sum(j in S for j in s)
                return (d if mode=='min' else -d,(m-seed)%q,m)
            assert k==sorted(approved[q],key=rank)[0] and abs(rank(k)[0])==z['seam_delta']
            start+=.75*(files[prev+'_released']-refs[q+1,old['k']])
        lo=[-4.49,-4.49,a-pi/4];hi=[4.49,4.49,a+pi/4]
        assert np.max(abs(np.clip(start,lo,hi)-files[tag+'_init']))<1e-12
        for label in ('init','anchored','released'):
            p=files[tag+'_'+label]
            assert np.isfinite(p).all() and (p>=np.array(lo)-1e-13).all() and (p<=np.array(hi)+1e-13).all()
            vertices=geometry(o,p,z[label])
            npars+=int('verified' in z[label])
        rows=audit_rails(p,vertices,seed,z['rails'])
        assert len(rows)==7 and z['switched']==sum(bool(a) for a in rows)
        err=[u['error'] for u in z['released']['worst']]
        assert not z['gate'] and min(err)>.00075
        if q==4:
            assert not rows[0]
            results.append(dict(seed=seed,arm=mode,worst=err,
                       absent=[r for r,g in enumerate(rows) if not g],clashes=z['released']['conflicts']))
    assert len(results)==8 and npars==4 and len(list(o.glob('*.csv')))==24
    assert all(results[i]['worst'][0]<results[i+1]['worst'][0] for i in range(0,8,2))
    ans=dict(guides=meta,reference_min_gap=min(margins),checked_csv=24,
             checked_states=132,all_pairs_per_check=2556,all_walls_per_check=288,
             stages=44,terminal=results,gate=False)
    (o/'audit.json').write_text(json.dumps(ans,indent=2)+'\n')
    print('All checks passed; 24 CSVs × three v20 routes, 132 states × 2556 pairs × 288 independent walls.',time.process_time())

if __name__=='__main__':main(Path(sys.argv[1]))
