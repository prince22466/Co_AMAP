"""One-numbered-core ablation. Break just one solid 2-by-2 by sliding one rigid two-tile row left."""
import experiment as e
import numpy as np,itertools,sys,json
from pathlib import Path
INDEX=-1;ROW=1;SLIP=0.
def state(mod):
 m=len(mod);gid=np.repeat(np.arange(m),5);q=np.tile([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5],[1.5,0.]],(m,1))*e.PITCH
 loc=np.tile(np.arange(5),m);sel=(gid==INDEX)&(loc<4)&(np.sign(q[:,1])==ROW);q[sel,0]-=SLIP
 a=mod[gid,2];ex=np.c_[np.cos(a),np.sin(a)];ey=np.c_[-np.sin(a),np.cos(a)]
 v=q[:,0,None]*ex+q[:,1,None]*ey;s=np.zeros_like(ey);s[4::5]=ey[4::5]
 d=v+s*mod[gid,3,None]
 return mod[gid,:2]+d,gid,a,v,s,np.c_[-d[:,1],d[:,0]]
e.state=state
def gate():
 global INDEX,ROW,SLIP
 INDEX=0;ROW=1;SLIP=.28
 m=np.array([[1.5,1.5,.22,.21]]);p,g,a,_,_,_=state(m);v=e.checks(np.c_[p,a]);assert all(b['side'] and b['reason']=='ok' for b in v.values());return v
def run():
 global INDEX,ROW,SLIP
 g=gate();r0=json.load(open('trial_7_18.json'));m=np.asarray(r0['final_modules'])
 # Choose which single core to break using initial global SAT/wall strain at an exploratory slip, not outcomes.
 rankings=[]
 L=5.98;SLIP=.20
 for ix,r in itertools.product(range(6),[-1,1]):
    INDEX,ROW=ix,r;p,grp,a,_,_,_=state(m);i,j=np.triu_indices(30,1);u=grp[i]!=grp[j];i,j=i[u],j[u]
    th=np.c_[a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2];d=p[j]-p[i];gap=(abs(d[:,0,None]*np.cos(th)+d[:,1,None]*np.sin(th))-.5-e.half(a[i,None]-a[j,None])).max(1)
    w=np.maximum(e.half(a[:,None])-np.minimum(p,L-p),0);loss=np.maximum(-gap,0)@np.maximum(-gap,0)+np.sum(w*w)
    rankings.append((float(loss),ix,r))
 # One specific broken body throughout, with both choices of which of its two rows slides.
 _,chosen,_=min(rankings)
 out={'gate':g,'base':'trial_7_18','selected_core':chosen,'rank_at_slip_0.2':sorted(rankings),'rows':[]}
 for row,slip in itertools.product((-1,1),(.08,.25,.50)):
    INDEX,ROW,SLIP=chosen,row,slip;orig=m.copy();orig[:,2]+=np.deg2rad(3.)*np.where(np.arange(6)%2,1,-1)
    mid,l1=e.soft(orig,6.005,155);fin,l2=e.soft(mid,L,240);o,w=e.hard(fin);rec=dict(row=row,slip=slip,soft=l2,hard=o)
    if w is not None:
        rec['v20']=e.checks(w)
        if all(z['side'] and float(z['side'])<6. for z in rec['v20'].values()):
            np.savetxt(f'candidate_broken_{row}_{slip}.csv',w,delimiter=',',fmt='%.16g');print('OFFER',row,slip,rec['v20'],flush=True)
    out['rows'].append(rec);print(row,slip,o.get('raw_side'),flush=True)
 Path('broken_result.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
