"""Full-size collective fault slip: interval-SAT along each translation segment."""
from pathlib import Path
from decimal import Decimal
import sys, json, math, hashlib, gzip
import numpy as np
from choose import align
from transfer import read, length
from transfer_patch import serialize, verify, group
from precision import polish
from refit import refit
from scipy.spatial import cKDTree
from cavity import half

PAD=2e-8
class Cross:
    def __init__(self,p,m):
        self.p=p;self.m=m
        i,j=(np.flatnonzero(m),np.flatnonzero(~m))
        self.i,self.j=np.repeat(i,len(j)),np.tile(j,len(i))
        a=p[self.i,2];b=p[self.j,2]
        T=np.stack((a,a+np.pi/2,b,b+np.pi/2),axis=1)
        self.U=np.stack((np.cos(T),np.sin(T)),axis=2)
        self.H=half(a[:,None]-T)+half(b[:,None]-T)
        self.d0=np.einsum('ic,ikc->ik',p[self.i,:2]-p[self.j,:2],self.U)
    def stop(self,start,vel):
        """First potential collision (0..1) for the segment with 2e-9 padding."""
        d=self.d0+self.U@start; v=self.U@vel; H=self.H+2e-9
        moving=abs(v)>1e-12
        w=np.where(moving,v,1.)
        s=(-H-d)/w;t=(H-d)/w
        lo=np.where(moving,np.minimum(s,t),-np.inf).max(axis=1)
        hi=np.where(moving,np.maximum(s,t),np.inf).min(axis=1)
        hit=(np.maximum(0.,lo)<np.minimum(1.,hi))&np.all(moving|(abs(d)<H),axis=1)
        if not hit.any():return 1.
        return max(0.,float(lo[hit].min())-PAD/max(1e-20,np.linalg.norm(vel)))
    def clearance(self,off):
        return (abs(self.d0+self.U@off)-self.H).max(axis=1)
    def contacts(self,off):
        return set(np.flatnonzero(self.clearance(off)<1e-4).tolist())
    def move(self,off):
        q=self.p.copy();q[self.m,:2]+=off;return q
    def open(self,normal):
        ang=np.arctan2(normal[1],normal[0]);he=half(self.p[:,2]-ang);coord=self.p[:,:2]@normal
        mag=max(0.,(coord[~self.m]+he[~self.m]).max()-(coord[self.m]-he[self.m]).min())+.025
        u=normal*mag
        return u if self.stop(np.zeros(2),u)==1 else None
    def exchange(self,normal,opened,slip):
        tangent=np.array([-normal[1],normal[0]])
        v=tangent*slip
        if self.stop(opened,v)<1:return None
        new=opened+v
        back=-normal*(np.linalg.norm(opened)+2.5)
        t=self.stop(new,back); off=new+t*back
        if self.clearance(off).min() < -1e-10:return None
        pt=self.move(off);old=self.contacts(np.zeros(2));after=self.contacts(off)
        return pt,dict(slip=float(slip),opened=opened.tolist(),offset=off.tolist(),normal_return=float(-back@normal*t),new_contact_pairs=len(after-old),lost_contact_pairs=len(old-after),max_expanded_side=max(length(self.p),length(self.move(opened)),length(self.move(new)),length(pt)),min_endpoint_pair_clearance=float(self.clearance(off).min()))
def refit_free(q):
    """Match both arms: free ALL centers at original bearings; each LP move is a legal segment."""
    for k in range(3):
        q=align(q);q[:,:2]+=2e-6
        res=refit(q,length(q)+.02,1.35,clearance=1e-7)
        if res is None: return None
        q=res[1]
    return q
def expand(p):
    p=align(p);p[:,:2]*=1+1e-6;return p
def control(a,b=None,slide=1):
    """Reverse a legal slide assembled from a serrated polyomino frontier."""
    n=len(a)
    if b is None:b=[n-x for x in a]
    p=[];mask=[]
    for x,k in enumerate(a):
        for y in range(k):
            p.append((x+.5,y+.5,0.));mask.append(False)
        for y in range(k,k+b[x]):
            p.append((x+.5+slide,y+.5+max(a)-min(a),0.));mask.append(True)
    return expand(np.array(p)),np.array(mask),np.array([0.,1.])
def paths(p,m,v,slips):
    c=Cross(p,m);up=c.open(v)
    if up is None:return [],'blocked_opening'
    out=[]
    for s in slips:
        trial=c.exchange(v,up,s)
        if trial is None:continue
        point,rec=trial
        q=refit_free(point)
        if q is None:continue
        rec['final_side_numeric']=length(q)
        out.append((q,rec))
    return out,'completed'
def control_main():
    # Fixed positive fixture selected from synthetic serrated outlines before the
    # S13 transfer. No planted coordinates are used to choose real cuts/slips.
    profile=[1,1,2]
    slide=-1
    p,m,v=control(profile,slide=slide)
    results,status=paths(p,m,v,[0,slide])
    assert status=='completed' and len(results)==2
    assert length(results[0][0])-length(results[1][0])>.75
    assert results[1][1]['new_contact_pairs']>0
    return p,m,v,profile,slide,results
def cutlist(p):
    for deg in [0,45,90,135]:
        v=np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])
        pp=p[:,:2]@v;u=np.unique(np.round(pp,4))
        for t in (u[1:]+u[:-1])/2:
            m=pp>t
            if min(m.sum(),len(m)-m.sum())<8:continue
            yield deg,float(t),m,v
def chk(q):return verify(serialize(q),len(q))
def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    p,m,v,a,s,r=control_main()
    ctr={'n':len(p),'height_profile':a,'initial_lateral_offset':s,'source':chk(p),'no_slip':dict(**r[0][1],v20=chk(r[0][0])),'one_step_exchange':dict(**r[1][1],v20=chk(r[1][0]))}
    print('control',ctr,flush=True)
    for k,q in [('start',p),('no_slip',r[0][0]),('exchange',r[1][0])]:
        (out/f'control_{k}.csv').write_bytes(serialize(q))
    (out/'control.json').write_text(json.dumps(ctr,indent=2))
    n=51;data=read(src,[n])[n];p=expand(data)
    ck=verify(group(src,n),n)
    print('n51 source',ck,flush=True)
    log=[];winner={};total=0
    for k,(deg,t,m,v) in enumerate(cutlist(p)):
        trials,status=paths(p,m,v,[0,1,-1,.5,-.5,math.sqrt(2),-math.sqrt(2)])
        x={'deg':deg,'cut':t,'moving':int(m.sum()),'status':status,'trials':[]}
        original_cross=Cross(p,m).contacts(np.zeros(2))
        matched_cross=None
        for q,rec in trials:
            key='no_slip' if rec['slip']==0 else 'exchange'
            final_cross=Cross(q,m).contacts(np.zeros(2))
            if key=='no_slip':matched_cross=final_cross
            after=Cross(p,m).contacts(np.asarray(rec['offset']))
            rec['persistent_new_pair_vs_source_and_no_slip']=len((after-original_cross)&(final_cross-(matched_cross or set())))
            cats=[key]
            if key=='exchange' and rec['new_contact_pairs']:
                cats.append('exchange_new_blocker')
                if rec['persistent_new_pair_vs_source_and_no_slip']:cats.append('exchange_persistent_new_blocker')
            # Replay the exact bytes for each full-count outcome, not only
            # the raw ranking winner. Precision-polish EVERY near-incumbent
            # outcome, where finite-clearance reporting could hide a score change.
            candidates=[q]
            if length(q)<float(ck['decimal']['side'])+2e-6:
                candidates.extend(polish(q,h)[0] for h in [1e-10,1e-12])
            ok=[]
            for cand in candidates:
                if cand is None:continue
                bb=serialize(cand);vv=verify(bb,n)
                if all(z['reason']=='ok' for z in vv.values()):
                    ok.append((max(Decimal(z['side']) for z in vv.values()),bb,vv))
            rec['precision_refit_attempted']=len(candidates)>1
            if not ok:rec['metric_status']='rejected';x['trials'].append(rec);continue
            val,bb,vv=min(ok,key=lambda e:e[0]); rec.update(metric_status='three_route_ok',
                measured_side=str(val),bytes_sha256=hashlib.sha256(bb).hexdigest(),
                strict_gain=all(Decimal(z['side'])<Decimal(ck[route]['side']) for route,z in vv.items()))
            for arm in cats:
                if arm not in winner or val<winner[arm][0]:
                    winner[arm]=val,bb,vv,{'deg':deg,'cut':t,'moving_ids':np.flatnonzero(m).tolist(),**rec}
            x['trials'].append(rec)
        total+=len(trials);log.append(x)
        if k%10==0:print(k,total,dict((k,round(v[0],8)) for k,v in winner.items()),flush=True)
    by={}
    for key,(val,bb,vv,rec) in winner.items():
        (out/f'n51_{key}.csv').write_bytes(bb)
        by[key]=dict(winner_path=rec,v20=vv,delta={k:str(Decimal(x['side'])-Decimal(ck[k]['side'])) for k,x in vv.items()},sha256=hashlib.sha256(bb).hexdigest())
    (out/'runs.json.gz').write_bytes(gzip.compress(json.dumps(log).encode(),mtime=0))
    result=dict(source=ck,screened_cuts=len(log),completed_cuts=sum(x['status']=='completed' for x in log),tested=total,results=by,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(result,indent=2));print('DONE',result,flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
