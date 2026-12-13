"""Static source selection, geometric tests and serialization. No solver."""
import csv,io,sys,json,math,hashlib
from pathlib import Path
from decimal import Decimal
from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components,breadth_first_order
from transfer_patch import verify,group
import pandas as pd
import mpmath as mp
S13="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
SHA="692a7fe1b7aac0f8faeac227da4dd71708ab87e9ceac4f508ee179d74265bc89"
L=Decimal("30.73814901119267909756887412846829306528052158085024")
N=915
T=1e-7
ETA=1e-9
D=.18
C=D-3e-8
PRACTICAL=Decimal("0.00001")
def sha(data):return hashlib.sha256(data).hexdigest()
def dump(t):return json.dumps(t,sort_keys=True,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())
def save(f,t): Path(f).write_text(dump(t)+'\n')
def half(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))
def fold(a):return (a+45.)%90.-45.
def walls(p):
    h=half(p[:,2])
    return np.column_stack([h-p[:,0],h+p[:,0],h-p[:,1],h+p[:,1]])
def axes(p,i,j):
    a=p[i,2]; b=p[j,2]
    all_a=np.column_stack([a,a+np.pi/2,b,b+np.pi/2])
    u=np.stack([np.cos(all_a),np.sin(all_a)],axis=2)
    d=np.einsum('ic,ikc->ik',p[j,:2]-p[i,:2],u)
    h=half(a[:,None]-all_a)+half(b[:,None]-all_a)
    g=abs(d)-h
    rows=np.arange(len(i)),g.argmax(axis=1)
    return u[rows]*np.where(d[rows]>=0,1,-1)[:,None],h[rows],g[rows],rows[1],g,u*np.where(d>=0,1,-1)[:,:,None]
def old_projection(p,i,j,u):
    x,y=u[:,0],u[:,1]
    def support(k):
        c,s=np.cos(p[k,2]),np.sin(p[k,2])
        return (abs(x*c+y*s)+abs(x*s-y*c))/2
    return np.einsum("ic,ic->i",p[j,:2]-p[i,:2],u)-support(i)-support(j)
def physical_owners(records):
    with mp.workdps(75):
        v=[[mp.mpf(row[q]) for q in ('x','y','angle')] for row in records]
        h=[(abs(mp.cos(t))+abs(mp.sin(t)))/2 for x,y,t in v]
        owners=[]; spans=[]
        for axis in (0,1):
            d=[]
            for sg in (-1,1):
                ends=[sg*r[axis]+a for r,a in zip(v,h)]
                z=max(ends)
                owners.append([i for i,y in enumerate(ends) if y==z])
                d.append(z)
            spans.append(mp.nstr(sum(d),60))
        return dict(extrema=owners,spans=spans)
def network(p,i,j,selection=None,allaxes=False):
    """Prune supports impossible to balance locally; no LP and no recovery."""
    v,h,g,ix,gs,allv=axes(p,i,j)
    mask=np.ones(N,dtype=bool) if selection is None else selection
    z=(g<=T)&mask[i]&mask[j]
    if allaxes:
        lab,l=np.where(z[:,None]&(gs>=-T))
        v=allv[lab,l]
    else:
        lab=np.where(z)[0]
        v=v[lab]
    e,w=np.where(((walls(p).max(0)-walls(p))<=T)&mask[:,None])
    a,b=np.r_[i[lab],N+w],np.r_[j[lab],e]
    v=np.concatenate([v,np.eye(2)[w//2]*np.where((w%2)[:,None],-1,1)])
    k=np.full(len(a),True);steps=0
    while True:
        orig=k.copy()
        p1,q1,nrm=a[k],b[k],v[k]
        rr=np.r_[p1,q1]
        labels=np.tile(np.where(k)[0],2)
        ang=np.r_[np.arctan2(-nrm[:,1],-nrm[:,0]),np.arctan2(nrm[:,1],nrm[:,0])]
        order=rr.argsort(kind='stable')
        offsets=np.r_[0,np.cumsum(np.bincount(rr,minlength=N+4))]
        for tile in np.where((offsets[1:N+1]-offsets[:N])>0)[0]:
            seq=order[offsets[tile]:offsets[tile+1]]
            if len(seq)==1:k[labels[seq]]=False; continue
            t=np.sort(ang[seq])
            if np.diff(t,append=t[0]+np.pi*2).max()>np.pi+1e-8:k[labels[seq]]=False
        steps+=1
        if not (orig!=k).any():break
    pathmask=np.zeros((len(i),2),dtype=bool)
    stats=[]
    for ax in (0,1):
        ind=np.where(k&(abs(v[:,ax])>1e-6))[0]
        sg=v[ind,ax]>0
        fi=np.where(sg,a[ind],b[ind]); fj=np.where(sg,b[ind],a[ind])
        gr=coo_matrix((np.ones(len(fi)),(fi,fj)),shape=(N+4,N+4)).tocsr()
        ux,pr=breadth_first_order(gr,N+2*ax)
        vx,po=breadth_first_order(gr.T,N+1+2*ax)
        ids=[int(x)for x in sorted(set(ux)&set(vx))if x<N]
        hits=ind[np.isin(fi,ux)&np.isin(fj,vx)&(ind<len(lab))]
        pathmask[lab[hits],ax]=True
        stats.append(dict(through_tiles=len(ids),through_pairs=int(pathmask[:,ax].sum())))
    return pathmask,dict(total=len(a),after=int(k.sum()),steps=steps,paths=stats)
class Source:
    def __init__(self,file):
        path=Path(file)
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==S13
        self.raw=group(path,N);assert sha(self.raw)==SHA
        self.rows=list(csv.DictReader(io.StringIO(self.raw.decode())))
        assert len(self.rows)==N and all(int(r['n'])==N and int(r['square_id'])==k for k,r in enumerate(self.rows))
        p=np.array([[float(r[key])for key in ('x','y','angle')] for r in self.rows])
        e=walls(p).max(0)
        self.mid=(e[1::2]-e[::2])/2
        self.abs_p=p.copy()
        p[:,:2]-=self.mid
        self.p=p
        i,j=np.triu_indices(N,1)
        d=np.linalg.norm(p[i,:2]-p[j,:2],axis=1)
        near=d<=1.93
        self.i=i=i[near];self.j=j=j[near]
        assert math.sqrt(2)*(1+2*D)<1.93
        # Select using literal world coordinates before the common recentering.
        self.u,_,self.gap,self.owner,_,_=axes(self.abs_p,i,j)
        f=fold(np.rad2deg(p[:,2]))
        ok=(f>=-21.8)&(f<=-20.6)
        pair=(self.gap<=T)&ok[i]&ok[j]&(abs(fold(f[i]-f[j]))<=.25)
        n,lab=connected_components(coo_matrix((np.ones(sum(pair)),(i[pair],j[pair])),shape=(N,N)),directed=False)
        self.m=m=lab==lab[18]
        self.ids=np.where(m)[0]
        y=p[m,1]; self.stripe=(y-y.mean())/y.std()
        assert len(y)==34 and abs(self.stripe).max()*.009<.016
        self.incident=m[i]|m[j]
        pm,self.net=network(self.abs_p,i,j)
        self.eligible=pm&self.incident[:,None]&(abs(self.u)>math.sqrt(.5))
        self.info=dict(n=N,source_group=SHA,source=S13,literal_support=physical_owners(self.rows),cutoff_pairs=len(i),
             strip=self.ids,y_sd=y.std(),max_abs_g=abs(self.stripe).max(),
             angles=[min(f[m]),max(f[m])],connected_links=sum(pair&m[i]),internal=sum(m[i]&m[j]&(self.gap<=T)),
             boundary=sum((m[i]^m[j])&(self.gap<=T)),through=self.net,eligible=self.eligible.sum(0))
    def metadata(self):
        for name,allaxes,mask in [('without_strip',False,~self.m),('all_axes',True,None),('all_axes_without_strip',True,~self.m)]:
            self.info[name]=network(self.abs_p,self.i,self.j,mask,allaxes)[1]
        self.info['raw_v20']=verify(self.raw,N)
        assert all(Decimal(self.info['raw_v20'][key]['side'])==L for key in ['decimal','round_trip'])
        return self.info
    def planned(self,name):
        a=self.p.copy()
        if name not in ('zero','guard'):
            kind,level,sgn=name.split('_')
            mag={'small':.001,'large':.009}[level]*{'plus':1,'minus':-1}[sgn]
            a[self.m,2]+=mag*(self.stripe if kind=='gradient' else 1)
            assert abs(a[:,2]-self.p[:,2]).max()<=.016
            assert abs(np.linalg.norm(a[:,2]-self.p[:,2])-abs(mag)*math.sqrt(34))<1e-12
        return a
    def encode(self,p):
        st=io.StringIO(); w=csv.writer(st,lineterminator='\n'); w.writerow(['id','n','square_id','x','y','angle'])
        for k,r in enumerate(self.rows):
            ang=r['angle'] if p[k,2]==self.p[k,2] else format(p[k,2],'.17g')
            w.writerow([r['id'],N,k,format((1+ETA)*p[k,0],'.17g'),format((1+ETA)*p[k,1],'.17g'),ang])
        return st.getvalue().encode()
def parsed(raw):
    rows=list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(rows)==N and all(int(r['square_id'])==k for k,r in enumerate(rows))
    return {'decimal':np.array([[float(r[z])for z in ('x','y','angle')]for r in rows]),
       **{k:pd.read_csv(io.BytesIO(raw),float_precision=None if k=='default' else k)[['x','y','angle']].values for k in ('round_trip','default')}}
def hard_check(p,base,expected,W):
    """Far pairs use circumscribed-circle separation, rest full SAT."""
    i,j=np.triu_indices(N,1)
    r2=((p[i,:2]-p[j,:2])**2).sum(1)
    close=r2<=1.43**2
    gap=axes(p,i[close],j[close])[2]
    wall=W/2-walls(p)
    worst_delta=abs(p[:,:2]-base.p[:,:2]).max()
    err=abs(expected[:,2]-p[:,2]).max()
    yaw=abs(base.p[:,2]-p[:,2]).max()
    good=(len(p)==N and min(gap)>1e-12 and wall.min()>1e-12 and worst_delta<=D and err<1e-13 and yaw<=.016)
    return dict(pass_all=bool(good),pair_count=len(i),true_sat=len(gap),far_circle=int((~close).sum()),
            nearest_gap=min(gap),wall_margin=wall.min(),center_trust=worst_delta,angle_trust=yaw,yaw_error=err)
def profile(base,p):
    i,j=base.i,base.j
    e=base.eligible
    u,_,g,pk,_,_=axes(p,i,j)
    pg=old_projection(p,i,j,base.u)
    after,net=network(p,i,j)
    levels=[]
    for ax in (0,1):
        eligible=e[:,ax]
        broken=eligible&(pg<=-1e-6)
        retained=eligible&after[:,ax]&(g<=T)
        ix=np.where(eligible)[0]
        row=ix[pg[ix].argmin()]
        levels.append(dict(total=len(ix),physical_loss_count=int(broken.sum()),worst_old_gap=pg[row],
                 worst_pair=[i[row],j[row]],new_gap_at_worst=g[row],
                 still_through_contact=int(retained.sum()),relocked=int(sum(retained&broken))))
    return dict(net=net,axis=levels,owners=walls(p).argmax(0),extents=walls(p).max(0)[::2]+walls(p).max(0)[1::2])
def inspect(raw,base,name,W):
    v=verify(raw,N)
    p=parsed(raw)
    hard={k:hard_check(q,base,base.planned(name),W*(1+ETA))for k,q in p.items()}
    ok=all(v[k]['reason']=='ok' and hard[k]['pass_all'] for k in v)
    width=max(Decimal(v[k]['side'])for k in v) if ok else None
    return dict(v20=v,physical=hard,valid=ok,side=None if width is None else str(width),
        gain=None if width is None else str(L-width),strict=bool(ok and width<L),practical=bool(ok and width<=L-PRACTICAL),
        sha=sha(raw),profile=profile(base,p['decimal']),box=W*(1+ETA))
