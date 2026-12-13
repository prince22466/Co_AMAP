"""Joint continuous origin strip and discrete monotone conversion fronts."""
from geom import *
import collections
G=2**22;Q=10**6;guard=64*G+8*Q
def rq(v,n):
    if isinstance(v,F):
        z=round(v*n);need(abs(v*n-z)<1,'rational rounding');return z
    z=round(float(v.mid)*n);need(abs(v*n-z)<1,'interval rounding');return z
def flo(v):
    x=math.floor(float(v.a)*Q)-1;need(I(x)<=Q*v,'floor value');return x
def cei(v):
    x=math.ceil(float(v.b)*Q)+1;need(I(x)>=Q*v,'ceil value');return x
def arrays(rr,arm):
    pts,terms=sites(arm);H=ivf(W/2);host=[(H+I(r['x']),H-I(r['y']),iv.cos(I(r['angle'])),-iv.sin(I(r['angle'])))for r in rr[45:]]
    p=np.array([[rq(x,G),rq(y,G)]for x,y,t in pts],dtype=np.int64);o=np.array([[rq(x,G),rq(y,G)]for x,y,a,b in host],dtype=np.int64)
    need(np.max(np.abs(p))<20*G and np.max(np.abs(o))<11*G,'geometry range')
    cv=[]
    for z in range(2):
        a,b=((I(1),I(0))if z==0 else(ivf(c),ivf(s)));ds=[]
        for _,_,u,v in host:
            ax=[(a,b),(-b,a),(u,v),(-v,u)];hs=[]
            for x,y in ax:
                hh=(abs(a*x+b*y)+abs(-b*x+a*y)+abs(u*x+v*y)+abs(-v*x+u*y))/2;hs.append([rq(x,Q),rq(y,Q),flo(hh)*G,cei(hh)*G])
            ds.append(hs)
        cv.append(ds)
    cv=np.array(cv,dtype=np.int64)
    dx=p[:,None,0]-o[None,:,0];dy=p[:,None,1]-o[None,:,1];si,oi=np.where((abs(dx)<2*G+5)&(abs(dy)<10*G+5));ii=np.array([t for x,y,t in pts],dtype=np.int64)[si];norm=cv[ii,oi];nx=norm[:,:,0];ny=norm[:,:,1];base=dx[si,oi,None]*nx+dy[si,oi,None]*ny
    need(np.max(np.abs(base))<2**62 and 100*Q*G<2**62,'overflow')
    wa=[]
    for x,y,z in pts:
        hh=h if z else F(1,2);vs=(hh-x,W-hh-x,hh-y,W-hh-y);wa.append([math.floor(v*G) if k%2==0 else math.ceil(v*G)for k,v in enumerate(vs)])
    gp=np.array([(j+32)*3+d for j,d,i,v in terms],dtype=np.int64);idx=np.array([v for j,d,i,v in terms],dtype=np.int64)
    return pts,terms,si,nx,ny,base,norm[:,:,2],norm[:,:,3],np.array(wa,dtype=np.int64),gp,idx
def run(src,arm):
    rr=source(src);pts,terms,si,nx,ny,base,hl,hr,wa,gp,idx=arrays(rr,arm);nxp=np.maximum(0,nx);nxm=np.minimum(0,nx);nyp=np.maximum(0,ny);nym=np.minimum(0,ny)
    def candidates(C,lower):
        a,b,d,e=C
        lo=base+a*nxp+b*nxm+d*nyp+e*nym;hi=base+b*nxp+a*nxm+e*nyp+d*nym
        if not lower:
            bad=((lo>-hl+guard)&(hi<hl-guard)).all(axis=1)
            ww=(b>=wa[:,0])&(a<=wa[:,1])&(e>=wa[:,2])&(d<=wa[:,3])
        else:
            need(a==b and d==e,'point evidence');bad=((lo<hr+guard)&(hi>-hr-guard)).all(axis=1)
            ww=(a>=wa[:,0]+2)&(a<=wa[:,1]-2)&(d>=wa[:,2]+2)&(d<=wa[:,3]-2)
        return ww&~(np.bincount(si[bad],minlength=len(pts))>0)
    def dp(flags,trace=False):
        gr=np.bincount(gp[flags[idx]],minlength=65*3).reshape((65,3))
        if arm!='mixed':return int(gr[:,0].sum()),[0]*65
        val=[0,0,0];parent=[]
        for row in gr:
            best=max(range(3),key=val.__getitem__);narrow=max(range(2),key=val.__getitem__);pa=[narrow,best,best];val=[val[p]+int(q)for p,q in zip(pa,row)];parent.append(pa)
        j=max(range(3),key=val.__getitem__);out=val[j];word=[]
        for pa in reversed(parent):word.append(j);j=pa[j]
        return out,word[::-1]
    # Begin with 16 one-by-one CLOSED phase slabs. No alternate angle, bank, mount or wider register.
    queue=collections.deque([((-G//2,G//2,i*G,(i+1)*G),0)for i in range(-8,8)]);hist={};best=-1;witness=None;dead=collections.Counter();pending=[];nnode=0;uppers=[];start=time.process_time();word0=None
    def point(a,d):
        nonlocal best,witness,word0
        flags=candidates((a,a,d,d),True);v,w=dp(flags,True)
        if v>best:
            chosen=[z for j,u,i,z in terms if w[j+32]==u and flags[z]]
            need(len(chosen)==len(set(chosen))==v,'term double count');best=v;word0=w;witness=dict(tx_tick=a,ty_tick=d,ids=chosen,front_delays=w if arm=='mixed'else None)
        return v
    # Matched literal wall-bank phase is predeclared as phase of the first actual edge site, for all arms.
    bx=F(rr[0]['x'])+W/2-pad/2;by=W/2-F(rr[0]['y'])-pad/2
    point(rq(bx,G),rq(by,G));bestfirst=best
    while queue and time.process_time()-start<113 and nnode<8192:
        C,k=queue.popleft();a,b,d,e=C;nnode+=1;avail=candidates(C,False);ub,_=dp(avail);hist.setdefault(k,collections.Counter())[ub]+=1
        if k==0:uppers.append(ub)
        lo=point((a+b)//2,(d+e)//2)
        if best>=46:break
        if ub<=45:dead[k]+=1;continue
        if b-a<=2 or e-d<=2:pending.append((C,k,ub));continue
        l=(a+b)//2;m=(d+e)//2
        for aa,bb in ((a,l),(l,b)):
            for dd,ee in ((d,m),(m,e)):queue.append(((aa,bb,dd,ee),k+1))
    # No point counts as physical until the exact merged output passes all transports.
    pending.extend((v,k,None)for v,k in queue)
    if not pending and best<46:need(sum(F(n,4**k)for k,n in dead.items())==16,'continuous area incomplete')
    a=F(witness['tx_tick'],G);d=F(witness['ty_tick'],G);add=[]
    for v in witness['ids']:
        x,y,z=pts[v];add.append(dict(x=format(float(x+a-W/2),'.17g'),y=format(float(W/2-y-d),'.17g'),angle=format(-math.atan2(float(s),float(c)),'.17g')if z else '0'))
    allrows=relabel(rr[45:]+add);result,txt=routes(allrows);(ROOT/(arm+'.csv')).write_text(txt)
    return dict(arm=arm,source_count=104,fixed=59,target=105,rational_unique_sites=len(pts),cross_pairs_considered=len(si),full_strip=['-1/2','1/2','-8','8'],nominal_site_guard='100000001/100000000',candidate_origin_scale=G,at_original_bank_phase_material=bestfirst,midpoint_or_wall_phase_largest_certified_material=best,full_literal_count=len(allrows),strongest_witness=witness,verified_witness=result,coarse_slab_upper=uppers,classified_cells=nnode,terminal_cells_by_depth=dict(dead),width_upper_histogram={str(k):dict(sorted(v.items()))for k,v in hist.items()},unresolved_cells=len(pending),excluded_46_over_continuous_strip=not pending and best<46,physical_105=(len(allrows)>=105))
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),indent=2))

