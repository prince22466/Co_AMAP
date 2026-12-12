"""Proof checks only: fixed S13 n291 centered at W=17.591. No n292 poses or trial coordinates."""
import csv,hashlib,json,sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import mpmath as mp
iv=mp.iv;iv.dps=55
I=iv.mpf;W=I('17.591');S=10**10;E=17591*S//1000;half=I('.5')
def need(v,m):
    if not v:raise ValueError(m)
def lo(v):return I([min(x.a for x in v),min(x.b for x in v)])
def hi(v):return I([max(x.a for x in v),max(x.b for x in v)])
def source(f):
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    need(digest=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source hash')
    rows=[]
    with f.open()as fh:
        for r in csv.DictReader(fh):
            if r['n']=='291':rows.append(r)
            if len(rows)==291:break
    need([int(r['square_id'])for r in rows]==list(range(291)),'source incomplete')
    need(sum(Decimal(r['angle'])==0 for r in rows)==241,'non-axis inventory')
    z=[]
    for r in rows:
        t=I(r['angle']);z.append((int(r['square_id']),I(r['x']),I(r['y']),iv.cos(t),iv.sin(t)))
    h=[half*(abs(c)+abs(s))for _,x,y,c,s in z]
    l=[lo([a[k]-v for a,v in zip(z,h)])for k in (1,2)]
    u=[hi([a[k]+v for a,v in zip(z,h)])for k in (1,2)]
    for lhs,rhs in zip(l,u):need(I('17.5355339058')<rhs-lhs<I('17.5355339061'),'box width')
    off=[(W-b-a)*half for a,b in zip(l,u)]
    G=[(i,x+off[0],y+off[1],c,s)for (i,x,y,c,s),r in zip(z,rows) if Decimal(r['angle'])!=0]
    A=G[:25];B=G[25:];t=iv.sqrt(I(2))/2
    for i,(a,b) in enumerate(zip(A,B)):
        need(a[0]==40+i and b[0]==105+i and abs((b[1]-a[1])-9)<I('1e-10') and abs((b[2]-a[2])-9)<I('1e-10'),'twin displacement')
        ia,ja=divmod(i,5)
        need(abs(a[1]-A[0][1]-(ia-ja)*t)<I('1e-10') and abs(a[2]-A[0][2]-(ia+ja)*t)<I('1e-10'),'5-by-5 indexing')
        need(abs(a[3]-t)<I('1e-14') and abs(a[4]-t)<I('1e-14') and abs(b[3]-t)<I('1e-14') and abs(b[4]-t)<I('1e-14'),'diagonal bearing')
    # Original room/bank decomposition. Centers are strictly away from test boundaries.
    a=5+5/iv.sqrt(I(2));parts=[[],[],[],[]]
    for i,x,y,c,s in z:
        j=0 if x<a and y<a else 1 if x>9 and y>9 else 2 if x>y else 3
        parts[j].append(i)
    gidx={g[0] for g in G};inv=[[len(part),len(set(part)&gidx)] for part in parts]
    need(inv==[[65,25],[65,25],[81,0],[80,0]],'room/bank counts')
    return digest,G,inv
def depth(x,y,z):
    _,cx,cy,c,s=z;dx=x-cx;dy=y-cy
    return half-hi([abs(dx*c+dy*s),abs(-dx*s+dy*c)])
def actual_pins(G):
    p=I('.8');marked=[];ds=[]
    for i in range(17):
        for j in range(17):
            for z in G:
                x=p+i;y=p+j
                if abs(x-z[1])>1 or abs(y-z[2])>1:continue
                q=depth(x,y,z)
                if q.a>0:
                    marked.append([i,j,z[0]]);ds.append(q)
    need(len(marked)==48 and len({(i,j)for i,j,_ in marked})==48,'duplicate or missing actual pins')
    m=int((lo(ds).a*S).a)
    need(m>0,'pin margin')
    return dict(phase=['.8','.8'],pairwise_distinct_sites=len(marked),counts_by_panel=[sum(k<100 for i,j,k in marked),sum(k>=100 for i,j,k in marked)],
                minimum_world_material_depth_lower_1e10=m,occupied_marker_triples=marked)
def core(z,t,axis):
    lab,x,y,c,s=z;v=(x,y);k=1-axis;dt=t-v[axis];lo0=[I(0)];hi0=[W]
    for n in ((c,s),(-s,c)):
        a=n[k];b=n[axis]*dt;need(abs(a)>.6,'grain bearing')
        p=(-half-b)/a+v[k];q=(half-b)/a+v[k]
        lo0.append(lo([p,q]));hi0.append(hi([p,q]))
    a=hi(lo0);b=lo(hi0)
    if a.b>=b.a:return None
    l=int((a.b*S).b)+1;r=int((b.a*S).a)-1
    if r<=l:return None
    need(0<=l<r<=E,'bounds')
    # Independent convex certificate for the closed core at every phase in the neighborhood.
    for h in (I(l)/S,I(r)/S):
        for y0 in (t.a,t.b):
            X,Y=(h,y0)if axis==1 else(y0,h)
            need(depth(X,Y,z).a>0,'core not strictly inside square')
    return l,r,lab
def line(G,t,axis):
    cc=sorted(q for z in G if(q:=core(z,t,axis)) is not None)
    a=0;free=[]
    for b,c,_ in cc:
        if b>a:free.append([a,b])
        a=max(a,c)
    if a<E:free.append([a,E])
    sizes=[v-u for u,v in free]
    return dict(cores=len(cc),free_endpoints=free,slots=sum(w//S for w in sizes),largest_remainder=max(w%S for w in sizes))
def sections(G):
    p=(W-16)/2;e=I('0.00000001');band=I([p.a-e,p.b+e])
    need(W-17<band.a and band.b<1 and band.b-half<half and W-half-(band.a+16)<half,'wrong line count or edge reach')
    r={}
    for axis,ix in [('H',1),('V',0)]:
        rec=[line(G,band+i,ix)for i in range(17)]
        need(sum(q['slots']for q in rec)==241,'saturated section')
        maxr=max(q['largest_remainder']for i,q in enumerate(rec)if i!=8)
        need(rec[8]['free_endpoints']==[[0,E]] and rec[8]['cores']==0 and maxr<26*S//100,'guarded remainder')
        r[axis]=dict(phase='0.7955',phase_halfwidth='0.00000001',integer_slots=241,
                     noncentral_max_remainder_1e10=maxr,central_remainder_1e10=E%S,lines=rec)
    return r
def arithmetic():
    # The neighboring lines each support at most .260 of a single added chord,
    # central line .591. Both perpendicular directions use the same guard.
    h=F(591,1000);f=F(26,100);eps=F(1,10**8)
    need((1+f)**2<2,'nearest chord vs noncentral fraction')
    need((1+h/2)**2<2,'two chords vs central fraction')
    w0=2/(h+f)-1
    need(w0>F('1.35'),'angle implied by aggregate')
    # w<=sqrt2<1.415. derivative -1/2+fw<0 on whole range.
    need(F('1.415')**2>2 and F('1.415')*f<F('.5'),'decreasing offset expression')
    ub=1-w0/2+f*(w0*w0-1)/2
    need(ub<F('.433'),'secondary chord transverse-offset cutoff')
    d=F('.433');g=(1-h)/2
    need(F('.25')-d*d>F('.249')**2 and (d+eps)-F('.249')<g,'inscribed disk intersects forbidden central window')
    theta=I('.58')*iv.pi/180
    need(5*iv.sqrt(I(2))/(iv.sin(theta)+iv.cos(theta))>7,'near-diagonal solid-block parity extension')
    return dict(single_chord_central_max=str(h),chord_noncentral_max=str(f),angle_implied_cos_plus_sin_lower=str(w0),
                nearest_line_center_offset_upper=str(ub),forbidden_central_halfwidth=str(g),disk_chord_halfwidth_lower='.249',
                contradiction='.43300001-.249 < .2045',centered_source_total_with_50_grain_plus_one_free_tilted_max=291,
                ideal_solid_panels_any_placement_angle_perturbation_degrees='0.58',conditional_cap_with_two_ideal_5x5_panels_plus_only_uprights=291)
if __name__=='__main__':
    digest,G,inv=source(Path(sys.argv[1]))
    a=actual_pins(G);q=sections(G);print(json.dumps(dict(source_hash=digest,donor_count=291,target_poses_read=False,
        outer_box='17.591',source_room_or_bank_count_and_tilts=inv,actual_pins=a,sections=q,arithmetic=arithmetic()),indent=2))
