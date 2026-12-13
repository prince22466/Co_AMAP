"""Finite two-entrant preflight; checks the same two centers throughout, not a pose search."""
import csv,hashlib,json,sys
from decimal import Decimal
from pathlib import Path
import mpmath as mp
iv=mp.iv;iv.dps=55
I=iv.mpf;W=I('17.585');half=I('.5');S=10**10;E=17585*S//1000
def req(v,m):
    if not v:raise ValueError(m)
def lo(v):return I([min(x.a for x in v),min(x.b for x in v)])
def hi(v):return I([max(x.a for x in v),max(x.b for x in v)])
def lower(v):return int((v.a*S).a)-(1 if v.a<0 else 0)
def upper(v):return int((v.b*S).b)+(1 if v.b>=0 else 0)
def source(f):
    digest=hashlib.sha256(f.read_bytes()).hexdigest();req(digest=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source')
    rows=[]
    with f.open()as fh:
        for r in csv.DictReader(fh):
            if r['n']=='291':rows.append(r)
            if len(rows)==291:break
    req([int(r['square_id'])for r in rows]==list(range(291)),'source incomplete')
    z=[]
    for r in rows:
        t=I(r['angle']);z.append((int(r['square_id']),I(r['x']),I(r['y']),iv.cos(t),iv.sin(t),half))
    h=[b*(abs(c)+abs(s))for _,x,y,c,s,b in z]
    l=[lo([a[k]-v for a,v in zip(z,h)])for k in (1,2)];u=[hi([a[k]+v for a,v in zip(z,h)])for k in (1,2)]
    off=[(W-a-b)*half for a,b in zip(l,u)]
    a=[];g=[]
    for (i,x,y,c,s,k),r in zip(z,rows):
        (g if Decimal(r['angle']) else a).append((i,x+off[0],y+off[1],c,s,k))
    req(len(g)==50 and len(a)==241,'inventory');return digest,g,a
def axes(z):return [(z[3],z[4]),(-z[4],z[3])]
def radius(z,a,b):return z[5]*(abs(a*z[3]+b*z[4])+abs(-a*z[4]+b*z[3]))
def gap(z,v):
    dx=z[1]-v[1];dy=z[2]-v[2]
    return hi([abs(a*dx+b*dy)-radius(z,a,b)-radius(v,a,b) for a,b in axes(z)+axes(v)])
def depth(z,x,y):
    dx=x-z[1];dy=y-z[2];return z[5]-hi([abs(a*dx+b*dy)for a,b in axes(z)])
def chord(z,t,axis,shrink):
    lab,x,y,c,s,k=z;v=(x,y);dr=t-v[axis];ax=1-axis;ll=[I(0)];rr=[W]
    for n in axes(z):
        a,b=n[ax],n[axis]*dr
        if a.a==0 and a.b==0:
            if abs(b).a>k.b:return None
            if shrink and abs(b).b>=k.a:return None
            continue
        req(abs(a).a>0,'straddling zero')
        p=(-k-b)/a+v[ax];q=(k-b)/a+v[ax];ll.append(lo([p,q]));rr.append(hi([p,q]))
    a=hi(ll);b=lo(rr)
    if shrink:
        if a.b>=b.a:return None
        left=upper(a);right=lower(b)-1
    else:
        if a.a>b.b:return None
        left=max(0,lower(a)-1);right=min(E,upper(b))
    if left>=right:return None
    if shrink:
        for h in (I(left)/S,I(right)/S):
            for r in (t.a,t.b):
                X,Y=(h,r)if axis==1 else(r,h)
                req(depth(z,X,Y).a>0,'invalid inward core')
    return left,right
def scan(Z,p,ix,both):
    ep=I('.00000001');p=I(p);band=I([p.a-ep,p.b+ep]);req(band.a>W-17 and band.b<1,'wrong line count')
    result={}
    for shrink in ([True,False] if both else [True]):
        per=[]
        for j in range(17):
            U=sorted(q for z in Z if(q:=chord(z,band+j,ix,shrink))is not None)
            f=[];at=0
            for b,c in U:
                if b>at:f.append((at,b))
                at=max(at,c)
            if E>at:f.append((at,E))
            per.append(sum((b-a)//S for a,b in f))
        result['upper'if shrink else'lower']=[sum(per),per]
    return result
def run(f):
    digest,G,U=source(f);t=iv.sqrt(I(2))/2
    P=[(400+i,W/2+d,W/2+d,t,t,half)for i,d in enumerate((I('-.36'),I('.36')))]
    gg=lo([gap(z,q)for z in P for q in G]);pg=gap(*P)
    wg=lo([v for z in P for p in (z[1],z[2])for v in (p-z[5]*(z[3]+z[4]),W-p-z[5]*(z[3]+z[4]))])
    req(gg.a>0 and pg.a>0 and wg.a>0,'not a joint true pair')
    hit={};rest=[];sep=[]
    for u in U:
        gs=[gap(u,z)for z in P];req(all(g.b<0 or g.a>0 for g in gs),'ambiguous source intersection')
        if any(g.b<0 for g in gs):hit[u[0]]=[i for i,g in enumerate(gs) if g.b<0]
        else:rest.append(u);sep.extend(gs)
    req(set(hit)=={30,65,137,138,147,282,290}and len(rest)==234,'blockers')
    R={}
    for ix,key in [(1,'H'),(0,'V')]:
        R[key]={}
        for phase in ('.7925','.600','.730'):
            A=scan(G,phase,ix,True);B=scan(G+P,phase,ix,True);D=scan(G+P+rest,phase,ix,False)
            R[key][phase]=dict(grain_only=A,grain_and_pair=B,grain_pair_and_234_unchanged_upright=D)
            req(A['upper'][0]==A['lower'][0]==241,'baseline')
            expect=238 if phase=='.600' else 240
            req(B['upper'][0]==B['lower'][0]==expect,'pair scan')
            req(D['upper'][0]=={'.7925':4,'.600':3,'.730':2}[phase],'replacement count')
    return dict(source_hash=digest,positions='two exact 45-degree units at W/2 plus (-.36,-.36), (+.36,+.36), W=17.585',precision=55,
        pair_min_grain_gap_lower_1e10=lower(gg),pair_mutual_gap_lower_1e10=lower(pg),pair_min_wall_gap_lower_1e10=lower(wg),
        actual_upright_blockers=hit,kept_upright=234,min_pair_gap_to_kept_uprights_lower_1e10=lower(lo(sep)),
        section_comparison=R,whole_layout_cap_with_fixed_grain_and_this_pair=50+2+238,
        six_axis_replacements_needed_if_234_stay=6,maximum_new_if_234_stay=2,
        phase_bands_halfwidth='1e-8',section_lengths_units_per_world_unit=S,no_joint_upright_solve=True)
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),indent=2))
