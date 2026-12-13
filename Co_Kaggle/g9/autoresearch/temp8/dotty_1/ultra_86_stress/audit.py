"""Directed interval audit of archived stress weights; no optimization."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import mpmath as mp
from ..ultra_58_crossweave.receipt import audit as v20_audit

mp.mp.dps=55
I=mp.iv
I.dps=47
def J(x):return I.mpf(str(x))
def lo(x):return mp.mp.make_mpf(x._mpi_[0])
def hi(x):return mp.mp.make_mpf(x._mpi_[1])
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm(a):return I.sqrt(dot(a,a))
def vec(a):return [I.cos(a),I.sin(a)]
def sub(a,b):return [x-y for x,y in zip(a,b)]
def sp(angle,sc=1,st=1):
    c,s=vec(angle)
    return (1+sc*c+st*s)/2,(-sc*s+st*c)/2

def certificate(dat,roots,groups,theta0,L):
    n=len(roots);mode=dat['mode'];th=I.pi*J(dat['theta_deg'])/180
    e=J(dat['tangential_radius']);r=dat['forced_displacement_radius'];forced=r is not None
    if forced:assert str(r)==str(dat['tangential_radius'])
    if mode=='fixed':key=[-1]*n;k=0
    elif mode=='cohort':key=[g-1 for g in groups];k=3
    else:
        ids=[i for i in range(n) if groups[i]]
        key=[ids.index(z) if z in ids else -1 for z in range(n)];k=len(ids)
    w=2*n
    residual=[J(1 if i==w else 0) for i in range(w+1+k)]
    H=J(0);count={};edges=set();margins=[];walls=[]
    def radius(i):return th if key[i]>=0 else J(0)
    def delta(i,j):return radius(i)+radius(j) if key[i]!=key[j] else J(0)
    for row,wt in dat['stress']:
        wt=J(wt);assert lo(wt)>0
        typ=row[0];count[typ]=count.get(typ,0)+1;zvec={}
        def add(i,v):zvec[i]=zvec.get(i,J(0))+v
        if typ=='wall':
            i,a,s=row[1:4];assert a in (0,1) and s in (-1,1)
            h,ds=sp(theta0[i]);h-=J('.5')
            add(2*i+a,s)
            if s<0:add(w,1)
            if key[i]>=0:
                add(w+1+key[i],-ds);h-=I.sqrt(2)*th*th/4
            walls.append((i,a,s))
        else:
            i,j,z,q,sg,sc,st=row[1:8]
            assert i<j and z in (i,j) and q in (0,1) and sg in (-1,1)
            v=i+j-z;edges.add((i,j));d=sub(roots[j],roots[i]);nn=[x*sg for x in vec(theta0[z]+q*I.pi/2)]
            b=dot([-nn[1],nn[0]],d);dsz=radius(z)
            for a,x in enumerate(nn):
                add(2*i+a,-x);add(2*j+a,x)
            if forced:
                same=groups[i]==groups[j]
                assert not same or z==i
                assert lo(dot(nn,d)-e-norm(d)*dsz)>0
                for a,p in itertools.product(([i] if same else [i,j]),range(2)):
                    if (a,p)==(z,q):continue
                    o=i+j-a;psi=theta0[a]+p*I.pi/2
                    ca,sa=vec(theta0[o]-psi);sc0=1 if lo(ca)>=0 else -1;ss0=1 if lo(sa)>=0 else -1
                    h0,dh=sp(theta0[o]-psi,sc0,ss0);ta=vec(psi)
                    proj=abs(dot(ta,d))+e+abs(dot([-ta[1],ta[0]],d))*I.sin(radius(a))
                    dt=delta(a,o)
                    fail=-min(hi(proj-1),hi(proj-h0+abs(dh)*dt+I.sqrt(2)*dt*dt/4))
                    assert fail>0,(i,j,z,q,a,p,str(fail))
                    margins.append((fail,(i,j,a,p)))
                if same and groups[i]>0 and mode=='independent':assert typ=='mid'
            assert lo(1-(abs(b)+e)*I.sin(dsz))>0
            if typ=='mid':
                assert mode=='independent' and groups[i]==groups[j]>0 and sc in (-1,1)
                limit=I.cos(th)-I.sin(th)-abs(b)-e-norm(d)*th-J('2e-8')
                assert lo(limit)>0
                c=limit*(I.sin(th)/th if dat['theta_deg'] else J(1))/2
                h=1-e*th-abs(b)*th**3/6
                add(w+1+key[z],b/2+sc*c);add(w+1+key[v],b/2-sc*c)
            else:
                assert typ=='edge' and sc in (-1,1) and st in (-1,1)
                f,fp=sp(theta0[v]-theta0[z]-q*I.pi/2,sc,st)
                dt=delta(v,z)
                h=f-I.sqrt(2)*dt*dt/4-e*dsz-abs(b)*dsz**3/6
                if key[z]>=0:add(w+1+key[z],b+fp)
                if key[v]>=0:add(w+1+key[v],-fp)
        H+=wt*h
        for i,x in zvec.items():residual[i]-=wt*x
    cert=(H-th*sum(abs(x) for x in residual[w+1:]))/(1+sum(abs(x) for x in residual[:w+1]))-J('2e-8')
    assert abs(lo(cert)-mp.mpf(str(dat['bound'])))<3e-9,(cert,dat['bound'])
    labels=sorted(set(x for pair in edges for x in pair)|{z[0] for z in walls})
    assert labels==dat['stress_labels']
    assert bool(lo(cert)>hi(L))==dat['target_excluded_by_this_bound']
    M=min(margins) if margins else None
    return dict(bound_lower=mp.nstr(lo(cert),30),positive_rows=count,pair_interfaces=len(edges),wall_faces=len(walls),
                wall_axis_hist={a:sum(t[1]==a for t in walls) for a in range(2)},labels=labels,tilted_labels=[i for i in labels if groups[i]],
                alternate_faces_proved=len(margins),weakest_alt_guard=mp.nstr(M[0],26) if M else None,
                weakest_alt=list(M[1]) if M else None,cut_gap=mp.nstr(lo(cert)-hi(L),27),
                max_dual_residual=mp.nstr(max(hi(abs(x)) for x in residual),25),
                selected_edges=sorted(edges))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    p=d/'stress.json';C=json.loads(p.read_bytes());sb=Path('submission_13.csv');nb=Path('autoresearch/common/official_v20.ipynb')
    assert C['baseline_sha']==sha(sb)=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
    assert C['v20']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    ctrl=C['control'];cp=d/ctrl['file'];assert sha(cp)==ctrl['file_sha']
    va=v20_audit(cp,ctrl['bound']);assert json.loads(json.dumps(va))['routes']==ctrl['routes']
    x=sorted((r for r in csv.DictReader(open(sb)) if r['n']=='86'),key=lambda y:int(y['square_id']))
    assert [int(r['square_id']) for r in x]==list(range(86))
    root=[[J(r['x']),J(r['y'])] for r in x]
    a=C['nominal_degrees']
    gr=[min(range(4),key=lambda j:abs((math.degrees(float(t['angle']))-a[j]+45)%90-45)) for t in x]
    assert [gr.count(x) for x in range(4)]==C['cohort_counts']==[65,9,8,4]
    th=[I.pi*J(a[g])/180 for g in gr]
    for i,r in enumerate(x):
        m=mp.mp.mpf(r['angle']);d0=mp.mp.mpf(str(a[gr[i]]))*mp.pi/180;k=mp.nint((m-d0)*2/mp.pi)
        assert abs(m-d0-k*mp.pi/2)<2e-8
    Z={}
    for name,val in C['cases'].items():
        z=certificate(val,root,gr,th,J(C['L']))
        print(name,z['bound_lower'],z['pair_interfaces'],z['wall_faces'],z['weakest_alt_guard'],flush=True)
        Z[name]=z
    out=dict(primary_sha=sha(p),v20=C['v20'],baseline_sha=C['baseline_sha'],control_sha=sha(cp),
             checked_control_routes=sorted(ctrl['routes']),precision_interval_digits=I.dps,cases=Z)
    (d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
