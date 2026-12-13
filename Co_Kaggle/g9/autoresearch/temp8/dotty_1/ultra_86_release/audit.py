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

def certificate(dat,roots,groups,theta0,L,paths,split):
    n=len(roots);mode=dat['mode'];th=I.pi*J(dat['theta_deg'])/180
    rs={tuple(ij):J(r) for ij,p,r in paths}
    sx={tuple(t[:2]):list(t[2:]) for t in (([split] if split and isinstance(split[0],int) else split) or [])}
    rt={tuple(x[:2]):J(x[2]) for x in dat.get('tangent',[])}
    assert all(t in sx and lo(rt[t])<=hi(rs[t]) for t in rt)
    assert mode=='independent'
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
        elif typ=='tube':
            i,j,k,sg,n=row[1:];assert i<j and n==16 and k in range(n//2) and sg in (-1,1)
            nn=[x*sg for x in vec(k*2*I.pi/n)];e=rs.get((i,j),J('.03'))
            for a,x in enumerate(nn):
                add(2*i+a,-x);add(2*j+a,x)
            h=dot(nn,sub(roots[j],roots[i]))-e
            edges.add((i,j))
        else:
            i,j,z,q,sg,sc,st=row[1:8]
            assert i<j and z in (i,j) and q in (0,1) and sg in (-1,1)
            v=i+j-z;edges.add((i,j));d=sub(roots[j],roots[i]);nn=[x*sg for x in vec(theta0[z]+q*I.pi/2)]
            b=dot([-nn[1],nn[0]],d);dsz=radius(z)
            for a,x in enumerate(nn):
                add(2*i+a,-x);add(2*j+a,x)
            e=rt.get((i,j),rs.get((i,j),J('.03')))
            forced=(i,j) not in sx
            if not forced:assert [z,q,sg]==sx[i,j]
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
    assert bool(lo(cert)>hi(L))==dat['protected']
    M=min(margins) if margins else None
    return dict(bound_lower=mp.nstr(lo(cert),30),positive_rows=count,pair_interfaces=len(edges),wall_faces=len(walls),
                wall_axis_hist={a:sum(t[1]==a for t in walls) for a in range(2)},labels=labels,tilted_labels=[i for i in labels if groups[i]],
                alternate_faces_proved=len(margins),weakest_alt_guard=mp.nstr(M[0],26) if M else None,
                weakest_alt=list(M[1]) if M else None,cut_gap=mp.nstr(lo(cert)-hi(L),27),
                max_dual_residual=mp.nstr(max(hi(abs(x)) for x in residual),25),
                selected_edges=sorted(edges))

def face_guard(roots,groups,th0,deg,r,i,j,S):
    th=J(deg)*I.pi/180;d=sub(roots[j],roots[i])
    checked=0;worst=mp.inf
    for z,q,sg in itertools.product((i,j),range(2),(-1,1)):
        if (z,q,sg) in S:continue
        v=i+j-z;psi=th0[z]+q*I.pi/2
        n=vec(psi);n=[sg*x for x in n];x=dot(n,d);b=dot([-n[1],n[0]],d)
        tz=th if groups[z] else J(0);tv=th if groups[v] else J(0)
        xcos=x if lo(x)>=0 else (-abs(x)*I.cos(tz) if hi(x)<=0 else abs(x))
        h0=th0[v]-psi;c,s=vec(h0)
        h,dh=sp(h0,1 if lo(c)>=0 else -1,1 if lo(s)>=0 else -1)
        proj=xcos+abs(b)*I.sin(tz)+J(r)
        guard=-min(hi(proj-1),hi(proj-h+abs(dh)*(tz+tv)+I.sqrt(2)*(tz+tv)**2/4))
        assert guard>0,(z,q,sg,r,guard)
        checked+=1;worst=min(worst,guard)
    return dict(other_signed_faces=checked,weakest_guard=mp.nstr(worst,23))

def face_cover(roots,groups,th0,L,deg,r):
    th=J(deg)*I.pi/180;i,j=72,75;d=sub(roots[j],roots[i])
    G=face_guard(roots,groups,th0,deg,r,i,j,{(75,0,1),(72,1,-1)})
    A=J('.5')+d[1];B=J('.5')-d[0]
    assert lo(A)>0 and hi(B)<0 and lo(th0[i]-th)>0 and hi(th0[i]+th)<lo(I.pi/2)
    F=lambda a: J('.5')+A*I.cos(a)+B*I.sin(a)
    cut=F(th0[i]+J('1.1033')*I.pi/180);fmin=F(th0[i]+th)
    assert lo(cut)>mp.mpf('.060')
    assert lo(fmin)>mp.mpf('.05848401396015')
    return dict(**G,center_shift_lower=mp.nstr(lo(fmin),24),
                required_each_short_leg_projection=mp.nstr(lo(fmin)-mp.mpf('.03'),24),
                conditional_pivot_deg_lower='1.1033',gap_at_1p1033=mp.nstr(lo(cut),24))

def seam74(roots,groups,th0,deg,r):
    th=J(deg)*I.pi/180;i,j=72,74
    G=face_guard(roots,groups,th0,deg,r,i,j,{(74,1,-1),(72,1,-1)})
    u,v=th0[i],th0[j];x,y=sub(roots[j],roots[i])
    P=I.mpf([lo(u-th),hi(u+th)]);Q=I.mpf([lo(v-th),hi(v+th)])
    z=Q-P;assert lo(z)>-lo(I.pi/4) and hi(z)<0
    df=(I.sin(z)+I.cos(z))/2
    assert lo(df)>0 and lo(df-x*I.cos(P)-y*I.sin(P))>0
    a,b=u-th,v+th
    F=(1+I.cos(b-a)-I.sin(b-a))/2-x*I.sin(a)+y*I.cos(a)
    assert lo(F)>mp.mpf('.1159256508923')
    return dict(**G,alternative_center_shift_lower=mp.nstr(lo(F),24))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    path=d/'release.json';C=json.loads(path.read_bytes());sb=Path('submission_13.csv');nb=Path('autoresearch/common/official_v20.ipynb')
    old=Path('dotty_1/ultra_86_stress/stress.json')
    assert C['old_sha']==sha(old)=='b44d709e8499b1320d2239bf80ffd3b5ef673ff4ebfdfbe95cb08edc27d55054'
    O=json.loads(old.read_bytes());assert O['baseline_sha']==sha(sb) and O['v20']==sha(nb)
    oc=O['control'];cp=old.parent/oc['file'];assert sha(cp)==oc['file_sha']
    va=v20_audit(cp,oc['bound']);assert json.loads(json.dumps(va))['routes']==oc['routes']
    x=sorted((r for r in csv.DictReader(open(sb)) if r['n']=='86'),key=lambda y:int(y['square_id']))
    assert [int(r['square_id']) for r in x]==list(range(86))
    root=[[J(r['x']),J(r['y'])] for r in x];a=C['nominal_degrees']
    gr=[min(range(4),key=lambda j:abs((math.degrees(float(t['angle']))-a[j]+45)%90-45)) for t in x]
    assert [gr.count(x) for x in range(4)]==[65,9,8,4]
    th=[I.pi*J(a[g])/180 for g in gr]
    G={tuple(e) for e in C['graph']}
    assert len(G)==len(C['graph'])==215
    for i,j in G:
        assert 0<=i<j<86
        d0=sub(root[j],root[i])
        gaps=[]
        for u,q in itertools.product((i,j),(0,1)):
            psi=th[u]+q*I.pi/2;c,s=vec(th[i+j-u]-psi)
            h=(1+abs(c)+abs(s))/2
            gaps.append(abs(dot(vec(psi),d0))-h)
        assert max(hi(z) for z in gaps)<mp.mpf(str(C['near_gap'])),(i,j)
    def validate_path(paths):
        F={tuple(e) for e,p,r in paths}
        for ij,p,r in paths:
            if not p:
                assert r==100
                continue
            assert p[0]==ij[0] and p[-1]==ij[1] and len(set(p))==len(p)
            es={tuple(sorted((p[i],p[i+1]))) for i in range(len(p)-1)}
            assert es<=G-F
            assert str(r)==str(round(.03*(len(p)-1),14))
    def probe(z,paths,split):
        validate_path(paths)
        assert all(tuple(row[1:3]) in G for row,w in z['stress'] if row[0]!='wall' and row[0]!='angle')
        P=dict(z,mode='independent',theta_deg=C['theta_deg'])
        return certificate(P,root,gr,th,J(C['gate']),paths,split)
    S={tuple(row[1:3]) for row,w in O['cases']['forced_individual_1p25deg']['stress'] if row[0]!='wall'}
    assert len(S)==26 and {tuple(z['paths'][0][0]) for z in C['one']}==S
    one=[probe(z,z['paths'],None) for z in C['one']]
    bad=[i for i,z in enumerate(C['one']) if not z['protected']]
    assert len(bad)==1 and C['one'][bad[0]]['paths'][0][0]==[72,75]
    sign=C['sign_branches']
    assert [z['split'] for z in sign]==[[72,75,75,0,1],[72,75,72,1,-1]]
    assert all(z['protected'] for z in sign)
    B=[probe(z,z['paths'],z['split']) for z in sign]
    R=face_cover(root,gr,th,C['gate'],C['theta_deg'],.06)
    partial=[]
    if 'central_two' in C:
        e=(72,75)
        assert {tuple(z['second']) for z in C['central_two']}==G-{e}
        for z in C['central_two']:
            paths=z['paths'];validate_path(paths);f=tuple(z['second'])
            rad={tuple(p):r for p,v,r in paths};assert set(rad)=={e,f}
            F=face_cover(root,gr,th,C['gate'],C['theta_deg'],rad[e])
            V=[]
            for k,q in enumerate(z['cases']):
                if 'reuse' in q:
                    assert q['reuse']==k and rad[e]<=.06
                    assert f not in {tuple(row[1:3]) for row,w in sign[k]['stress'] if row[0] not in ('wall','angle')}
                    V.append({'reuse':k})
                elif 'unresolved_without_solve' in q:V.append(None)
                else:V.append(probe(q,paths,sign[k]['split']))
            if not all(q['protected'] for q in z['cases']):partial.append(z['second'])
        assert partial==C['central_two_unresolved']
    targeted=[];T={};tangent=None
    if 'targeted_two' in C:
        w=C['targeted_two']
        assert [x['split'] for x in w]==[[[72,75,75,0,1],[72,74,74,1,-1]],[[72,75,75,0,1],[72,74,72,1,-1]]]
        assert [x['protected'] for x in w]==[False,True]
        for x in w:
            paths=x['paths'];d1={tuple(p):r for p,v,r in paths};assert d1=={(72,74):.12,(72,75):.09}
            T=seam74(root,gr,th,C['theta_deg'],.12)
            targeted.append(probe(x,paths,x['split']))
        x=C['tangential']
        assert x['split']==w[0]['split'] and x['paths']==w[0]['paths'] and x['tangent']==[[72,74,.109]]
        assert x['protected']
        tangent=probe(x,x['paths'],x['split'])
    out=dict(primary_sha=sha(path),old_sha=sha(old),precision_interval_digits=I.dps,graph_contacts=len(G),
             audited_single=one,audited_branch=B,verified_signed_thresholds=R,
             central_two_unresolved=partial,physical_control_sha=sha(cp),targeted_two=targeted,
             targeted_signed_thresholds=T,tangential_cutoff=tangent)
    (d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print('single surviving both signed branches:',0,'signed bounds:',[z['bound_lower'] for z in B],
          'switch metrics:',R,'central-two unresolved:',partial,'additional two-branch bounds:',
          [z['bound_lower'] for z in targeted],'minimum tangential cutoff certificate:',tangent['bound_lower'] if tangent else None,flush=True)

if __name__=='__main__':main()
