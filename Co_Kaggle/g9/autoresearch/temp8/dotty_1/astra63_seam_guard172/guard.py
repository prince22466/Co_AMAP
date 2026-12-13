"""Directional order/slip guards. No center boxes or wall registration assumed.

Run from G9 as autoresearch.temp8.dotty_1.astra63_seam_guard172.guard.
Build with --build. Default integer verifier requires only the standard library.
"""
from pathlib import Path
from fractions import Fraction as Fr
from functools import lru_cache
import sys,math,csv,json,hashlib,time
D=Path(__file__).resolve().parent
OLD=D.parent/'astra63_sector172'/'trial'
FILE='changed_171.csv'
S=10**9; GUARD=1000; HALF=S//2
DELTA=50265000 # radians × S, strictly below 2.88 degrees
PARAMETERS={'disk':(120000000,266000000,0,13610900000),
            'gate':(175000000,200000000,66400000,13609800000),
            'source':(130000000,140000000,126400000,13614750000)}
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):f.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read(f):return json.loads(f.read_text(),parse_float=Fr)
def perp(u):return (-u[1],u[0])
def dot(u,v):return u[0]*v[0]+u[1]*v[1]
def minus(u,v):return (u[0]-v[0],u[1]-v[1])
def rot(u,k):
    assert 0<=k<4
    for _ in range(k):u=perp(u)
    return u

@lru_cache(None)
def unit(angle):
    # Taylor through degree 25 on |angle| < 1. Terms beyond the first
    # omitted one have alternating signs and decreasing magnitudes.
    assert -1<=angle<=1
    x=Fr(1);c=Fr(0);s=Fr(0)
    for k in range(26):
        if k%4==0:c+=x
        if k%4==1:s+=x
        if k%4==2:c-=x
        if k%4==3:s-=x
        x*=angle/(k+1)
    assert abs(x)*S<Fr(1,1000000000)
    return round(c*S),round(s*S)

def load():
    src=read(OLD/'receipt.json');arm=src['arms'][1]
    audit=read(OLD/'four_route_audit.json')
    assert digest(OLD/'receipt.json')==audit['receipt_sha256']
    assert digest(OLD/FILE)==audit['csv'][FILE]['sha256']=='6bfe4e6278734dc22cdaa0369194d9355a2dd0406bc9f43f5d76c6f64e6a1a4c'
    assert len(arm['labels'])==171 and sorted(arm['labels']+[108])==list(range(172))
    assert all(v['reason']=='ok'for v in audit['csv'][FILE]['verdict'].values())
    directions={};p={};head={}
    with (OLD/FILE).open()as f:
        for i,row in zip(arm['labels'],csv.DictReader(f),strict=True):
            head[i]=Fr(row['angle']);directions[i]=unit(head[i])
            p[i]=tuple(round(Fr(row[k])*S) for k in ('x','y'))
    corner=tuple(min(p[i][k]-(abs(u[0])+abs(u[1]))//2 for i,u in directions.items())for k in range(2))
    p={i:minus(x,corner)for i,x in p.items()}
    p[108]=tuple(round(x*S)for x in arm['subunit_gauge']['center'])
    assert all(-10<=x<=14*S for y in p.values()for x in y)
    # #10, #20 are parallel; #11 differs by 2.88 degrees modulo pi/2.
    assert head[10]==head[20] and 0<head[10]-head[11]<Fr(157,100)
    assert Fr(31415926535,10**10)/2-(head[10]-head[11])>Fr(DELTA,S)
    assert head[10]-head[11]>Fr(DELTA,S)
    return p,directions

P,U=load()
def axes(i):return [rot(U[i],k)for k in range(4)]
def span(i,j):
    # Threshold on either axis of either unit square.
    return (S*S+abs(dot(U[i],U[j]))+abs(dot(U[i],perp(U[j]))))//(2*S)
def displacement(i,j,n):
    d=minus(P[j],P[i]);assert dot(d,n)>0
    return dot(d,perp(n))//S

def external(i,j,n,r):
    # n·d >= 0, t=t0 +/- r, actual separating normal f may be ANY
    # signed axis of either square. Retain the weakest admissible bound.
    t0=displacement(i,j,n);h=span(i,j);small=S*100
    for f in axes(i)+axes(j):
        c=dot(f,n)//S+100
        t=dot(f,perp(n))//S
        rhs=(h-GUARD)*S-t*t0-abs(t)*r
        if rhs<=0:return 0
        if c<=0:continue
        small=min(small,rhs//c)
    assert 0<small<2*S
    return max(0,small-GUARD)

def row(key,rx,rs,a):
    i,j,k,turn=key
    if i<0 or j<0:
        assert (i==-1 and 0<=j<172)or(j==-1 and 0<=i<172)
        assert k==-1 and turn in [0,1]
        u=U[max(i,j)];n=rot((S,0),turn)
        lower=(abs(u[0])+abs(u[1]))//2-GUARD
        return n,lower
    if j==108:
        assert i in (10,11,20)and k==i
        n=rot(U[i],turn)
        t0=displacement(i,j,n)
        assert abs(t0)+rs+a+GUARD<HALF
        # The angle-dependent surplus is added after summing the three contacts.
        return n,S-GUARD
    assert 0<=i<j<172 and i!=108 and k in (i,j)
    n=rot(U[k],turn)
    return n,external(i,j,n,rx)

def catalogue():
    # Build candidate projected directions from the verified 171+gauge reference.
    for i in U:
        for k in (0,1):
            yield (-1,i,-1,k);yield(i,-1,-1,k)
    for i in range(172):
        if i==108:continue
        for j in range(i+1,172):
            if j==108:continue
            d=minus(P[j],P[i])
            if max(map(abs,d))>1550000000:continue
            h=span(i,j)
            score,k,turn=max((dot(d,n),k,r)for k in (i,j)for r,n in enumerate(axes(k)))
            if score < (h+100000000)*S:yield (i,j,k,turn)
    for i in [10,11,20]:
        d=minus(P[108],P[i])
        turn=max(range(4),key=lambda k:dot(axes(i)[k],d))
        yield(i,108,i,turn)

def build(params):
    # Floating LP only selects edges and proposes multipliers. No solver
    # status or floating arithmetic is needed by check().
    import numpy as np,warnings
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    rx,rs,a,_=params
    keys=[];A=[];b=[]
    for key in catalogue():
        i,j,k,turn=key
        n,h=row(key,rx,rs,a)
        if h<=0:continue
        x=np.zeros(346)
        if i>=0:x[2*i:2*i+2]=-np.array(n)/S
        if j>=0:x[2*j:2*j+2]=np.array(n)/S
        if j==-1:x[344]=1
        z=h/S
        if j==108:
            if i==11:x[345]=-a/S
            else:x[345]=a/S;z+=DELTA*a/S**2
        keys.append(key);A.append(x);b.append(z)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        ret=linprog(np.r_[np.zeros(344),1.,0.],A_ub=-csr_matrix(A),b_ub=-np.array(b),
            bounds=[(None,None)]*344+[(0,None),(0,DELTA/S)],method='highs',
            options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,
                'primal_feasibility_tolerance':1e-10})
    assert ret.success
    return [[*keys[i],round(-z*10**12)]for i,z in enumerate(ret.ineqlin.marginals.tolist())
            if round(-z*10**12)>0]

def check(params,proof):
    rx,rs,a,threshold=params
    assert 0<=a<=450000000 and (a==0 or a<=400000000)
    assert 0<DELTA<51000000
    totals=[0]*344;rhs=width=walls=0;entry={};exterior=[];supports=set()
    for i,j,k,turn,weight in proof:
        assert all(type(u)==int for u in [i,j,k,turn,weight])
        assert weight>0
        n,h=row((i,j,k,turn),rx,rs,a);assert h>0
        rhs+=weight*h
        if i<0 or j<0:walls+=1
        if j==-1:width+=weight
        if j==108:
            assert i not in entry
            entry[i]=weight
        if min(i,j)>=0 and j!=108:
            exterior.append((i,j))
        for label,sign in ((i,-1),(j,1)):
            if label<0:continue
            supports.add(label)
            for s in (0,1):totals[2*label+s]+=sign*weight*n[s]
    assert set(entry)=={10,11,20}and width>0
    # min(delta,theta11)+min(delta,theta10)>=delta for *any* orientation.
    bonus=min(entry[11],entry[10]+entry[20])*a*DELTA//S
    residue=14*sum(max(0,x)for x in totals)
    num=rhs+bonus-residue
    assert num>threshold*width,(num//width,threshold)
    return dict(guard_exact_lower_1e9=num//width,disk_part_1e9=(rhs-residue)//width,
         angular_part_1e9=bonus//width,external_transverse_1e9=rx,seam_transverse_1e9=rs,
         overlap_strip_half_width_1e9=a,checked_rows=len(proof),wall_rows=walls,
         exterior_rows=len(exterior),seam_rows=len(entry),labels=sorted(supports),
         weighted_residual=residue,total_width_weight=width,strict_numerator_slack=num-threshold*width,
         reported_lower_1e9=threshold)

def main():
    make='--build'in sys.argv
    out={};records={}
    for name,params in PARAMETERS.items():
        path=D/(name+'.json')
        if make:save(path,build(params))
        proof=read(path)
        res=check(params,proof)
        res['proof_sha']=digest(path);out[name]=res
        records[name]=proof
        print(name,res['guard_exact_lower_1e9']/S,res['disk_part_1e9']/S,
              res['checked_rows'],res['wall_rows'],res['exterior_rows'],len(res['labels']),flush=True)
    corners={}
    for i in [10,11,20]:
        key=next(u for u in records['gate'] if u[0]==i and u[1]==108)
        n=rot(U[i],key[3])
        corners[str(i)]=dict(direction=n,reference_tangent_1e9=displacement(i,108,n))
    summary=dict(guards=out,seam=corners,source=digest(OLD/FILE),receipt=digest(OLD/'receipt.json'),
                 angular_distance_lower_rad_1e9=DELTA,integer_leaves=len(out))
    if make:save(D/'summary.json',summary)
    else:assert read(D/'summary.json')==json.loads(json.dumps(summary))
    print('process_cpu_s',time.process_time())

if __name__=='__main__':main()

