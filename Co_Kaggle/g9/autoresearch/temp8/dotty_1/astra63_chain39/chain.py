"""Five unlabelled freely rotated replacements against 34 retained centers; integer exclusion."""
from pathlib import Path
from fractions import Fraction as F
import csv,hashlib,json,time,sys,math,functools,collections
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'astra63_support39'/'trial'/'rotated_38.csv'
EXPECT='50fba0c38364a6b89d69581e2c23d2e3911f55fdba956b0ea7ec36864088f8a7'
S=10**9; H=S//2; PAD=1400
W=F('6.805721083068654')
GATE=F('6.805722083068654')
def z(v):return round(F(str(v))*S)
def rect(*t):return tuple(map(z,t))
def unitangle(r):
    # Nearest rounded terms through degree 23. 0<=|r|<=1.
    assert -1<=r<=1
    t=round(r*S);a=S;c=S;s=0
    for i in range(1,24):
        a=(a*t)//(i*S)
        if i%4==0:c+=a
        if i%4==1:s+=a
        if i%4==2:c-=a
        if i%4==3:s-=a
    return c,s
def inputs():
    assert hashlib.sha256(SRC.read_bytes()).hexdigest()==EXPECT
    T={}
    for i,r in enumerate(csv.DictReader(SRC.open())):
        j=i+(i>=34)
        assert i==int(r['square_id'])
        x=F(r['x'])+W/2;y=F(r['y'])+W/2
        a=F(r['angle']);c,s=unitangle(a)
        T[j]=(round(x*S),round(y*S),c,s,H,H)
    assert len(T)==38
    for j in [2,4,5,6]:T.pop(j)
    # Opposite axial wall supports bound the unregistered translation.
    for j,k,sg in [(17,0,-1),(17,1,-1),(11,0,1),(16,1,1)]:
        assert T[j][2:4]==(S,0)
        slack=(T[j][k]-H if sg<0 else GATE*S-T[j][k]-H)
        assert -10<slack<2000
    return T
def boxR(b):
    x,X,y,Y=b;return (x+X)//2,(y+Y)//2,S,0,(X-x)//2,(Y-y)//2
FROZEN=inputs()
def bisect(b):
    x,X,y,Y=b
    if X-x>Y-y:
        m=(x+X)//2
        return (x,m,y,Y),(m,X,y,Y)
    m=(y+Y)//2
    return (x,X,y,m),(x,X,m,Y)
def within(b,r):
    return r[0]<=b[0] and b[1]<=r[1] and r[2]<=b[2] and b[3]<=r[3]
def affine(a,b,x,X,y,Y):
    v=a*x if a>=0 else a*X
    V=a*X if a>=0 else a*x
    v+=b*y if b>=0 else b*Y
    V+=b*Y if b>=0 else b*y
    return v,V
def mx(a,b,x,X,y,Y):
    t,T=affine(a,b,x,X,y,Y)
    return max(-t,T)
def cutoff(B,j):
    x,X,y,Y=B
    u,v,c,s,w,h=FROZEN[j]
    if not (x-13*S//10<u<X+13*S//10 and y-13*S//10<v<Y+13*S//10):return False
    r=(x-u,X-u,y-v,Y-v)
    cx=max(0,mx(c,s,*r)-S*w)
    cy=max(0,mx(-s,c,*r)-S*h)
    return cx*cx+cy*cy < (S*(H-PAD))**2
def other(B,C):
    x,X,y,Y=B;a,A,b,U=C
    return max(abs(x-A),abs(X-a))**2+max(abs(y-U),abs(Y-b))**2 < (S-1)**2
R0=dict(D=rect(4.74,5.33,3.10,3.83),C=rect(5.05,5.69,3.82,4.562),R=rect(5.679,6.30573,4.26,4.35),
        M=rect(5.145,5.41,4.554,5.405),T=rect(5.22,5.312,5.395,6.31))
G=rect(.499996,6.305726,.499996,6.305726)
def check_cover(root,want,neighbors=None):
    records=collections.Counter()
    if neighbors is None:neighbors={}
    def rec(b,d):
        for k,r in want.items():
            if within(b,r):records['inside_'+k]+=1;return
        for k,r in neighbors.items():
            if other(b,r):records['peer_'+k]+=1;return
        for k in FROZEN:
            if cutoff(b,k):records['fixed_'+str(k)]+=1;return
        assert d<48,(want,b)
        for t in bisect(b):rec(t,d+1)
    rec(root,0)
    return dict(leaves=sum(records.values()),assignment=dict(records))
def slots():
    for x,X,y,Y in R0.values():assert (X-x)**2+(Y-y)**2<(S-1)**2
    data=[dict(global_domain=G,slots=R0,**check_cover(G,R0))]
    R=R0.copy()
    steps=[
      ('C',rect(5.055,5.38,3.90,4.45)),
      ('R',rect(5.95,6.30573,4.300,4.315)),
      ('M',rect(5.24,5.31,4.80,5.32)),
      ('T',rect(5.24,5.31,5.78,6.31)),
      ('C',rect(5.10,5.38,3.90,4.35)),
      ('D',rect(4.74,5.17,3.10,3.52))]
    for k,b in steps:
        info=check_cover(R[k],{k:b},{i:r for i,r in R.items() if i!=k})
        data.append(dict(slot=k,bounds=b,**info));R[k]=b
    return R,data

# Angle parameter t in [-N,N], actual angle (pi/4)*t/N.
N=1<<25
@functools.lru_cache(maxsize=16384)
def arc(lo,hi):
    a,b=unitangle(F('3.14159265358979323846')*(lo+hi)/(8*N))
    den=8*113*N
    m=S*den//(den+355*(hi-lo))
    return a,b,m
def clauses(T,a,b,m):
    r=[]
    for X,Y,c,s,w,h in T:
        A=abs(a*c+b*s);B=abs(b*c-a*s)
        rad=(m*(A+B))//(2*S)
        lines=[]
        for i,j,z0 in ((c,s,w*S+rad),(-s,c,h*S+rad),(a,b,m*S//2+(A*w+B*h)//S),(-b,a,m*S//2+(B*w+A*h)//S)):
            for sign in (-1,1):
                u=sign*i;v=sign*j
                lines.append((u,v,z0-PAD*S+u*X+v*Y))
        r.append(lines)
    return r
def project(B,Q):
    # All bounds on admissible real coordinates are rounded outwards.
    x,X,y,Y=B
    for _ in range(12):
        before=(x,X,y,Y)
        for lines in Q:
            highx=x-1;lowx=X+1;highy=y-1;lowy=Y+1
            for i,j,g in lines:
                ax=i*(X if i>0 else x);by=j*(Y if j>0 else y)
                if ax+by<g:continue
                lx=(g-by)//i if i>0 else x
                hx=-((by-g)//i) if i<0 else X
                ly=(g-ax)//j if j>0 else y
                hy=-((ax-g)//j) if j<0 else Y
                highx=max(highx,hx);lowx=min(lowx,lx)
                highy=max(highy,hy);lowy=min(lowy,ly)
                if highx>=X and lowx<=x and highy>=Y and lowy<=y:break
            x,X,y,Y=max(x,lowx),min(X,highx),max(y,lowy),min(Y,highy)
            if x>X or y>Y:return None
        if before==(x,X,y,Y):break
    return (x,X,y,Y)
def sweep(domain,obstacles,force=None):
    leaves=[]
    def test(lo,hi):
        a,b,m=arc(lo,hi)
        Q=clauses(obstacles,a,b,m)
        count=0;k=0
        def rec(B,d):
            nonlocal count,k
            B=project(B,Q)
            if B is None:count+=1;return True
            if force is not None:
                x,X,y,Y=B;l,L,r,R=force
                if max(mx(a,b,l-X,L-x,r-Y,R-y),mx(-b,a,l-X,L-x,r-Y,R-y))<(m//2-PAD)*S:
                    count+=1;k+=1;return True
            if d==0:
                if hi-lo==1:print('open',lo*45/N,hi*45/N,B,m)
                return False
            return all(rec(t,d-1)for t in bisect(B))
        if rec(domain,7):
            leaves.append(dict(lo=lo,hi=hi,n=count,forced=k));return
        assert hi-lo>1
        z=(lo+hi)//2
        test(lo,z);test(z,hi)
    test(-N,N)
    return dict(angle_divisor=N,domain=domain,implied_box=force,arcs=len(leaves),
        total_leaves=sum(o['n']for o in leaves),forced_leaves=sum(o['forced']for o in leaves),
        intervals=leaves)
def prove():
    R,data=slots()
    # Vertical order of C,M,T, and obligatory full chords on [5.11,5.43]
    # at M and T force C below this roof there.
    ceiling=rect(5.11,5.43,4.80573,5.10)
    rbox=rect(5.8058,6.43,3.8058,4.8056)
    cbox=rect(4.820,5.550,3.808,4.34)
    # Each vertical segment crosses the corresponding y center.  M,T each
    # supply a chord of length >=1 by the .20 half-band lemma.
    for slot in ('C','M','T'):
        x,X,y,Y=R[slot]
        assert max(ceiling[1]-x,X-ceiling[0])<=(H-1 if slot=='C' else S//5)
    assert R['C'][3]<R['M'][2] and R['M'][3]<R['T'][2]
    assert GATE*S+4000-2*S<ceiling[2]
    A=sweep(R['R'],[FROZEN[3],FROZEN[1]],rbox)
    B=sweep(R['C'],[FROZEN[29],FROZEN[3],boxR(ceiling),boxR(rbox)],cbox)
    D=sweep(R['D'],[FROZEN[i]for i in [35,32,29,30,3,33]]+[boxR(cbox)])
    ans=dict(source=EXPECT,material=float(GATE),fixed=34,free=5,slot_covers=data,ceiling=ceiling,side=A,stop=B,tip=D)
    return ans

def witness(directory,verify):
    from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes
    f=directory/'swap_38.csv'
    with SRC.open() as t:raw=list(csv.DictReader(t))
    rows=[tuple(o[k]for k in ('x','y','angle'))for o in raw]
    orig=routes(38,rows)
    # #35/#32 retain their submitted positions; intersect their two forward
    # contact lines, adding 1e-6 to each separation. #34 is paid for by #6.
    base={i+(i>=34):tuple(map(float,r))for i,r in enumerate(rows)}
    a=base[32][2];c=math.cos(a);s=math.sin(a)
    A=c*base[35][0]+s*base[35][1]+1.000001
    B=-s*base[32][0]+c*base[32][1]+1.000001
    ctr=(A*c-B*s,A*s+B*c)
    if not verify:
        raw[6].update(x=format(ctr[0],'.17g'),y=format(ctr[1],'.17g'),angle=raw[32]['angle'])
        with f.open('w')as t:
            w=csv.DictWriter(t,list(raw[0]),lineterminator='\n');w.writeheader();w.writerows(raw)
    with f.open()as t:after=[tuple(r[k]for k in ('x','y','angle'))for r in csv.DictReader(t)]
    assert len(after)==38 and [k for k in range(38)if after[k]!=rows[k]]==[6]
    assert after[6][2]==rows[32][2] and all(abs(float(after[6][k])-ctr[k])<1e-12 for k in (0,1))
    sw=routes(38,after)
    for result in (orig,sw):
        assert len(result)==4 and all(z['reason']=='ok' and F(z['side'])<GATE for z in result.values())
    def sep(i):
        x,y,b=base[i];x-=ctr[0];y-=ctr[1]
        d=abs(a-b)
        return max(max(abs(x*math.cos(r)+y*math.sin(r)),abs(x*math.sin(r)-y*math.cos(r)))for r in (a,b))-.5*(1+abs(math.cos(d))+abs(math.sin(d)))
    gap=min(sep(i)for i in base if i!=6)
    assert gap>9.9e-7 and sep(6)<-.016
    return dict(control_routes=orig,swap_routes=sw,swapped_sha=hashlib.sha256(f.read_bytes()).hexdigest(),
      swap_replaces_source_row=6,swap_label=34,swap_center=[v+float(W)/2 for v in ctr],
      new_tip_gap=gap,nominal_with_removed_stop_gap=sep(6))
def main():
    directory=Path(sys.argv[1])
    verify='--verify'in sys.argv
    if not verify:directory.mkdir(parents=True,exist_ok=True)
    ans=prove()
    src=directory/'receipt.json'
    if verify:
        old=json.loads(src.read_text())
        assert old['proof']==json.loads(json.dumps(ans))
    if '--certificate-only'not in sys.argv:
        wit=witness(directory,verify)
        if verify:
            for k,v in wit.items():
                if k in ('control_routes','swap_routes','swapped_sha'):assert v==old['physical'][k]
        else:
            src.write_text(json.dumps(dict(proof=ans,physical=wit,ceiling=38,score_offer=False),indent=2)+'\n')
        print('controlled and swapped hard count: 38;',wit['swap_routes']['decimal']['side'])
    print('center leaves',sum(a['leaves']for a in ans['slot_covers']))
    for k in ('side','stop','tip'):print(k,'arcs',ans[k]['arcs'],'leaves',ans[k]['total_leaves'])
    print('CPU seconds',time.process_time())
if __name__=='__main__':main()

