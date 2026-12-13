"""Integer audit of independent free-entrant exclusion in two saved n=729 layouts."""
import math,csv,time,hashlib,sys,json
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
HSH={'free':('18f97af1bf4369ea954a073dd6701fd6747dda509add4838e89dcf03e087fe80','3af566efdb1284a511a253e58a9eea155f4574e999aa7dea2437720c54aace9c'),
    'straight':('a1d8b4a2d50460ce9e9d69921a4eb8d89a2c2fc80113e27f43e076677fce593e','fc9a58403ccee905f0ec1ae40f760ae9517dec2c1955b219d988e44e0c435ac9')}
S=10**9;H=S//2;W=27511840000;PAD=100
ROOT=Path(__file__).parent.parent / 'astra63_cut785'
def cs(x):
    assert abs(x)<F(1,2)
    a=F(1);c=F(0);s=F(0)
    for k in range(17):
        b=a*(-1)**(k//2)
        if k%2:s+=b
        else:c+=b
        a*=x/(k+1)
    return round(c*S),round(s*S)
def get(id):
    files=[ROOT/id/f for f in ('literal.csv','assembly_729_27.50916.csv')]
    rows=[]
    for f,h in zip(files,HSH[id]):
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
        q=[]
        for i,u in enumerate(csv.DictReader(f.open())):
            assert int(u['n'])==729 and i==int(u['square_id'])
            q.append(tuple(F(u[k])for k in ('x','y','angle')))
        assert len(q)==729;rows.append(q)
    T=[];mx=0
    for (x,y,a),(u,v,b) in zip(*rows):
        assert a==b
        mx=max(mx,(u-x)**2+(v-y)**2)
        T.append((round(x*S),round(y*S),*cs(a)))
    assert mx<F(1,10**12)
    return T
def domain(T,r,e,disk):
    # Independent center movement of radius r. Position of the outer box is free.
    h=[H if disk else (abs(c)+abs(s))//2 for x,y,c,s in T]
    out=[]
    for j in (0,1):
        a=max(t[j]+h[k] for k,t in enumerate(T));b=min(t[j]-h[k]for k,t in enumerate(T))
        out.extend((a-W+e//2-r-PAD,b+W-e//2+r+PAD))
    return tuple(out)
def split(q):
    x,X,y,Y=q
    if X-x>=Y-y:
        m=(x+X)//2;return (x,m,y,Y),(m,X,y,Y)
    m=(y+Y)//2;return (x,X,y,m),(x,X,m,Y)
def cover(T,r,e,disk,depth=16):
    root=domain(T,r,e,disk)
    residual=((H if disk else 0)+e//2-r-PAD);assert residual>0
    lim=residual**2
    if not disk:lim*=S*S
    sides=Counter();out=[];trace=[];worst=0;worst_area=None;num=0
    def bounded(x,X,y,Y,i):
        u,v,c,s=T[i]
        if disk:return max(abs(x-u),abs(X-u))**2+max(abs(y-v),abs(Y-v))**2
        mx=0
        for a in (x-u,X-u):
            for b in (y-v,Y-v):
                dx=max(abs(c*a+s*b)-H*S,0)
                dy=max(abs(c*b-s*a)-H*S,0)
                mx=max(mx,dx*dx+dy*dy)
        return mx
    def rec(q,d,L):
        nonlocal num,worst,worst_area
        x,X,y,Y=q;num+=1
        sub=[i for i in L if x-2*S<=T[i][0]<=X+2*S and y-2*S<=T[i][1]<=Y+2*S]
        if X-x<2*S and Y-y<2*S:
            for i in sub:
                z=bounded(x,X,y,Y,i)
                if z<lim:
                    if z>worst:worst=z;worst_area=(q,i)
                    sides[d]+=1
                    trace.append(i)
                    return
        if d==depth:
            out.append((q,sub));return
        for w in split(q):
            rec(w,d+1,sub)

    rec(root,0,list(range(len(T))))
    return dict(domain=root,radius=r,side=e,disks_only=disk,nodes=num,accepted=sum(sides.values()),depths=sorted(sides.items()),open=len(out),residual=residual,worst_sq=worst,worst_area=worst_area),out,trace

K=414214000
def arc(lo,hi,e):
    q=(lo+hi)//2
    den=S*S+q*q
    a=(S*S-q*q)*S//den;b=2*S*S*q//den
    m=e*S//(S+hi-lo+1)
    return a,b,m
def clauses(T,a,b,m,r):
    lines=[]
    for x,y,c,s in T:
        A=abs(a*c+b*s);B=abs(b*c-a*s)
        f=(S*S+(A+B)*m//S)//2
        g=(m*S+(A+B))//2
        Q=[]
        for i,j,z in ((c,s,f),(-s,c,f),(a,b,g),(-b,a,g)):
            for sign in (-1,1):
                u=sign*i;v=sign*j
                Q.append((u,v,z-(r+PAD)*S+u*x+v*y))
        lines.append(Q)
    return lines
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

def refine(T,coarse,root,r,e,disk):
    done=Counter();critical=[];used=0
    def test(box,A,lo,hi,d):
        nonlocal used
        used+=1;a,b,m=arc(lo,hi,e)
        dW=m*(abs(a)+abs(b))//(2*S)-e//2-PAD
        x=max(box[0],root[0]+dW);X=min(box[1],root[1]-dW)
        y=max(box[2],root[2]+dW);Y=min(box[3],root[3]-dW)
        if x>X or y>Y:
            done['wall']+=1;return True
        if not disk:
            Q=clauses(A,a,b,m,r)
            B=project((x,X,y,Y),Q)
            if B==None:done['sep']+=1;return True
        else:
            for u,v,c,s in A:
                worst=0
                for X0 in (x-u,X-u):
                    for Y0 in (y-v,Y-v):
                        h=max(abs(X0*a+Y0*b)-m*S//2,0)
                        k=max(abs(Y0*a-X0*b)-m*S//2,0)
                        worst=max(worst,h*h+k*k)
                if worst<((H-r-PAD)*S)**2:
                    done['disk']+=1;return True
        if d>=21:
            critical.append((lo,hi,(x,X,y,Y)));return False
        if not disk:
            if d%3==2:
                return all(test(B2,A,lo,hi,d+1)for B2 in split(B))
        elif d%3!=0:
            return all(test(B2,A,lo,hi,d+1)for B2 in split((x,X,y,Y)))
        mid=(lo+hi)//2
        return test((x,X,y,Y),A,lo,mid,d+1) and test((x,X,y,Y),A,mid,hi,d+1)
    for box,I in coarse:
        if not test(box,[T[i]for i in I],-K,K,0):break
    return dict(leaves=sum(done.values()),total=used,closed=dict(done),unresolved=critical)

def replay(out,verify=True):
    assert (S+K)**2>=2*S*S and W>F("27.5118391340573894")*S
    start=time.process_time(); data=dict(W=W,S=S,hashes=HSH,checks={})
    for id,r1,r2,z in [('straight',100000000,30000000,840000000),('free',160000000,100000000,750000000)]:
        T=get(id)
        for tag,disk,r,e in [('static',False,0,z),('motion',False,r1,S),('any_spin',True,r2,S)]:
            label=id+'_'+tag
            r+=1000 # literal covers paired guarded layout
            u,o,tr=cover(T,r,e,disk)
            v=refine(T,o,u['domain'],r,e,disk)
            assert not v['unresolved'] and sum(v['closed'].values())==v['leaves']
            assert u['nodes']==2*(u['accepted']+len(o))-1 and len(tr)==u['accepted']
            assert v['total']==2*v['leaves']-len(o)
            data['checks'][label]=dict(coarse=u,blockers=tr,pockets=o,refinement=v)
            print(label,u['accepted'],len(o),v['leaves'],v['closed'])
    z=json.dumps(data,sort_keys=True,separators=(',',':'))+'\n'
    f=out/'admission.json'
    if verify:assert f.read_text()==z
    else:out.mkdir(exist_ok=True,parents=True);f.write_text(z)
    print(hashlib.sha256(z.encode()).hexdigest(),time.process_time()-start)
if __name__=='__main__':replay(Path(sys.argv[1]),'--write'not in sys.argv)

