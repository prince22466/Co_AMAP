"""n265: independent birth gate. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib

from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here.parent/'astra63_recoverbound298'))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2
assert __debug__
def sha(f):
    name=str(f)
    p=Path('submissions')/name if name=='submission_13.csv' else (here.parent/name.removeprefix('dotty_1/') if name.startswith('dotty_1/') else Path(f))
    return hashlib.sha256(p.read_bytes()).hexdigest()
pins={
    'dotty_1/astra63_birthbound265/verify.cpp':'99e405664fe11d1c8af67dd678b43bb2a94c8536b7f1f0ef7cd56055d32fbfd7',
    'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',

}
assert all(sha(k)==v for k,v in pins.items())
from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(q):
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(q);text=f.getvalue()
    r={'decimal':q,'python_float_repr':[tuple(repr(float(a))for a in x)for x in q]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        tab=pd.read_csv(io.StringIO(text),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(tab))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((len(q),rows))
        assert n==len(q)
        cert[key]=dict(side=loc,why=why)
    return cert

def distance(A,B):
    x,y,a=A;u,v,b=B
    c,s=cs(a);e,f=cs(b);X=x-u;Y=y-v
    P=[abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e)]
    R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
    return max(a.l for a in P)-R.h,max(a.h for a in P)-R.l

def physical(rows,w):
    n=len(rows)
    A=[tuple(map(rat,t))for t in rows]
    gap=10*K
    for i,t in enumerate(A):
        for j in range(i):gap=min(gap,distance(t,A[j])[0])
    wall=min((pt(w)/2-H(a)-abs(t-pt(w)/2)).l for x,y,a in A for t in [x,y])
    assert min(gap,wall)>0,(gap,wall)
    v=audit(rows)
    assert all(r['side'] and r['why']=='ok' and F(r['side'])<F(w) for r in v.values())
    return dict(n=n,pairs=n*(n-1)//2,wall_min=wall,gap_min=gap,v20=v)


import time,resource
with open('submissions/submission_13.csv')as f:
    source=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)if r['n']=='264']
assert len(source)==264
def fold(t):
    assert not sm(t,0) and sm(t,pi2)
    return t-pi2 if big(t,pi2/2) else t
Q=[(rat(x),rat(y),fold(rat(t))) for x,y,t in source]
W=pt('16.77317459305204')

def dot(p,q):return p[0]*q[0]+p[1]*q[1]
def sub(p,q):return p[0]-q[0],p[1]-q[1]
def rot(p):return -p[1],p[0]
def neg(p):return -p[0],-p[1]
def e(i):return cs(Q[i][2])
def v(i):return rot(e(i))
X=(pt(1),pt(0));Y=rot(X)
def near(p,q):return max(abs(z).h for z in sub(p,q))<K//10
def lo(r):return I(r.l)
def hi(r):return I(r.h)
def U(r):return I(-pt(r).h,pt(r).h)

def make(d='.10',ua='.00001',uo='.00020'):
    labels=set()
    pairs={}
    def radius(i):return pt(ua if sm(abs(Q[i][2]),'.002') else uo)
    C=[(x+U(d),y+U(d))for x,y,t in Q]
    def wall(i,p):
        labels.add(i)
        assert p==X or p==Y
        return pt('.5')
    def edge(i,j,p,*alternates):
        # SAT disjunction projected onto p. All other surviving alternatives
        # must be accounted for explicitly in the corresponding branch.
        labels.update([i,j])
        D=sub(C[j],C[i])
        z=abs(Q[j][2]-Q[i][2])
        t=I(max(0,min(z.l,(pi2-z).l)-radius(i).h-radius(j).h))
        assert not sm(pi2/2,t)
        R=lo(pt('.5')+H(t))
        allp=[p]+list(alternates)
        vals=[[]for q in allp]
        for k in (i,j):
            a=Q[k][2]+U(radius(k));n=cs(a)
            for _ in range(4):
                if not sm(dot(D,n),R):
                    match=[k for k,q in enumerate(allp)if near(n,q)]
                    assert len(match)==1,(i,j,n,allp,dot(D,n),R)
                    g=match[0]
                    vals[g].append((R-dot(D,sub(n,allp[g]))).l)
                n=rot(n)
        assert vals[0],(i,j,vals)
        out=[I(min(V)) if V else None for V in vals]
        pairs[f'{i}:{j}']=[q.l if q else None for q in out]
        return tuple(out) if alternates else out[0]
    def prefix(path,p):
        return wall(path[0],p)+sum(edge(i,j,p)for i,j in zip(path,path[1:]))
    def suffix(path,p):
        return W-wall(path[-1],p)-sum(edge(i,j,p)for i,j in zip(path,path[1:]))
    def chain(path,normals,endpoint):
        assert len(path)==len(normals)+1
        z=endpoint
        for k in range(len(normals)-1,-1,-1):
            i,j=path[k:k+2];p=normals[k]
            if k+1<len(normals):z+=hi(dot(sub(p,normals[k+1]),C[j]))
            z-=edge(i,j,p)
        return hi(z)
    V={}
    def record(**data):
        for k,q in data.items():V[k]=q
    # Parallel right-wall paths and left-wall barriers.
    x174=prefix([138,147,156,165,174],X)
    x31=suffix([31]+list(range(176,257,8)),X)
    x32=suffix([32]+list(range(177,258,8)),X)
    dx=x31-x174
    record(x174min=x174,x31max=x31,x32max=x32,dxmax=dx)
    # North load: #18 with normal V18 projects through #20,10,7,26.
    # Alternative contact with #32 only on the latter's x face.
    x34=prefix([37,33,34],X)
    y34=W-wall(34,Y)
    cN,sN=e(18)
    zN=chain([18,20,10,7,26,34],[v(18)]*5,cN*y34-sN*x34)
    gN,hN=edge(32,18,v(18),neg(X))
    y32=(zN-gN+sN*x32)/cN
    y31=y32-edge(31,32,Y)
    record(y31max=y31,northcut_x18max=x32-hN,northcut_y18max=(zN+sN*(x32-hN))/cN)
    # South stress through a shared suffix, plus a nonparallel bracing path.
    x172=prefix([136,145,154,163,172],X)
    x119=W-wall(119,X)
    y119=prefix([130,118,103,119],Y)
    c,s0=e(87);s=-s0
    z119=x119*e(102)[0]+y119*e(102)[1]
    T=[65,58,75,57,70,47,102,119];F=[e(65)]*6+[e(102)]
    z87=chain([87,39,49]+T,[e(87),e(49),e(65)]+F,z119)
    z91=chain([91,41,50]+T,[e(41),e(65),e(65)]+F,z119)
    z91+=hi(dot(sub(e(87),e(41)),C[91]))
    gS,hS=edge(172,87,e(87),X)
    y172=(c*x172+gS-z87)/s
    y174=y172+edge(172,173,Y)+edge(173,174,Y)
    record(y174min=y174,dymax=y31-y174,z87=z87,z91=z91)
    x87=x172+hS
    y87=(c*x87-z87)/s
    yy91=c*((x87-c*z87)/s+edge(87,91,v(87)))-s*z91
    x94=prefix([137,146,155,164,173,94],X)
    Yface,Eface=edge(91,94,Y,neg(e(87)))
    y94a=yy91+Yface
    y94b=(Eface+c*x94-z91)/s
    y176=suffix(list(range(176,184)),Y)
    x176=suffix(list(range(176,257,8)),X)
    record(southcut_x87min=x87,southcut_y87min=y87,southcut_y91min=yy91,
           y94Ymin=y94a,y94Emin=y94b,x94min=x94,x176max=x176,y176max=y176,
           branch_dxmax=x176-x94,branch_dymax=y176-I(min(y94a.l,y94b.l)))
    # Auxiliary, NOT required by the 71-member certificate.
    core=sorted(labels)
    assert len(core)==71
    assert all(sm(abs(Q[i][2])+radius(i),'.000011') for i in [31,174,94,176])
    assert sm(pt('.999989')*pt('1.000011'),1)
    assert not set(core).intersection({5,15,16,23,24,29,79,86,175,114,105,104,109,110,115,116})
    edge24=edge(24,18,e(24))
    a24,b24=e(24)
    shift24=dot(e(24),Q[24])-a24*V['northcut_x18max']-b24*V['northcut_y18max']+edge24
    record(northcut_shift24=shift24,northcut_Linf24=shift24/(a24+b24))
    return V,core,pairs


from math import comb


# Rational polynomial witness on u=tan(|theta|/2).
def pos_bert(P,L,R,n=64):
    m=len(P)-1; co=[]
    for i in range(n):
        a,b=L+(R-L)*i/n,(R-L)/n
        taylor=[sum(comb(k,j)*v*(a**(k-j))*(b**j)for k,v in enumerate(P)if k>=j)for j in range(m+1)]
        co.extend(sum(taylor[j]*comb(k,j)/comb(m,j)for j in range(k+1))for k in range(m+1))
    return min(co)
def pressure(d,y,L,lam='.999989'):
    # h >= G+min(G,(G-sd)/c,(G-cd)/s), G=λ(1+u)/(1+u²).
    d,y,L,h=map(F,[d,y,L,lam])
    polys=[[2*h-y,2*h,-y],[2*h-y,2*h-2*d,0,-2*d,y],
           [h-d,3*h-2*y,3*h,h-2*y,d]]
    # Third: h(1+u)(1+u)^2 - d(1-u^4) - 2yu(1+u^2)
    return [pos_bert(p,L,F('.415'))for p in polys]

M=10**6
def rnd(z):
    x=((z.l+z.h)*M+K)//(2*K)
    assert max(abs(z.l*M-K*x),abs(z.h*M-K*x)) < K
    return x
def floor(z):return z.l*M//K
def normal(t):
    c,s=cs(t)
    return rnd(c),rnd(s)

import tempfile,subprocess
def table(Q,paid,guard,turn):
    n=64
    ids=[j for j in range(len(Q))if j not in paid]
    angles=[pi2*k/n for k in range(-n//2,n//2)]
    radfree=pi2/(2*n)
    assert sm(radfree,'.012272')
    def r(a,d):
        z=abs(a)
        if z.h>pi2.l//2:z=abs(pi2-z)
        assert z.h<=pi2.h//2+100
        return pt('.5')+H(I(max(0,(z-d).l)))
    dr=rat(F(turn,M))
    out=[f'{n} {len(ids)}']
    for a in angles:
        out.append('%d %d %d'%(*normal(a),floor(H(a))-13000))
    out.append(' '.join(str(floor(r(pi2*k/n,2*radfree))-48) for k in range(n//2+1)))
    for j in ids:
        x,y,t=Q[j]
        assert sm(abs(t),'.8') and sm(max((abs(x),abs(y)),key=lambda z:z.h),'17')
        out.append('%d %d %d %d %d %d'%(rnd(x),rnd(y),*normal(t),guard,turn))
        out.append(' '.join('%d %d'%(floor(r(t-a,dr+radfree))-48,floor(r(t-a,dr+radfree))-48) for a in angles))
    return '\n'.join(out)+'\n'

rd=[24,29,5,15,16,23,27,28]; south=[79,86,40,48]
def fixture(reset):
    b=(W-pt('.000007')-pt('16.772168302260265'))/2
    B=[(x+b,y+b,t) for x,y,t in Q]
    for j in range(172,176):B[j]=(B[j][0],B[171][1]+j-171,pt(0))
    for j,d in [(87,2),(91,1)]:B[j]=(B[94][0],B[94][1]-d,pt(0))
    if reset:
        for j in (31,32):B[j]=(B[j][0],B[175][1]+(j-29),pt(0))
        B.append((B[31][0],B[175][1]+1,pt(0)))
    c,s=e(18)
    x=B[32][0]-(1+c+s)/2
    B[18]=(x,B[20][1]+(s*(x-B[20][0])-1)/c,Q[18][2])
    return B


def scaled(R):
    def mid(x):return F(x.l+x.h,2*K)
    rows=[]
    for x,y,t in R:
        rows.append((repr(float(mid(x*pt('1.0000002')+pt('.000001')))),repr(float(mid(y*pt('1.0000002')+pt('.000001')))),repr(float(mid(t)))))
    return rows
def released(t='.0038',dy='.00096',x='.00191',angle=-1):
    B=[(xx,yy+(pt(dy) if big(yy,9) else pt(0)),a)for xx,yy,a in Q]
    for j in [114,105,104,109,110,115]:
        xx,yy,a=B[j]
        B[j]=(xx+2*pt(x),yy+(pt('.00056') if j==115 else pt(0)),a)
    xx,yy,a=B[175];B[175]=(xx+pt(x),yy+pt(x),angle*pt(t))
    return scaled(B)


def held(reset):
    A=fixture(reset)
    ids=[i for i in range(len(A))if i not in (24,79) and (not reset or i!=29)]
    return ids,scaled([A[i]for i in ids])


def proofs():
    vals,nodes,pairs=make()
    assert sm(vals['dxmax'],'.773209') and sm(vals['dymax'],'2.0258')
    assert sm(vals['branch_dxmax'],'.773213') and sm(vals['branch_dymax'],'1.972774')
    assert sm(vals['y31max'],'9.565969')
    assert big(vals['northcut_Linf24'],'.069749')
    # No off-angle failure claim at t=0. The south-cut all-angle case
    # uses λ and an h below 2λ, so axial and onset cases both count.
    cases=[('.7753','2.0258','.059'),('.773209','2.01338','.02965'),('.894','1.999978','0')]
    polynomial={}
    for d,y,u in cases:
        m=pressure(d,y,u)
        assert min(m)>=0 and (u=='0' or min(m)>0)
        polynomial[u]=dict(dx=d,threshold=y,lower=[str(j)for j in m])
    assert sm(pt('.894'),'.999989')
    assert sm(pt('.773209')+pt('.002'),'.7753')
    assert sm(pt('.773213')+pt('.12'),'.894')
    # Any t≥.0593 under the nominal x interval forces ≥.01021 descent.
    drop=Q[174][1]+pt('2.01338')-vals['y31max']
    assert big(drop,'.01021')
    return dict(roles=nodes,loads={k:[v.l,v.h]for k,v in vals.items()},
                min_drop_at_0593=drop.l,projections=pairs,bernstein=polynomial)

def physical_report(rows):
    b=physical(rows,'16.77317459305204')
    b['hash']=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    return b

def controls():
    out={}
    out['padded']=physical_report(scaled(Q))
    out['paid']=physical_report(released())
    def fail(q,i,j):
        a,b=[tuple(map(rat,q[k]))for k in (i,j)]
        h=distance(a,b)[1]
        assert h<0
        return h
    out['flip_gap_upper']=fail(released(angle=1),175,31)
    unpaid=released()
    x,y,a=unpaid[115]
    unpaid[115]=(x,scaled(Q)[115][1],a)
    out['unpaid_gap_upper']=fail(unpaid,115,97)
    return out

def resets():
    out={}
    with tempfile.TemporaryDirectory(dir=here)as wd:
        binary=Path(wd)/'verify'
        subprocess.run(['g++','-std=c++17','-O3','-fsanitize=signed-integer-overflow','-fno-sanitize-recover=all',
                        str(here.parent/'astra63_birthbound265/verify.cpp'),'-o',binary],check=True)
        for reset in (False,True):
            B=fixture(reset);ids,q=held(reset)
            assert len(ids)==len(q)==262
            h=[i for i in range(len(B))if i not in rd+south]
            assert len(h)==252+reset and set(h)<=set(ids)
            err=max(abs(rat(x)-y).h for i,r in zip(ids,q)for x,y in zip(r,B[i]))
            assert err<K//100000
            retained=[tuple(map(rat,r))for i,r in zip(ids,q)if i in rd+south]
            codes=[sum(big(r[1],t)for t in ['8','11.2'])for r in retained]
            assert [codes.count(k)for k in range(3)]==[3,4,3-int(reset)]
            physical_ctl=physical_report(q)
            raw=table([(y,x,-a)for x,y,a in B],rd+south,50000,50000)
            updates=[]
            # Swap x,y, taking a to -a modulo π/2. All cells in the
            # checker cover a slight enlargement W=16.777 > 16.773175.
            for l,r,t in [(500000,8000000,5),(8000000,11200000,6),(11200000,16277000,4-int(reset))]:
                args=f'40000 {t} '+raw+f'{l} {r}\n'
                z=subprocess.run([binary],input=args,text=True,capture_output=True,check=True)
                w=z.stdout.split();ans={k:int(v)for k,v in zip(w[::2],w[1::2])}
                assert ans['unresolved']==0
                updates.append(dict(y=[l,r],upper=t-1,**ans))
            cap=len(h)+sum(i['upper']for i in updates)
            assert cap==264
            out['switched' if reset else 'held']=dict(upper=cap,slots=len(h),cuts=updates,
                    actual=physical_ctl,returns=[codes.count(k)for k in range(3)],err=err)
    return out

def main():
    report=dict(pins=pins,seed=0,stochastic=False,scale=K,material='16.77317459305204',
                load=proofs(),control=controls(),reset=resets())
    out=Path(sys.argv[1])if len(sys.argv)>1 else here/'receipt.json'
    out.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(report['control'])
    print(report['reset'])
    c=resource.getrusage(-1)
    print(sha(out),'CPU seconds',time.process_time()+c.ru_utime+c.ru_stime,
          'peak KiB',max(resource.getrusage(0).ru_maxrss,c.ru_maxrss))
if __name__=='__main__':main()

