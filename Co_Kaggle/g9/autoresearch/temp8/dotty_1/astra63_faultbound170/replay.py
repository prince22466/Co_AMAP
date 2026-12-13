"""n171: charged gap signatures and the redesigned throat. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib
import subprocess,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from verifier import K,cs,rat,pt,F,H,sm,I,big,pi2,endpoints,table,rows171,reference,redesigned
assert __debug__
def sha(f):return hashlib.sha256((Path("submissions")/f if f=="submission_13.csv" else Path(f)).read_bytes()).hexdigest()
pins={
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


gate='13.53053390593275'
def physical(rows,width=gate,centered=False):
    n=len(rows)
    data=[tuple(map(rat,p))for p in rows]
    assert all(sm(abs(a),'1.49')for x,y,a in data)
    W=pt(width);wall=gap=10*K
    for i,(x,y,a)in enumerate(data):
        h=H(a)
        if centered:x,y=x+W/2,y+W/2
        wall=min(wall,(x-h).l,(y-h).l,(W-x-h).l,(W-y-h).l)
        for e in data[:i]: gap=min(gap,distance(data[i],e)[0])
    assert min(wall,gap)>0,(wall,gap)
    routes=audit(rows)
    assert all(v['why']=='ok'and F(v['side'])<F(width)for v in routes.values())
    signs=[sum(F(a)<0 for x,y,a in rows),sum(F(a)>0 for x,y,a in rows)]
    return dict(n=n,v20=routes,min_raw_gap=gap,wall=wall,scale=K,pairs=n*(n-1)//2,negative_positive=signs,upright=n-sum(signs))







from decimal import Decimal as D, localcontext
M=10**6
front6=list(range(10,16));rear6=list(range(30,36));missing=list(range(16,20));anchors=front6+rear6
source=rows171()
def record(j):return tuple(source[j][k]for k in ('x','y','angle'))
def calibration():
    assert len(source)==171
    A=anchors+missing
    assert set(i for i in range(171)if F(record(i)[2]))==set(A+[i+36 for i in A])
    Q=reference()
    for i in A:
        x,y,t=Q[i];X,Y,T=Q[i+36]
        assert sm(abs(X-y)+abs(Y-x)+abs(t+T),'1e-12')
        assert sm(abs(cs(t)[0]-pt('.8'))+abs(cs(t)[1]-pt('.6')),'1e-12')
    ans=physical([record(i)for i in range(171)],'13.571430',True)
    assert ans['upright']==139
    return ans
def changed(put_back):
    # Positive control for the geometry of the support alone, never 170.
    out=[]
    with localcontext()as ctx:
        ctx.prec=50
        for i in anchors+(missing if put_back else []):
            x,y,t=map(D,record(i))
            x-=D('.0985');y-=D('.2425')
            if i>=30:x+=D('.16');y+=D('.12')
            x*=D('1.0000002');y*=D('1.0000002')
            out.extend([(str(x),str(y),str(t)),(str(y),str(x),str(-t))])
    return physical(out,gate,True)
def third(returns):
    with localcontext()as ctx:
        ctx.prec=50
        R=[]
        A=redesigned()
        if returns:
            P=[(pt(x),pt(y),pt(0))for x,y in [('5.030527','6.5'),('4.030527','6.5'),('5.030527','7.5')]]
            A.extend(P+[(y,x,a)for x,y,a in P])
        for p in A:
            x,y,t=[D(a.l+a.h)/D(2*K)for a in p]
            R.append((str(D('.000001')+x*D('1.0000002')),str(D('.000001')+y*D('1.0000002')),str(t)))
    return physical(R)

def hash_obj(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def compile_exe(d,stem):
    f=Path(d)/stem
    subprocess.run(['g++','-O3','-std=c++17',str(here/(stem+'.cpp')),'-o',str(f)],check=True)
    return f

def scan(exe,ids=anchors,glide=0,step=5000,dx=6000,dt=2000,k=17,domain=(-100000,250000,-250000,250000),L=6765267,z=999500,compare=False):
    # The retained locations are decimal S13 values, plus integer
    # translations supplied here. Use upward-guarded probes throughout.
    assert glide%5==0
    assert 500000-2*dx>0
    assert all(abs(q)<2000000 for q in domain)
    p=' '.join(map(str,[len(ids),L,z,dx,dt,k,*domain,step,int(compare)]))+'\n'
    for i in ids:
        x,y,a=map(F,record(i))
        g=glide//5 if i>=30 else 0
        p+=f'{i} {round(x*M)+4*g} {round(y*M)+3*g}\n'
    r=subprocess.run([exe],input=p,text=True,capture_output=True,check=True)
    v=r.stdout.splitlines();count,wall=map(int,v[0].split())
    out=dict(cells=count,wall=wall)
    j=1;D=[]
    for name in (['coupled','uniform','pooled']if compare else['coupled']):
        m,pair,single,_,_=map(int,v[j].split());j+=1
        g=[list(map(int,q.split()))for q in v[j:j+m]]
        assert m>0 and all(len(t)==4+2*k for t in g)
        out[name]=dict(states=m,both=pair,one_direction=single,signature_hash=hash_obj(g))
        if name=='coupled':D=g
        j+=m
    assert j==len(v)
    return out,D


def cap(a,b):
 n=(len(a)-4)//2
 return min(min(x+y for x,y in zip(a[4:4+n],b[n+4:])),min(x+y for x,y in zip(b[4:4+n],a[n+4:])))
def joint(A,B):return max(cap(a,b) for a in A for b in B)
def pareto(A):
 out=[]
 for a in A:
  if any(all(x<=y for x,y in zip(a[4:],b[4:]))for b in out):continue
  out=[b for b in out if not all(x<=y for x,y in zip(b[4:],a[4:]))]+[a]
 return out

def grids(exe):
    assert sm(2*H(pt('.0005'))*pt('.9995'),1)
    ret={}
    for ids,label in [(anchors+missing,'whole'),(anchors,'middle_removed')]:
        for L in (6785715,6765267):
            a,A=scan(exe,ids,L=L,dx=0,dt=0,domain=(0,1,0,1),step=1,z=M,compare=True)
            assert joint(A,A)==a['coupled']['both']
            ret[label+'_'+str(L*2)]=a
    assert ret['whole_13571430']['coupled']['both']==139
    assert ret['whole_13530534']['coupled']['both']==124
    ret['range_no_glide']=scan(exe,compare=True)[0]
    # The two changed real chains have a positive 0.2 glide. The
    # microunit domain covers the padding by dx=3,dtheta=0.
    for ids,label in [(anchors,'changed_24'),(anchors+missing,'restored_32')]:
        ret[label]=scan(exe,ids,glide=200000,dx=3,dt=0,step=1,
                        domain=(-98500,-98499,-242500,-242499),compare=True)[0]
    # Finer glide cover. For every g use the nearest grid value
    # (step .005); max component error .002; leave .001 xy freedom.
    sweeps=[];D1=[];D2=[];D3=[]
    for g in range(-30000,210001,5000):
        s,A=scan(exe,glide=g,dx=3000,dt=1000,step=3000)
        sweeps.append([g,s]);D3+=A
        if g<=75000:D1+=A
        if g<=105000:D2+=A
    D1,D2,D3=map(pareto,(D1,D2,D3))
    caps=[joint(a,b)for a,b in [(D1,D3),(D2,D2),(D3,D3)]]
    assert caps==[137,137,138],caps
    ret['glide']=dict(cell_total=sum(e[1]['cells']for e in sweeps),digest=hash_obj(sweeps),
                     front_sizes=[len(v)for v in [D1,D2,D3]],caps=caps,full_front=D3,
                     comparisons=['low_all','mid_mid','all_all'])
    # Coarser, larger guard: even one of the eight previous middle
    # positions occupied (no rear translation) loses the needed slot.
    allA=[];blockchecks=[]
    for j in [None]+missing:
        F0=[];checks=[]
        for g in range(80000,210001,10000): # Glides <=.0775 excluded above.
            s,A=scan(exe,anchors+([j]if j else []),glide=g,dx=5000,dt=1000)
            F0+=A;checks.append(s)
        F0=pareto(F0)
        if j is None:allA=F0
        bound=joint(F0,allA)
        blockchecks.append(dict(extra=j,cells=sum(q['cells']for q in checks),digest=hash_obj(checks),
                               states=len(F0),joint=bound))
        if j:assert bound<=137
    ret['middle_reuse']=blockchecks
    return ret

def throat(exe):
    out=[]
    for paid,d,k in [([],70000,7),([19,22,50,53],30000,11),([19,22,50,53],70000,13)]:
        raw=endpoints()+f'500000 13035534 500000 13035534 60000 {k} '+table(redesigned(),paid,d,10000)
        r=subprocess.run([exe],input=raw,text=True,capture_output=True,check=True)
        words=r.stdout.split()
        assert words[::2]==['coarse','fine','refines','dfs','depth','cliques','exact','unresolved']
        stats=dict(zip(words[::2],map(int,words[1::2])))
        assert stats['unresolved']==0
        out.append(dict(released=paid,held=161-len(paid),xy=d,angle=10000,upper=161-len(paid)+k-1,
                        free_upper=k-1,stats=stats))
    return out

with tempfile.TemporaryDirectory()as d:
    c=calibration()
    res=dict(pins=pins,gate=gate,scale=M,source=c,changed24=changed(False),restored32=changed(True),
             redesigned161=third(False),paid167=third(True),charge=grids(compile_exe(d,'phase')),
             throat=throat(compile_exe(d,'throat')))
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(res,sort_keys=True,indent=2)+'\n')
print(sha(out))

