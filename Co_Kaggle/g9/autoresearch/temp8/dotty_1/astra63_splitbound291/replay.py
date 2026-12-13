"""Paired two-phase line and marker obstructions for the n291 split-panel chart. Run from temp8."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tempfile,subprocess,csv,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(here))
from fractions import Fraction as F
from itertools import product
import math
assert __debug__
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
pins={
    'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
    'autoresearch/common/official_v20.ipynb':'62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703',
    'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
    'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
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




M=1000000
material=F('17.53053390593282')
def slabs(h,W,ph):
    # Candidate floor transitions aid tightness. Only completeness is needed.
    r={0,M,2*M,W%M,W%M+M,M//2,M//2+M}
    for f in ph:
        for x in (h+f,W-h+f,-h-f,-W+h-f,h-f,W-h-f):
            r.update([x%M,x%M+M])
    s=sorted(r)
    return list(zip(s,s[1:]))
def cells(h,H,W,ph):
    z=[(a,b,c,d)for (a,b),(c,d)in product(slabs(h,W,ph),slabs(H,W,ph))if d<=M]
    assert sum((b-a)*(d-c)for a,b,c,d in z)==2*M*M
    return z

def chart(exe,W,ph,H,K,held,receiver):
    # lambda is an upper bound on |cos(theta)|+|sin(theta)| for each near-axis unit.
    scale=1+F(receiver,M)
    assert scale*material<F(W,M)
    # A rotated/translating core unit displaces a point by at most 3 held / sqrt(2).
    # In the original unscaled chart, remove 2 rho from each x+y or x-y support.
    rho=F(11*held,5*M)
    assert rho*rho*2>9*F(held,M)**2
    for length,B in [(5,H),(4,K)]:
        assert 2*(F(B,M)+2*rho)**2<length**2
    assert W-17*M<ph[0]<ph[1]<M
    assert max(ph[1]-ph[0],M-ph[1]+ph[0])<533000
    # sqrt(2)/2 - 1/2 > .207, 2*.326^2 < .25.
    assert 2*707**2<1000**2 and 8*326**2<1000**2
    hdr=(W,*ph,H,K)
    lines=[' '.join(map(str,hdr))]
    blocks=[]
    for h in (H,K):
        z=cells(h,H,W,ph)
        lines.append(str(len(z)));blocks.append(len(z))
        lines.extend(' '.join(map(str,r))for r in z)
    raw='\n'.join(lines)+'\n'
    s=subprocess.run([exe],input=raw,capture_output=True,text=True,check=True)
    stats={}
    refine=None
    names='charts min_max_loss min_triple min_sum min_max_axis_sum charts_at_49 triple_at_49 max_u_five max_u_291'.split()
    for line in s.stdout.splitlines():
        arm,*vals=line.split()
        if arm=='refine':
            refine=dict(zip('splits unresolved base triple intermediate_phase'.split(),map(int,vals)))
            continue
        assert len(vals)==len(names)
        stats[arm]=dict(zip(names,map(int,vals)))
    u=stats['joint'];d=stats['separate']
    if d['charts_at_49']==0:d['triple_at_49']=None
    assert u['min_max_loss']>=49 and u['triple_at_49']>=142
    assert u['max_u_five']<=240 and u['max_u_291']<=239
    assert d['min_max_loss']>=51 and u['min_max_axis_sum']>=97
    assert refine['unresolved']==0
    # Loss >=50 OR triple >=143, by complete binary refinement.
    assert sum(refine[k]for k in ('base','triple','intermediate_phase'))==u['charts_at_49']+refine['splits']
    # At tilt <=27 degrees, a line at offset .2665 still gives length >=1.
    t=F(27*22,180*7)
    z=1-t**2/2+t**4/24 + t-t**3/6+t**5/120
    assert (1+z-z*z)/2>F('0.2665')
    stats['refinement']=dict(**refine,max_u_five=239,n_at_most_five=289,
                             min_off_axis_291=7,min_over_27_deg_if_seven=4)
    return dict(W=W,phases=ph,H=H,K=K,held_guard=held,near_axis=receiver,
                scale=M,phase_blocks=blocks,hash=hashlib.sha256(raw.encode()).hexdigest(),stats=stats)

def fixed(A,B,H,K,ph,W):
    # Independent row-by-row check for the specified pair of centers.
    out=[];mk=[]
    for k in range(4):
        st=[];m=[0,0]
        for i in range(17):
            z=i*M+ph[k&1]
            q=[];n=17
            for (x,y),h in [(A,H),(B,K)]:
                if k>=2:x,y=y,x
                l=max(x+y-z-h,z+x-y-H);r=min(x+y-z+h,z+x-y+H)
                if l<r:
                    q.append((l,r))
                    for t in range(2):m[t]+=(r-ph[t]-1)//M-(l-ph[t])//M
            sx=0
            for l,r in sorted(q):
                assert l>=sx
                n-=(l-sx)//M;sx=r
            n-=(W-sx)//M;st.append(n)
        out.append(st);mk.append(m)
    i,j,p,q=counts=[sum(s)for s in out]
    assert mk[0][0]==mk[2][0] and mk[0][1]==mk[3][0] and mk[1][0]==mk[2][1] and mk[1][1]==mk[3][1]
    T=max(mk[0][0]+j+q,mk[0][1]+j+p,mk[1][0]+i+q,mk[1][1]+i+p)
    return dict(A=A,B=B,H=H,K=K,phases=ph,W=W,scale=M,loss_by_row=out,loss=counts,
                marker=mk[:2],triple=T,upper_u_five=min(289-max(counts),(867-T-5)//3))

def control():
    with source_csv.open()as f:
        rows=[tuple(r[h]for h in ('x','y','angle'))for r in csv.DictReader(f)if r['n']=='291']
    assert len(rows)==291
    orig=audit(rows)
    assert orig['decimal']['why']=='ok' and abs(F(orig['decimal']['side'])-F('17.53553390593282'))<F('1e-13')
    arm=[(f'{float(x)*1.0000002:.16f}',f'{float(y)*1.0000002:.16f}',a)for x,y,a in rows]
    cert=audit(arm)
    assert all(v['why']=='ok'and F(v['side'])<F('17.53555')for v in cert.values())
    def match(i):
        if 40<=i<65 or 105<=i<130:
            a,b=divmod(i-(40 if i<65 else 105),5)
            t=2.5+5/math.sqrt(8)+(0 if i<65 else 9)
            x=t+(a-b)/math.sqrt(2);y=t+(a+b-4)/math.sqrt(2)
            X,Y,T=map(float,rows[i])
            assert max(abs(x-X),abs(y-Y),abs(T-math.pi/4))<2e-8
        else:assert F(rows[i][2])==0
    for i in range(291):match(i)
    pts=[tuple(map(float,t))for t in arm]
    join=[];mg=wall=99
    for i,(x,y,a)in enumerate(pts):
        c,s=math.cos(a),math.sin(a);h=(abs(c)+abs(s))/2
        wall=min(wall,x-h,y-h,17.53555-x-h,17.53555-y-h)
        for j,(u,v,b)in enumerate(pts[:i]):
            e,f=math.cos(b),math.sin(b);X=x-u;Y=y-v
            sep=max(abs(X*c+Y*s),abs(X*s-Y*c),abs(X*e+Y*f),abs(X*f-Y*e))
            R=(1+abs(c*e+s*f)+abs(c*f-s*e))/2
            gap=sep-R;mg=min(gap,mg)
            if gap<1e-6 and (105<=i<=109 or 105<=j<=109):join.append([j,i])
    assert mg>1e-7 and wall>0
    for i in range(105,110):
        assert [i,i+5] in join
        if i<109: assert [i,i+1]in join
    assert any(a<105 and 105<=b<=109 for a,b in join)
    ref=fixed([4267767]*2,[13621320]*2,3535530,2828420,[535570,999980],17535550)
    assert ref['upper_u_five']>=241
    return dict(raw=orig,padded_1_0000002=cert,near_contacts_on_missing_edge=join,pairs=291*145,
                padded_min_sat_over_1e_7=True,reference_losses=ref)

ans=dict(material='17.53053390593282',pins=pins,control=control())
with tempfile.TemporaryDirectory()as tmp:
    exe=Path(tmp)/'verify'
    subprocess.run(['g++','-std=c++17','-O3',here/'verify.cpp','-o',exe],check=True)
    ans['wide_receivers']=chart(exe,17532300,[532500,999800],3533300,2826200,500,100)
    ans['wide_panels']=chart(exe,17530540,[531000,999540],3531030,2823920,1000,0)
ans['overlap']=fixed([4150415,4400440],[7380738,9630963],3533300,2826200,[532500,999800],17532300)
# The exact centered S13 control coordinates, rounded after 1.0001 expansion:
# A = 2.5+5/sqrt(8), B = A+9+1/sqrt(8).
def bracket(t,num,c):
    assert (t-1-c)**2*8 < num**2 < (t+1-c)**2*8
bracket(4268194,5*1000100,2500250)
bracket(13622682,6*1000100,11501150)
ans['registered']=fixed([4268194]*2,[13622682]*2,3533298,2826198,[532500,999800],17532300)
assert ans['overlap']['loss']==[54,45,45,52] and ans['registered']['loss']==[60,52,60,52]
out=Path(sys.argv[1])if len(sys.argv)>1 else here/'proof.json'
out.write_text(json.dumps(ans,sort_keys=True,indent=2)+'\n')
for k in ('wide_receivers','wide_panels'):print(k,ans[k]['stats'])
print(sha(out))

