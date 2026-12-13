"""Independent finite certificate replay via squared norm support and rational sqrt(37) bounds."""
import csv,gzip,hashlib,io,itertools,json,math,sys
from fractions import Fraction as F
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
iv=mp.iv;iv.dps=55;I=iv.mpf;W=F(171,20);ROOT=Path(__file__).resolve().parent
def need(k,m):
    if not k:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
M=10**22;rt=math.isqrt(37*M*M);need(rt*rt<37*M*M<(rt+1)**2,'sqrt bounds')
alo=171*rt-140*M;ahi=171*(rt+1)-140*M;aden=20*M
def fold(x):
    t=x%1;need(t!=0 and t!=F(1,2),'cusp');return (2*t,1) if t<F(1,2)else(2-2*t,-1)
def reg(i,j):
    P=[]
    for k in range(90):
        t=F(k,90)+(F(j)+F(1,8))/(7*90);u=(F(i)+F(1,4))/29; x,ex=fold(u+6*t);y,ey=fold(t);P.append((x,y,ex*ey))
    d=math.lcm(*(z.denominator for p in P for z in p[:2]));return [(int(x*d),int(y*d),s) for x,y,s in P],d
def axes(s):return ((6,s),(-s,6))
def support(n,s):return sum(abs(n[0]*t[0]+n[1]*t[1]) for t in axes(s))
def test(P,d,ar):
    # Independent verifier uses a common-direction list and no "37 or 42" shortcut.
    g=[0]*90;C={}
    for s,t in ((1,1),(1,-1),(-1,1),(-1,-1)):
        C[s,t]=[(nx,ny,(support((nx,ny),s)+support((nx,ny),t))*d*aden)for nx,ny in set(axes(s)+axes(t))]
    for a,b in itertools.combinations(range(90),2):
        x,y,s=P[a];u,v,t=P[b]
        if ar=='fixed':s=t=1
        bounds=[(2*abs(nx*(x-u)+ny*(y-v)),rhs)for nx,ny,rhs in C[s,t]]
        if any(alo*z>rhs for z,rhs in bounds):continue
        need(all(ahi*z<rhs for z,rhs in bounds),'unresolved overlap');g[a]|=1<<b;g[b]|=1<<a
    return g
def routes(data):
    out={}
    for key,pr in [('raw',None),('round_trip','round_trip'),('default',None)]:
        src=data if key=='raw'else pd.read_csv(io.StringIO(data),float_precision=pr).to_csv(index=False);r=list(csv.DictReader(io.StringIO(src)))
        _,_,side,msg=metric(len(r),r);need(msg=='ok','metric '+msg)
        p=[(I(z['x']),I(z['y']),iv.cos(I(z['angle'])),iv.sin(I(z['angle'])))for z in r]
        gaps=[]
        for (x,y,c,s),(X,Y,C,S)in itertools.combinations(p,2):
            v=[]
            for a,b in ((c,s),(-s,c),(C,S),(-S,C)):
                cur=abs((x-X)*a+(y-Y)*b)
                for cc,ss in ((c,s),(C,S)):cur-=(abs(cc*a+ss*b)+abs(-ss*a+cc*b))/2
                v.append(cur.a)
            gaps.append(max(v))
        low=min(gaps);need(low>0,'unproven physical output');out[key]={'side':side,'min_SAT_separation_lower_1e13':int((low*10**13).a)}
    return out
def reference(f,counts):
    need(sha(f.read_bytes())=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13 hash')
    rs={n:[] for n in counts}
    with f.open() as z:
        header=z.readline()
        for line in z:
            # S13 is streamed in increasing n. Inspect only n; never parse target poses.
            n=int(line.split(',',2)[1])
            if n>max(counts):break
            if n in rs:rs[n].append(next(csv.DictReader([header,line])))
            if all(len(rr)==k for k,rr in rs.items()):break
    out={}
    for n,rr in rs.items():
        if not rr:out[n]=str(math.ceil(math.sqrt(n)));continue
        need(len(rr)==n,'source count');_,_,side,msg=metric(n,rr);need(msg=='ok',msg);out[n]=side
    return out
def audit(f):
    r=json.loads((ROOT/'orbit_receipt.json').read_text())
    need(r['gate']=='closed-no-register-at-66','incomplete threshold')
    ctrl=r['fixture'];P,d=reg(0,0);go=test(P,d,'orbit');gf=test(P,d,'fixed');a,b=ctrl['negative_leg_labels'];need(not(go[a]>>b)&1 and (gf[a]>>b)&1,'negative control');a,b=ctrl['positive_leg_labels'];need(not(go[a]>>b)&1 and not(gf[a]>>b)&1,'positive control')
    refs=reference(f,{r[ar]['best_lower']for ar in ('orbit','fixed')});O={}
    for arm in ('orbit','fixed'):
        raw=gzip.decompress((ROOT/(arm+'.json.gz')).read_bytes());need(sha(raw)==r[arm]['register_data_sha256'],'certificate bytes');rows=json.loads(raw)
        need([v['register']for v in rows]==[list(x)for x in itertools.product(range(29),range(7))],'all registers')
        UB=[];LB=[];nonadj=[];paircount=0
        for line in rows:
            i,j=line['register'];P,d=reg(i,j);g=test(P,d,arm)
            c=line['clique_cover'];m=line['matching'];ind=line['lower_labels']
            need(sorted(sum(c,[]))==list(range(90)) and all((g[a]>>b)&1 for group in c for a,b in itertools.combinations(group,2)),'not conflict clique cover')
            need(len(set(sum(m,[])))==2*len(m)and all((g[a]>>b)&1 for a,b in m),'bad matching')
            need(len(set(ind))==len(ind)and all(not((g[a]>>b)&1)for a,b in itertools.combinations(ind,2)),'not independent')
            paircount+=90*89//2
            need(line['upper']==min(len(c),90-len(m)) and line['lower']==len(ind)and line['threshold_solver']=={},'reported cap')
            LB.append(len(ind));UB.append(line['upper']);nonadj.append(sum(min(abs(a-b),90-abs(a-b))>1 for a,b in m))
        n=max(LB);need(n==max(UB)==r[arm]['best_lower']==r[arm]['best_upper'],'finite max is not tight')
        i,j=r[arm]['best_witness_register'];ind=rows[i*7+j]['lower_labels'];P,d=reg(i,j);data=(ROOT/(arm+'.csv')).read_bytes()
        need(sha(data)==r[arm]['witness_sha256'],'witness bytes');zs=list(csv.DictReader(io.StringIO(data.decode())))
        need(len(zs)==len(ind)==n,'witness length');h=7/(2*iv.sqrt(I(37)));B=I('8.550')-2*h
        for v,(lab,z)in enumerate(zip(ind,zs)):
            need(int(z['square_id'])==v,'id');x,y,s=P[lab]
            t=I(z['angle']);sa=s if arm=='orbit'else 1
            need(abs(I(z['x'])-(h+B*x/d))<I('1e-14') and abs(I(z['y'])-(h+B*y/d))<I('1e-14') and abs(iv.cos(t)-6/iv.sqrt(I(37)))<I('1e-15')and abs(iv.sin(t)-sa/iv.sqrt(I(37)))<I('1e-15'),'non-family witness')
        checked=routes(data.decode());need(all(F(v['side'])>F(refs[n]) for v in checked.values()),'inspect positive offer')
        O[arm]=dict(all_registers=203,all_pair_signs_recomputed=paircount,finite_family_optimum=n,smallest_nonconsecutive_matching_size=min(nonadj),
                   largest_nonconsecutive_matching_size=max(nonadj),certificate_count=203,own_S13_side=refs[n],physical_witness=checked)
    fx=(ROOT/'fixture.csv').read_text();frows=list(csv.DictReader(io.StringIO(fx)));need(len(frows)==2,'fixture count')
    sites,den=reg(0,0);h=7/(2*iv.sqrt(I(37)));B=I('8.550')-2*h
    for z,lab in zip(frows,ctrl['negative_leg_labels']):
        qx,qy,sign=sites[lab];t=I(z['angle'])
        need(abs(I(z['x'])-(h+B*qx/den))<I('1e-14') and abs(I(z['y'])-(h+B*qy/den))<I('1e-14') and abs(iv.sin(t)-sign/iv.sqrt(I(37)))<I('1e-15'),'fixture identity')
    return dict(S13_source_only_for_final_own_count_scalar=sorted(refs),not_a_continuous_phase_bound=True,physical_score_offers=0,fixture_physical=routes(fx),arms=O)
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
