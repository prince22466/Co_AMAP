"""Independent exact rational seam SAT, finite area gate and pinned witnesses."""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter,defaultdict
import argparse,hashlib,json,itertools,math
import numpy as np
from . import seam,finite
from ..ultra_318.strike import V20,verts,intra,validate
from ..ultra_58_crossweave.receipt import audit as physical
def hashf(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def independent_phase(Q,k):
    t,u,d=Q
    # Find one integer-index tile in the requested signed normal
    # layer, without using the main sweep's extended-gcd phase.
    for m in range(t):
        if (k-u*m)%t==0:
            n=(k-u*m)//t
            return F(t*m-u*n,d)%d
    raise ArithmeticError(Q)
def ss(A,B,s,h):
    p,q,d=A;r,t,e=B
    dxlim=finite.supp(A)+finite.supp(B); P=math.gcd(d,e);n=0;bad=0;touch=0
    kappa=(1+F(abs(p*r+q*t)+abs(p*t-q*r),d*e))/2
    for i in range(max(0,math.floor((dxlim-h)*d)+1)):
        for j in range(max(0,math.floor((dxlim-h-F(i,d))*e)+1)):
            y=h+F(i,d)+F(j,e)
            z=(independent_phase(A,i)-independent_phase(B,-j)-s)%P
            for k in range(math.ceil((-dxlim-z)/P),math.floor((dxlim-z)/P)+1):
                x=z+k*P
                M=max(abs(F(p*x+q*y,d)),abs(F(-q*x+p*y,d)),abs(F(r*x+t*y,e)),abs(F(-t*x+r*y,e)))
                n+=1;bad+=M<kappa;touch+=M==kappa
    return dict(test_pairs=n,overlap=bad,touch=touch)

def lower(q,L):
    # Each collar is disjoint when the nominal seam Y is in [L/4,3L/4],
    # even using any h through 2.5 and either grain's worst wall phase.
    fr=F(L);d=q['A'][2];e=q['B'][2];A=q['A'];B=q['B'];T=q['physical_period']
    for U in (A,B):assert fr/4>=F(5,4)+3*finite.supp(U)+F(1,U[2])
    seamw=math.floor(fr/T)*T*F(q['waste_per_length']['exact'])
    wallA=math.floor(fr/d)*F(A[0]+abs(A[1])-1,2)
    wallB=math.floor(fr/e)*F(B[0]+abs(B[1])-1,2)
    return seamw,wallA,wallB
def rebuild(q,r):
    A=tuple(q['A']); B=tuple(q['B']); L0=F(r['L']); L=L0-finite.PAD
    h=F(q['h']['exact']);s=F(q['phase']['exact']);P=F(q['physical_period']);X=F(r['tx']);Y=F(r['ty'])
    H=[];g=2.1e-7
    for Q,flag in ((A,True),(B,False)):
        C=finite.tiles(Q,flag,L,h,s,P,L/4,3*L/4)
        R=[(float(x+X+finite.PAD/2),float(y+Y+finite.PAD/2),math.atan2(Q[1],Q[0]))
           for a,b,c,d,x,y in C if a<=X<=b and c<=Y<=d]
        H.append(R)
    assert list(map(len,H))==r['counts']
    U=np.asarray(sum(H,[]))
    U[:,:2]=(U[:,:2]-float(L0)/2)*(1+g)+float(L0)/2
    V=verts(U).reshape(-1,2);gap=intra(U)
    assert V.min()>0 and V.max()<float(L0) and gap>2.e-8,(q,r,gap,V.min(),V.max())
    return U,float(np.ptp(V,axis=0).max()),float(gap)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);args=p.parse_args();d=args.d
    P=d/'seams.json';Q=d/'finite.json'
    R=json.loads(P.read_text());J=json.loads(Q.read_text())
    assert len(R)==15 and len(J)==123  # 8×12 full size +3×9 compact
    assert hashf(Path('autoresearch/common/official_v20.ipynb'))==V20
    assert hashf(Path('submission_13.csv'))==finite.BASE
    assert hashf(d/'s13_details.csv')==finite.S13
    sat=[]
    for (j,q) in enumerate(R):
        A=q['A'];B=q['B'];s=F(q['phase']['exact']);h=F(q['h']['exact'])
        a=ss(A,B,s,h);b=ss(A,B,s,h-F(1,1000000))
        assert a['overlap']==0 and a['touch']>0,(j,a)
        if 0 in (A[1],B[1]) and A!=B:assert not q['saving_per_length']['float']
        sat.append(dict(j=j,exact=a,slightly_lower=b))
    S=defaultdict(list);areas=Counter();D=[];most=[-1.e9];n=0
    for a in J:
        q=R[a['j']];U,L,g=rebuild(q,a);n+=1
        a['actual_side']=L;a['gap']=g
        a['family_gain']=a['count']-a['straight']
        delta=a['own_side']-L
        if delta>most[0]:most=[delta,a['count'],L,a['own_side'],a['j']]
        if float(a['L'])>=20:
            W=lower(q,a['L']);cap=math.floor(F(a['L'])**2-sum(W))
            assert len(U)<=cap,(a,W)
            a['area_lower_terms']=[str(v) for v in W];a['area_cap']=cap
            areas['cannot_beat_matched_S13_capacity' if cap<=a['owned_capacity'] else 'area_unresolved']+=1
        S[a['L']].append(a)
    for L,V in S.items():
        dmax=max(V,key=lambda a:(a['count'],-a['actual_side']))
        u=[a for a in V if a['j'] in (10,11)]
        umax=max(u,key=lambda a:a['family_gain']) if u else None
        D.append(dict(L=L,best_count=dmax['count'],own=dmax['owned_capacity'],best_family_gain=max(a['family_gain'] for a in V),
                     minimum_sale_gap=dmax['owned_capacity']+1-dmax['count'],best_unequal=umax,max_area_cap=max(a.get('area_cap',0) for a in V)))
    # Formula-only positive controls: representative full scale unequal
    # pairs and one compact mixed-bearing regime, not a reserved count.
    A=max((r for r in J if r['j'] in (10,11) and float(r['L'])>=20),key=lambda a:a['family_gain'])
    B=max((r for r in J if r['j']==8 and float(r['L'])>=20),key=lambda a:a['family_gain'])
    out=d/'verified';out.mkdir(exist_ok=True)
    E=[]
    for a in (A,B):
        q=R[a['j']];U,L,g=rebuild(q,a);M=validate(out,U,len(U),float(a['L']))
        E.append(dict(case=a,audit=physical(out/M['file'],float(a['L']))))
    result=dict(seams_sha=hashf(P),finite_sha=hashf(Q),direct_rational_seams=sat,
               rows=n,area_outcomes=dict(areas),guard_min=min(a['gap'] for a in J),best_same_count_delta=most,
               widths=D,controls=E)
    (d/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('analytic area',dict(areas),'coordinate count',n,'nearest same-count',most,'controls',
         [(a['case']['count'],a['case']['straight'],a['audit']['side']) for a in E],flush=True)
    for q in D:print(q['L'],q['best_count'],q['own'],q['minimum_sale_gap'],q['best_family_gain'],flush=True)
if __name__=='__main__':main()
