"""No optimizers: exact lower bounds from the saved nonnegative weights."""
from fractions import Fraction as F
import csv, io, json, hashlib, sys, math
from decimal import Decimal
from pathlib import Path
import numpy as np
from transfer_patch import verify

Q=10**14
N=500
W=1000
TARGET=F('22.842134851048567')
GIVE=F('22.84313484')
sha=lambda b:hashlib.sha256(b).hexdigest()

def basis(x):
    # For |x|<=2 Taylor degree 24, both remainders <= 2^25/25!.
    assert abs(x)<=2 and F(2**25,math.factorial(25))<F(1,2*Q)
    m,d=x.numerator,x.denominator
    den=math.factorial(24)*d**24
    num=[0,0]
    for k in range(25):
        num[k%2]+=(-1)**(k//2)*m**k*d**(24-k)*(math.factorial(24)//math.factorial(k))
    # Each coordinate rounded to nearest, total approximation error <1/Q.
    return tuple((2*n*Q+den)//(2*den) for n in num)

def certificate(x,d,g,axes,den,weights):
    # Cover all retained signed inequalities; no assumption on omitted ones.
    ii,jj=g['i'],g['j'];keep=np.delete(np.arange(len(ii)),d['indices']);count=len(keep)
    # nx,ny are exact binary64 rationals over a common denominator.
    # B multiplies all required supports by 2*Q*den; T twice the width coefficient.
    res=[0]*W;B=0;T=0;rows=[]
    def cap(i,nx,ny):
        c,s=axes[i]
        return abs(nx*c+ny*s)+abs(ny*c-nx*s)-2*(abs(nx)+abs(ny))
    for k,wt in zip(weights['nz'],weights['weight']):
        assert float(wt)>0
        # Any nonnegative integer multipliers give a valid lower bound.
        m=round(float(wt)*Q)
        if not m:continue
        k=int(k)
        if k<count:
            p=int(keep[k]);i,j=int(ii[p]),int(jj[p])
            assert p not in d['indices']
            nx,ny=x[p]
            for t,sg in ((i,1),(j,-1)):
                res[2*t]+=sg*m*nx;res[2*t+1]+=sg*m*ny
                B+=m*cap(t,nx,ny)
            rows.append(p)
        else:
            assert 0<=k-count<2*W
            t=(k-count)%W;sign=1 if k-count<W else -1
            res[t]+=m*sign*den
            T+=m
            B+=m*cap(t//2,den,0)
    # Every square center in a centered W<=24 box belongs to [-12,12]^2.
    # T/2 W + sum(res/den*centers) >= B / (2Q den).
    assert T>0
    charge=24*Q*sum(abs(a) for a in res)
    L=F(B-charge,Q*den*T)
    assert L>GIVE>TARGET
    return dict(bound_num=str(L.numerator),bound_den=str(L.denominator),decimal_floor_12=L.numerator*10**12//L.denominator,
                support_rows=rows,charge=float(F(charge,Q*den*T)))

def exact_v20(o,record):
    b=(o/record['file']).read_bytes()
    assert sha(b)==record['sha']
    v=verify(b,N)
    assert all(t['reason']=='ok' and t['side']==record['routes'][n]['side'] for n,t in v.items())
    rr=list(csv.DictReader(io.StringIO(b.decode())))
    assert len(rr)==500 and all(int(t['square_id'])==k and int(t['n'])==500 for k,t in enumerate(rr))
    return rr

def check_direct(rows):
    # Independently build corners, then project all vertices onto all four axes.
    v=np.array([[float(r[j])for j in ('x','y','angle')] for r in rows])
    z=np.exp(1j*v[:,2])
    c=v[:,0]+1j*v[:,1]
    vertex=c[:,None]+z[:,None]*np.array([.5+.5j,.5-.5j,-.5-.5j,-.5+.5j])
    i,j=np.triu_indices(500,1)
    best=np.full(i.shape,-np.inf)
    for u in (z[i],1j*z[i],z[j],1j*z[j]):
        t=vertex[i]*u.conj()[:,None];q=vertex[j]*u.conj()[:,None]
        best=np.maximum(best,np.maximum(t.real.min(1)-q.real.max(1),q.real.min(1)-t.real.max(1)))
    assert np.min(best)>0
    return dict(total=len(i),min_gap=float(np.min(best)))

def main(o):
    s=json.loads((o/'source.json').read_text());r=json.loads((o/'result.json').read_text())
    assert s['board']==r['board']=='8ec68169def9b731d68d4931e99a6016c900549d'
    assert s['plan']==sha(Path(__file__).with_name('PLAN.md').read_bytes()) and F(r['gate'])==TARGET
    assert r['counts']==dict(direct=1,drop=12,restored=0,apex=0)
    g=np.load(o/'graph.npz')
    den=max(float(t).as_integer_ratio()[1]for t in g['old'].ravel())
    x=[tuple(int(F(float(o))*den)for o in line)for line in g['old']]
    assert all(F(a,den)==F(float(b))for l,z in zip(x,g['old'])for a,b in zip(l,z))
    evidence=dict(direct=check_direct(exact_v20(o,r['direct']['checked'])),certificates={})
    assert len(r['cases'])==12
    for route in ['raw','start']:
        rr=exact_v20(o,s[route]);ax=[basis(F(a['angle']))for a in rr]
        if route=='start':
            # Verify the retained direction and signed separation at the guarded source.
            xy=[tuple(F(r[t])for t in ('x','y')) for r in rr]
            for k,(i,j) in enumerate(zip(g['i'],g['j'])):
                nx,ny=x[k]
                H=0
                for tile in (i,j):
                    c,sn=ax[tile]
                    H+=abs(c*nx+sn*ny)+abs(c*ny-sn*nx)+2*(abs(nx)+abs(ny))
                assert 2*Q*(nx*(xy[i][0]-xy[j][0])+ny*(xy[i][1]-xy[j][1]))>=H
        certs={}
        for idx,c in enumerate(r['cases']):
            h,t=divmod(idx,6)
            chosen=[a['row'] for a in s['ranks'][5*h:5*h+5]]
            assert c['indices']==(chosen if t==5 else [chosen[t]])==c['drop']['indices']
            assert 'restored' not in c and c['apex']==[]
            d=c['drop']
            certs[c['name']]=certificate(x,d,g,ax,den,np.load(o/(d['tag']+'.npz')))
        evidence['certificates'][route]=certs
    a,b=(set(certs[f'arm{h}_5']['support_rows']) for h in range(2))
    evidence['joint']=dict(selected_rows=len(a),control_rows=len(b),intersection=len(a&b),
       cross_used=[[z['pair']for z in s['ranks'] if z['row'] in bag]for bag in (a,b)])
    raw=(json.dumps(evidence,indent=2)+'\n').encode()
    file=o/'audit.json'
    if file.exists(): assert file.read_bytes()==raw
    else:file.write_bytes(raw)
    print(evidence['direct'],evidence['joint'])
    print('lowest conservative 12-digit floor (x1e12)',min(t['decimal_floor_12'] for group in evidence['certificates'].values() for t in group.values()))
if __name__=='__main__':main(Path(sys.argv[1]))
