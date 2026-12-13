"""Audit only the admitted n83 and the analytic n83-minus-skew control."""
from skew import *
import io
from autoresearch.common.score_official import verify
import pandas as pd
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
def control():
    # Nominal carrier side 7.5+3/sqrt(2). Three nine-member 45-degree
    # lanes: 27 diamonds, 55 uprights including the two shoulder seats.
    g=math.sqrt(.5);w=7.5+3*g;orient=math.pi/4
    q=[]
    for i,(x,y,a) in enumerate(raw[:82]):
        if i<52:
            x,y=[float(z)+L.l/K/2 for z in [x,y]]
            if i<21:x,y=round(x-.5)+.5,w-round(L.l/K-y-.5)-.5
            elif i<24:x,y=round(x-.5)+.5,round(y-.5)+.5
            else:x,y=w-round(L.l/K-x-.5)-.5,round(y-.5)+.5
            a=0
        elif i==52:x,y,a=w-.5,w-.5,0
        elif i<80:
            j,k=divmod(i-53,9)
            u=[3*g+.5,1+2*g,3*g+.5][j]+k
            v= g*(w-7)-1.5+[0,1,-1][j]
            if i==62:v=2*g
            x,y,a=g*(u-v),g*(u+v),orient
        else:
            X=(1+2*g+8.5+g-(w-.5)*g)/g
            Y=(3*g+9+g-(w-.5)*g)/g
            x,y,a=(X,w-.5,0)if i==80 else (w-.5,Y,0)
        q.append((repr((x-w/2)*(1+3.e-8)),repr((y-w/2)*(1+3.e-8)),repr(float(a))))
    return q
def sat_check(rows,box):
    ctr=[(rat(x),rat(y))for x,y,t in rows];t=[rat(a)for x,y,a in rows]
    low=min((box/2-abs(x)-H(t[i])).l for i,xy in enumerate(ctr)for x in xy)
    assert low>=0
    import itertools
    m=K; pairs=0
    for i,j in itertools.combinations(range(len(rows)),2):
        pairs+=1
        g=diff(ctr[j],ctr[i]);k=pt('.5')+H(t[i]-t[j])
        d=max((abs(dot(vec(a,b),g))-k).l for a in [t[i],t[j]]for b in (0,1))
        m=min(m,d)
    assert m>0
    drift=[sum((abs(x+box/2-y).h)**2 for x,y in zip(c,P[i]))for i,c in enumerate(ctr[:82])]
    assert max(drift)<scalar('.04')**2
    return dict(pairs=pairs,min_pair_K=m,min_wall_K=low,side_box_K=box.h,max_drift_squared_K2=max(drift))
def run(out,write):
    q=control();assert len(q)==82 and sum(float(a)!=0 for x,y,a in q)==27
    cert=audit(q)
    assert all(v['side'] and float(v['side'])<9.621321 for v in cert.values())
    original=audit(raw)
    assert original['decimal']['side']and abs(float(original['decimal']['side'])-9.63475764863109)<1.e-10
    receipt=dict(source=source,K=K,n83=original,minus_skew=cert,guards=sat_check(q,pt('9.621321')))
    f=io.StringIO();w=csv.writer(f,lineterminator='\n');w.writerow(['source_label','x','y','angle'])
    w.writerows((i,*z)for i,z in enumerate(q))
    for name,obj in [('audit.json',json.dumps(receipt,sort_keys=True,indent=2)+'\n'),('without_skew.csv',f.getvalue())]:
        if write:(out/name).write_text(obj)
        else:assert (out/name).read_text()==obj
    print(receipt)
if __name__=='__main__':run(Path(sys.argv[1]),'--write'in sys.argv)

