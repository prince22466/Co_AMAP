"""Analytic one-slip ablation on the n794 support subset; no donor or fitting."""
from wall import *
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
def generate():
    # Held width, moving the right fan by a single diagonal translation.
    w=28.681107141180640;eps=.00501
    dx=(1+math.tan(A.l/K))*eps+.00010
    slip=dx+eps/math.tan(B.l/K)
    q={}
    for i in sorted(allroles):
        x,y,a=map(float,raw[i]);x+=9.97231575e-9;y+=9.97231575e-9
        if i in front or i in top132 or i==312:x-=eps;y-=eps
        if 199<=i<=202:x+=eps-dx;y+=eps
        if 203<=i<=207:x+=eps-slip
        if i in top207:y-=eps
        if i in high[:9]:y=w-eps-18.5
        if i in left[:8]:
            y=w-eps-19.5
            if i<296:x-=slip
        # Strict margin on the detached endpoint only.
        q[i]=(repr((x-(w-eps)/2)*(1+3.e-8)),repr((y-(w-eps)/2)*(1+3.e-8)),raw[i][2])
    return q,slip
def check(q):
    p={i:(rat(x),rat(y))for i,(x,y,a)in q.items()}
    T={i:rat(a)if i!=312 else rat(a)-span('1.57079632679489','1.57079632679490')for i,(x,y,a)in q.items()}
    result=[];face={}
    for i,j in itertools.combinations(p,2):
        gap=pt('.5')+H(T[i]-T[j]);d=diff(p[j],p[i])
        z=[abs(dot(vec(t,k),d))-gap for t in (T[i],T[j])for k in (0,1)]
        result.append((i,j,max(x.l for x in z),max(x.h for x in z)))
        if (i,j)==(293,311):
            assert sm(z[0],0)and big(z[1],0)
            face=dict(x=z[0].h,y=z[1].l)
    bad=[t for t in result if t[2]<=0]
    assert len(bad)==1 and bad[0][:2]==(295,296) and bad[0][3]<0
    assert min(min((M/2-abs(x)-H(T[i])).l for x in r) for i,r in p.items())>0
    return dict(pairs=len(result),held_conflict=bad[0],ablation_min_gap=min(g for i,j,g,h in result if 296 not in (i,j)),
                switched_293_311=face,K=K)
def run(out,write):
    q,slip=generate()
    label=[i for i in q if i!=296]
    assert len(label)==99
    rows=[q[i]for i in label]
    local=audit(rows)
    assert all(v['side'] and float(v['side'])<28.676107141 for v in local.values())
    original=audit(raw)
    assert original['decimal']['side']and abs(float(original['decimal']['side'])-28.681107141180640)<1.e-10
    receipt=dict(source=source,active_labels=label,slip=slip,subset=local,incumbent=original,guards=check(q))
    text=json.dumps(receipt,sort_keys=True,indent=2)+'\n'
    f=io.StringIO();w=csv.writer(f,lineterminator='\n');w.writerow(['source_label','x','y','angle'])
    w.writerows((i,*q[i])for i in label)
    for name,obj in [('audit.json',text),('support_minus296.csv',f.getvalue())]:
        if write:(out/name).write_text(obj)
        else:assert (out/name).read_text()==obj
    print({k:v for k,v in receipt.items()if k!='active_labels'})
if __name__=='__main__':run(Path(sys.argv[1]),'--write'in sys.argv)

