"""Audit only the unchanged n260 source. Invalid parser channels are reported."""
from .bank import *
import io
import pandas as pd
from autoresearch.common.score_official import verify
def audit():
    f=io.StringIO();w=csv.writer(f);w.writerow(['x','y','angle']);w.writerows(raw);q=f.getvalue()
    r={'decimal':raw,'python_float_repr':[tuple(repr(float(a))for a in x)for x in raw]}
    for key,prec in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(io.StringIO(q),float_precision=prec).to_csv(index=False)
        r[key]=[tuple(a[h]for h in ('x','y','angle'))for a in csv.DictReader(io.StringIO(t))]
    cert={}
    for key,rows in r.items():
        n,score,loc,why=verify((260,rows));assert n==260
        cert[key]=dict(side=loc,why=why)
    # Check nominal roles against the admitted source, and raw lower-tip relief.
    proof=prove()
    pi2=span('1.57079632679489','1.57079632679490')
    for i in proof['active_labels']:
        av=rat(raw[i][2])
        if big(av,'.7854'):av-=pi2
        if sm(av,'-.7854'):av+=pi2
        assert av.l>=axis(i).l-10**7 and av.h<=axis(i).h+10**7,(i,av,axis(i))
    b=pi2-rat(raw[146][2]);cb,sb=cs(b)
    x=rat(raw[32][0])-Q(rat(raw[32][2]))
    y=rat(raw[32][1])-H(rat(raw[32][2]))
    assert sm(abs(y-4+(sb*(x-8)-pt(1))/cb),'.000001')
    cert['unchanged_geometry']={'n':260,'counter_lean_roles':proof['active_count'],
        'tip32_x_K':[x.l,x.h],'tip32_y_K':[y.l,y.h],'below_flat_K':(5-y).l,'K':K}
    return cert
if __name__=='__main__':
    f=Path(sys.argv[1])/'control.json';s1=json.dumps(audit(),sort_keys=True,indent=2)+'\n'
    if '--write'in sys.argv:f.write_text(s1)
    else:assert f.read_text()==s1
    print(s1)

