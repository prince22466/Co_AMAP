"""Audit only the admitted S13 n296 lower witness at the gate. No new positions."""
from .chain import *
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
    for key,v in r.items():
        n,score,loc,why=verify((296,v))
        assert n==296 and loc is not None and float(loc)<17.734455512
        cert[key]=dict(side=loc,why=why)
    return cert
if __name__=='__main__':
    f=Path(sys.argv[1])/'control.json';s=json.dumps(audit(),sort_keys=True,indent=2)+'\n'
    if '--write'in sys.argv:f.write_text(s)
    else:assert f.read_text()==s
    print(s)

