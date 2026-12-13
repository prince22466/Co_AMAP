"""Receipt for the unchanged n234 source only. No proposed geometry."""
from support import *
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

if __name__=='__main__':
    cert=audit(raw)
    assert cert['decimal']['side'].startswith('15.804554977481999')
    print(cert)
    path=Path(sys.argv[1])/'original.json'
    text=json.dumps(dict(source=source,original=cert),indent=2,sort_keys=True)+'\n'
    if '--write'in sys.argv:path.write_text(text)
    else:assert path.read_text()==text

