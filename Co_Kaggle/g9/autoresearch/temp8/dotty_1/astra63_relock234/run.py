"""Replay both pre-registered decisions. Run as module from temp8."""
from .selection import *
import contextlib,io
def reads(z,Y,m,lock):
    f,w=net_loads(z,m)
    cut=np.flatnonzero(abs(f).max(1)>1.e-4)
    return dict(loads=[[int(k),named(k),*f[k].tolist()]for k in cut],
                walls=[['xy'[a]+'-+'[side],int(i),w[side,i,a]]for side,i,a in zip(*np.where(w>1.e-6))],
                lock_gap=float(sat_pairs(Y,Y,p[[lock]],q[[lock]])[0]),lock_load=-z.ineqlin.marginals[lock],
                fixes=[dict(edge=named(k),old_index=int(owner[k]),new_index=j,original=proj[k].tolist(),
                           realized=normed(k,j,Y).tolist(),new_load=-z.ineqlin.marginals[k],fixture=-z.ineqlin.marginals[K+8*N+i])for i,(k,j)in enumerate(m)])
def main(out):
    with contextlib.redirect_stdout(io.StringIO()):
        moves,seed,X,lock,info,r=generate(out)
    prereg=sha(out/'selection.json')
    assert prereg=='fe8c52cc8f946a63bdf7ab1a080012b87d70bcf79cb56576f2fa38d6b6f44116'
    report=dict(lock=named(lock),preregistration=sha(out/'register.json'),first=sha(out/'first.json'),second=prereg,
                incumbent=L,material=W,arms={},stage_one=reads(seed,X,moves,lock),seed=info['seed_bytes'])
    for name in ['unchanged','nearest','connected']:
        assert hashlib.sha256(X.tobytes()).hexdigest()==r['seed']
        m=moves+([]if name=='unchanged'else [tuple(r['selected'][name])])
        trial=mlp(m,CLEAR,close=X)
        if not isinstance(trial,tuple):
            report['arms'][name]=dict(reason=trial.message,status=trial.status)
            print(name,trial.message)
            continue
        z,Y=trial
        a=physical(Y,z,m,out/name)
        side=a['verification']['side']
        a.update(reads(z,Y,m,lock),side=side,width_LP=z.fun,delta_from_seed=side-info['verification']['side'],
                 delta_from_S13=side-L,beats_S13=bool(side<L),material=bool(side<=W),
                 moved=int((abs(Y[:,:2]-X[:,:2]).max(1)>1e-5).sum()))
        report['arms'][name]=a
        print(name,side,a['delta_from_seed'],a['lock_gap'],a['lock_load'],a['moved'])
    print('receipt',dump(out/'receipt.json',report),'CPU',process_time()-tick)
if __name__=='__main__':
    main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

