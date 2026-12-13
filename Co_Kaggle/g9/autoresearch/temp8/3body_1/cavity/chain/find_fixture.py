"""Offline gate finder on an independent synthetic configuration, before real transfer."""
from walk import *
from random import Random
def find():
    rng=Random(17006)
    p=align(np.array([(0,0,0),(1,0,0),(2,0,0),(0,1,0),(1,1,0)],float));p[:,:2]*=1.000001
    p=opt(p);L=length(p);d,f=edge(p)
    moves=[(i,j,k,t,s) for i in range(5) for j in range(5) if i!=j for k in range(4) for t in [0,45] for s in [-.5,0,.5]]
    rng.shuffle(moves);first=[];replay={}
    for m in moves:
        q=proposal(p,m);replay[m]=q
        if q is None or not L+.02<length(q)<L+1.24:continue
        dq,fq=edge(q)
        if fq!=f and min(changed(d,dq))>0:first.append((m,q))
    print('uphill controls',len(first),flush=True)
    for m1,q in first:
        for m2 in moves:
            old=replay[m2]
            if old is not None and length(old)<L-.01:continue
            end=proposal(q,m2)
            if end is not None and length(end)<L-.08:
                tape=[m1,m2];mon,_=walk(p,tape,False);up,_=walk(p,tape,True)
                if float(up['best'])<float(mon['best'])-.08:
                    return p,tape,mon,up
if __name__=='__main__':
    out=Path(sys.argv[1]);p,tape,mon,up=find();(out/'fixture_tape.json').write_text(json.dumps({'p':p.tolist(),'tape':tape},indent=2));print(tape,mon['best'],up['best'],flush=True)
