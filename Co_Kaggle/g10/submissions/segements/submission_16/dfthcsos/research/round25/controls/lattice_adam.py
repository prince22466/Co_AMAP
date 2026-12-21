"""Global fixed-FeMoCo fit with the exact angle lattice in every forward pass."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from shared_chart import refit

SHA="2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d"


def forward(theta,edges,n):
    out=np.zeros((len(theta),n))
    out[:,0]=1.
    C,S=np.cos(theta),np.sin(theta)
    xp=np.zeros_like(theta);xc=np.zeros_like(theta)
    for k,(a,b) in enumerate(edges):
        tmp=out[:,a]*C[:,k]-out[:,b]*S[:,k]
        out[:,b]=out[:,a]*S[:,k]+out[:,b]*C[:,k]
        out[:,a]=tmp;xp[:,k]=out[:,a];xc[:,k]=out[:,b]
    return out,(C,S,xp,xc)


def backward(d,cache,edges):
    gg=d.copy();c,s,xp,xc=cache
    out=np.zeros_like(c)
    for k in range(len(edges)-1,-1,-1):
        a,b=edges[k]
        out[:,k]=-gg[:,a]*xc[:,k]+gg[:,b]*xp[:,k]
        v=gg[:,a]*c[:,k]+gg[:,b]*s[:,k]
        gg[:,b]=-gg[:,a]*s[:,k]+gg[:,b]*c[:,k]
        gg[:,a]=v
    return out


def evaluate(theta,w,edges,p,lam,vec,delta):
    R,B,C=w.shape
    actual=np.around(theta/delta)*delta
    u,cache=forward(actual,edges,p.n)
    u=u.reshape(R,B,p.n)
    f=p.feature(u); a=(w.transpose(0,2,1)@f).reshape(R*C,-1)
    g=a@a.T;z=a@vec
    loss=float(np.vdot(g,g)-2*np.sum(z*z*lam)+lam@lam)
    dg=4*(g@a-(z*lam)@vec.T).reshape(R,C,-1)
    dw=f@dg.transpose(0,2,1)
    du=2*np.einsum("...ij,...j->...i",p.unpack(w@dg),u,optimize=True)
    dg=backward(du.reshape(-1,p.n),cache,edges)
    return loss,u,dg,dw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=80);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--theta-step",type=float,default=.0025)
    p.add_argument("--weight-step",type=float,default=.00020)
    p.add_argument("--rank",type=int,default=420)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape;nn=len(t)
    ev,vec=eigh(t,subset_by_index=(nn-a.rank,nn-1),check_finite=False)
    tail=norm(t-(vec*ev)@vec.T)
    delta=2*np.pi/(1<<bits)
    theta=d["actual"][n:].astype(float)*delta
    args=[theta.copy(),w.copy()]
    m=[np.zeros_like(x) for x in args];v=[x.copy() for x in m]
    base=evaluate(*args,edges,pair,ev,vec,delta)
    np.testing.assert_allclose(base[1],u,rtol=0.,atol=5.e-13)
    best=(base[0],args[0].copy(),args[1].copy(),0)
    print("baseline",base[0],"verified truncation tail",tail,flush=True)
    tr=[]
    for step in range(1,a.steps+1):
        loss,u1,da,dw=evaluate(*args,edges,pair,ev,vec,delta)
        if loss<best[0]:
            best=(loss,args[0].copy(),args[1].copy(),step)
        tr.append(loss)
        if step%5==1: print("step",step,loss,"best",best[0],flush=True)
        for k,g in enumerate((da,dw)):
            m[k]=.9*m[k]+.1*g
            v[k]=.99*v[k]+.01*g*g
            factor=(.65+.35*np.cos(np.pi*(step-1)/a.steps))
            if step<8 and k==0:
                factor*=.7
            size=[a.theta_step,a.weight_step][k]
            args[k]-=size*factor*(m[k]/(1.-.9**step))/(np.sqrt(v[k]/(1.-.99**step))+1.e-10)
    final=evaluate(*args,edges,pair,ev,vec,delta)
    if final[0]<best[0]:
        best=(final[0],args[0].copy(),args[1].copy(),a.steps+1)
    recs={}
    for name,param,w0,it in (("fixed",theta,w,0),("lattice",best[1],best[2],best[3])):
        ints=np.rint(param/delta).astype(np.int64)%(1<<bits)
        vv=forward(ints*delta,edges,n)[0].reshape(u.shape)
        ff,seq=refit(t,pair,vv,w0,a.sweeps)
        allwords=np.concatenate((d["actual"][:n],ints))
        e2=word_e2(ff,vv,allwords,edges,bits)
        assert abs(e2-seq[-1])<2.e-8
        price=costs(allwords,ff.shape,bits)[0]
        lo=global_projection_floor(t,pair.feature(vv))
        path=a.out/f"{name}.npz"
        np.savez_compressed(path,u=vv,w=ff,tree_edges=edges,bits=bits,actual=allwords,
                            words=ints.reshape(r,b,-1))
        recs[name]=dict(E2_exact_Ha=e2,training_step=it,trace=seq,shape=list(ff.shape),
            global_projection_floor_Ha=lo,resources=[price],archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(name,e2,lo,price,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=recs,theta_step=a.theta_step,weight_step=a.weight_step,
        target_truncation_rank=a.rank,target_truncation_residual_Ha=tail,training_iterations=a.steps,
        approximate_training_trace=tr),indent=2)+"\n")

if __name__=="__main__":
    main()
