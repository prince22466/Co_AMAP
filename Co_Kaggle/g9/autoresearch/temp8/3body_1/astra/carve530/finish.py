"""Only imported if the pre-registered gate passes."""
import ctypes as C, subprocess, time, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from screen import ctr
from solver import Sym, fixed, exact
from slp import local
from transfer import length

def hard(q,L,lib):
    # Enforce a strict cap even when L-BFGS-B would finish a line search.
    q=ctr(q)
    hist=[]
    for side in [L,L-.001]:
        best=[np.inf,q.copy(),0]
        class Stop(Exception):pass
        def fun(x):
            if best[2]>=250:raise Stop
            a=np.ascontiguousarray(x.reshape(-1,3))
            g=np.zeros_like(a);st=np.zeros(2)
            v=lib.loss(len(a),a.ctypes.data,side,0,0.,g.ctypes.data,st.ctypes.data)
            best[2]+=1
            if v<best[0]:best[:2]=[v,a.copy()]
            return v,g.ravel()
        try:
            minimize(fun,q.ravel(),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=250,maxfun=250,gtol=1e-10,ftol=1e-16,maxcor=14,maxls=24))
        except Stop:pass
        q=best[1]
        hist.append(dict(side=side,loss=best[0],eval=best[2]))
    s=Sym(q,np.arange(len(q)),False)
    y=fixed(ctr(q),s,.4)
    if y is None:return hist,[],None
    trail=[]
    for a in [.016]*3+[.008]*3+[.004]*3+[.001]*3+[.0003]*2+[.0001,.00003]:
        w=local(ctr(y),s,a)
        if w is not None and length(w)<length(y):y=w
        trail.append(length(y))
    return hist,trail,y
def finish(p,qualify,o,T):
    from carve import shifted
    kernel=Path(__file__).resolve().parents[2]/'research_astra_solver/corner456/bevel.cpp'
    subprocess.run(['g++','-O3','-fPIC','-shared',str(kernel),'-o',str(o/'loss.so')],check=True)
    lib=C.CDLL(str((o/'loss.so').resolve()))
    D=C.c_double;I=C.c_int;A=C.c_void_p
    lib.loss.argtypes=[I,A,D,I,D,A,A];lib.loss.restype=D
    result=[]
    for number in range(2):
        for name,starts in qualify.items():
            if len(starts)<=number or time.process_time()>217:continue
            z=starts[number]
            stages,trail,w=hard(shifted(p,z),T,lib)
            row=dict(name=name,start=number,stages=stages,trail=trail)
            if w is not None:
                score,bb,v=exact(w)
                nm=name+'_'+str(number)+'.csv'
                (o/nm).write_bytes(bb)
                row.update(file=nm,v20=v,sha256=hashlib.sha256(bb).hexdigest())
            result.append(row)
    return result
