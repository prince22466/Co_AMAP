"""CPU-only shared causal temporal occupancy model, NumPy GRU + multi-task heads.
Training labels never used as features. Model accepts normalized causal histories.
"""
import numpy as np

HORIZON=12

def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def softplus(x):return np.logaddexp(0,x)

def init(d,h,seed=701):
    rng=np.random.default_rng(seed)
    def mat(a,b):return (rng.normal(size=(a,b))*np.sqrt(2/(a+b))).astype('float32')
    p={'W':mat(d,3*h),'U':mat(h,2*h),'V':mat(h,h),'b':np.zeros(3*h,np.float32),'O':mat(h,3*HORIZON),'ob':np.zeros(3*HORIZON,np.float32)}
    p['ob'][:HORIZON]=-4.;p['ob'][HORIZON:2*HORIZON]=-1.;p['ob'][2*HORIZON:]=-1.
    return p

def linear_init(d):
    p={'O':np.zeros((d,3*HORIZON),np.float32),'ob':np.zeros(3*HORIZON,np.float32)};p['ob'][:HORIZON]=-4.;p['ob'][HORIZON:]=-1.;return p

def forward(p,x,cache=False):
    if 'W' not in p:return x[:,-1]@p['O']+p['ob'],(x[:,-1],[])
    h=np.zeros((len(x),p['V'].shape[0]),np.float32);hist=[];H=h.shape[1]
    for t in range(x.shape[1]):
        q=x[:,t]@p['W']+p['b'];zr=sigmoid(q[:,:2*H]+h@p['U']);z,r=zr[:,:H],zr[:,H:];rh=r*h;n=np.tanh(q[:,2*H:]+rh@p['V']);new=(1-z)*h+z*n
        if cache:hist.append((x[:,t],h,z,r,n,rh))
        h=new
    return h@p['O']+p['ob'],(h,hist)

def loss_grad(y,targets,risk):
    H=HORIZON;haz,occ,counts=np.split(y,3,axis=1);event,occupied,count=np.split(targets,3,axis=1)
    risk=risk.astype(np.float32);den=max(float(risk.sum()),1.);N=float(occupied.size)
    hz_ce=np.logaddexp(0,haz)-event*haz;oc_ce=np.logaddexp(0,occ)-occupied*occ;mu=softplus(counts)+1e-5;poisson=mu-count*np.log(mu)
    parts=np.array([(hz_ce*risk).sum()/den,oc_ce.sum()/N,poisson.sum()/N],float)
    grad=np.concatenate([risk*(sigmoid(haz)-event)/den,(sigmoid(occ)-occupied)/N,(1-count/mu)*sigmoid(counts)/N],axis=1)/3
    return float(parts.mean()),grad.astype(np.float32),parts

def backward(p,x,dy,ctx):
    h,hist=ctx;g={k:np.zeros_like(v) for k,v in p.items()};g['O']=h.T@dy;g['ob']=dy.sum(0)
    if 'W' not in p:return g
    dh=dy@p['O'].T;H=h.shape[1]
    for xt,prev,z,r,n,rh in reversed(hist):
        dn=dh*z*(1-n*n);dz=dh*(n-prev)*z*(1-z);g['V']+=rh.T@dn;drh=dn@p['V'].T;dr=drh*prev*r*(1-r);gzr=np.concatenate([dz,dr],axis=1);g['U']+=prev.T@gzr;dq=np.concatenate([gzr,dn],axis=1);g['W']+=xt.T@dq;g['b']+=dq.sum(0);dh=dh*(1-z)+drh*r+gzr@p['U'].T
    return g

def predict(p,x):
    y,_=forward(p,x);a,b,c=np.split(y,3,axis=1);return 1-np.cumprod(1-sigmoid(a),axis=1),sigmoid(b),softplus(c)+1e-5

class Adam:
    def __init__(self,p,lr=.002):self.m={k:np.zeros_like(x) for k,x in p.items()};self.v={k:np.zeros_like(x) for k,x in p.items()};self.lr=lr;self.i=0
    def step(self,p,g):
        norm=np.sqrt(sum(float((x*x).sum()) for x in g.values()));scale=min(1.,5/max(norm,1e-9));self.i+=1
        for k in p:
            x=g[k]*scale;self.m[k]=.9*self.m[k]+.1*x;self.v[k]=.999*self.v[k]+.001*x*x;p[k]-=self.lr*(self.m[k]/(1-.9**self.i))/(np.sqrt(self.v[k]/(1-.999**self.i))+1e-8)
