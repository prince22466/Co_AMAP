# Standalone, embedded numeric model parameters and helper modules.
import sys as _v81_sys, types as _v81_types, json as _v81_json

def _v81_install_helper(name, source):
    module = _v81_types.ModuleType(name)
    _v81_sys.modules[name] = module
    exec(compile(source, '<embedded '+name+'>', 'exec', dont_inherit=True), module.__dict__)
    return module

_v81_install_helper('_g8v81_adaptive_portable_hgb', '"""Portable numeric inference for these frozen, noncategorical HGB models.\nNo pickle, network, evaluator, training data or external model files. A\ncompatible sklearn TreePredictor accelerates the same numeric traversal;\notherwise the NumPy traversal preserves the tree/iteration summation order.\n"""\nimport numpy as np\nfrom scipy.special import expit\n\nclass FrozenHGB:\n    def __init__(self, arrays, prefix, info):\n        self.arrays={k: arrays[prefix+\'_\'+k] for k in (\'offset\',\'feature\',\'threshold\',\'left\',\'right\',\'leaf\',\'missing\',\'value\',\'baseline\')}\n        self.n_features_in_=int(info[\'features\']); self.link=info[\'link\']; self.classes_=np.asarray(info.get(\'classes\',[]));self.n_outputs=len(self.arrays[\'baseline\']);self._native=None\n        # Optional acceleration only. Numeric model format is independent of sklearn.\n        try:\n            from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor\n            from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE\n            a=self.arrays; trees=[]\n            for i,j in zip(a[\'offset\'][:-1],a[\'offset\'][1:]):\n                nd=np.zeros(int(j-i),dtype=PREDICTOR_RECORD_DTYPE)\n                for name,k in [(\'feature_idx\',\'feature\'),(\'num_threshold\',\'threshold\'),(\'left\',\'left\'),(\'right\',\'right\'),(\'is_leaf\',\'leaf\'),(\'missing_go_to_left\',\'missing\'),(\'value\',\'value\')]:nd[name]=a[k][i:j]\n                empty=np.zeros((0,8),np.uint32);trees.append(TreePredictor(nd,empty,empty))\n            self._native=trees\n            probe=np.zeros((3,self.n_features_in_),np.float64);probe[1,:]=np.nan;probe[2,:]=1.\n            if not np.array_equal(self._raw(probe,True),self._raw(probe,False)):self._native=None\n        except (ImportError,AttributeError,TypeError,ValueError,RuntimeError,IndexError):self._native=None\n    def _raw(self,X,native=True):\n        X=np.asarray(X,dtype=np.float64,order=\'C\'); a=self.arrays\n        if X.ndim!=2 or X.shape[1]!=self.n_features_in_:raise ValueError(\'HGB feature shape\')\n        raw=np.broadcast_to(a[\'baseline\'],(len(X),self.n_outputs)).copy()\n        if native and self._native is not None:\n            empty=np.zeros((0,8),np.uint32); fmap=np.zeros(self.n_features_in_,np.uint32)\n            try:\n                for i,t in enumerate(self._native):raw[:,i%self.n_outputs]+=t.predict(X,empty,fmap,1)\n                return raw\n            except (TypeError,ValueError,RuntimeError,AttributeError,IndexError):self._native=None;return self._raw(X,False)\n        roots=a[\'offset\'][:-1];row=np.arange(len(X))[:,None];nodes=np.broadcast_to(roots,(len(X),len(roots))).copy()\n        while True:\n            active=~a[\'leaf\'][nodes].astype(bool)\n            if not active.any():break\n            v=X[row,a[\'feature\'][nodes]];left=np.where(np.isnan(v),a[\'missing\'][nodes].astype(bool),v<=a[\'threshold\'][nodes]);child=np.where(left,a[\'left\'][nodes],a[\'right\'][nodes]);nodes=np.where(active,roots+child,nodes)\n        vals=a[\'value\'][nodes].reshape(len(X),-1,self.n_outputs)\n        # add.accumulate includes baseline, preserving original sequential addition.\n        return np.add.accumulate(np.concatenate((raw[:,None,:],vals),axis=1),axis=1)[:,-1,:]\n    def predict_proba(self,X):\n        z=self._raw(X)\n        if self.link==\'LogitLink\':\n            p=expit(z[:,0]);return np.column_stack((1-p,p))\n        if self.link!=\'MultinomialLogit\':raise ValueError(\'not a classifier\')\n        z-=z.max(axis=1,keepdims=True);np.exp(z,out=z);z/=z.sum(axis=1,keepdims=True);return z\n    def predict(self,X):\n        z=self._raw(X)[:,0]\n        if self.link==\'LogLink\':return np.exp(z)\n        if self.link==\'IdentityLink\':return z\n        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]\n\nclass FrozenIsotonic:\n    def __init__(self,x,y):self.x=x;self.y=y\n    def predict(self,v):return np.interp(v,self.x,self.y)\n\n\ndef load_frozen_models(arrays,metadata):\n    pulse=FrozenHGB(arrays,\'pulse\',metadata[\'pulse\']);clf=FrozenHGB(arrays,\'heat_clf\',metadata[\'heat_clf\']);reg=FrozenHGB(arrays,\'heat_reg\',metadata[\'heat_reg\']);prior=FrozenHGB(arrays,\'prior\',metadata[\'prior\'])\n    heat={\'clf\':clf,\'reg\':reg,\'iso\':FrozenIsotonic(arrays[\'iso_x\'],arrays[\'iso_y\']),\'idx\':arrays[\'heat_idx\'],\'feature_names\':metadata[\'feature_names\'],\'heat_names\':metadata[\'heat_names\']}\n    return pulse,heat,{\'model\':prior,\'scale\':metadata[\'prior_scale\']}\n')

from _g8v81_adaptive_portable_hgb import load_frozen_models as _v81_load_frozen_models
_v81_metadata = _v81_json.loads(_v81_model_data['metadata'].tobytes())
_v81_pulse_model, _v81_heat_model, _v81_prior_model = _v81_load_frozen_models(_v81_model_data, _v81_metadata)
del _v81_model_data
_v81_asset_module = _v81_types.ModuleType('_g8v81_adaptive_assets')
_v81_asset_module.load = {'pulse': _v81_pulse_model, 'heat': _v81_heat_model, 'opening_prior': _v81_prior_model}.__getitem__
_v81_sys.modules[_v81_asset_module.__name__] = _v81_asset_module

_v81_install_helper('_g8v81_adaptive_pulse_features', '"""Per-room event features. Only current and past public frames."""\nimport numpy as np\ndef event_features(cur,prev,older,G,Gprev,rn,gn):\n xx={k:i for i,k in enumerate(rn)};gg={k:i for i,k in enumerate(gn)}\n n=len(cur)\n def get(a,k):return np.asarray(a[:,xx[k]],float)\n def rel(z):return z-np.nanmedian(z)\n def b(v):return np.full(n,v)\n I=get(cur,\'innovation_kW\');I0=get(prev,\'innovation_kW\');I1=get(older,\'innovation_kW\')\n q=get(cur,\'observed_net_kW\');q0=get(prev,\'observed_net_kW\')\n Td=get(cur,\'delta_measured_K\');g=get(cur,\'gain_K_per_kW\')\n vv=[I,rel(I),I-I0,rel(I-I0),I-.5*(I0+I1),rel(I-.5*(I0+I1)),rel(I0),rel(I1),q,q-q0,rel(q-q0),Td,rel(Td),Td/np.maximum(.05,g),g,get(cur,\'thermal_memory\'),get(cur,\'prediction_sigma_K\'),get(cur,\'stable\'),get(prev,\'stable\'),get(cur,\'slab_gap_K\'),get(cur,\'outdoor_K\')-get(cur,\'measured_K\'),get(cur,\'wall_exposure\'),np.log1p(np.maximum(0,get(cur,\'area_cells\'))),get(cur,\'previous2_ahu_run\'),get(cur,\'previous1_ahu_run\'),get(cur,\'previous2_damper_cmd\')-get(prev,\'previous2_damper_cmd\'),get(cur,\'previous2_ahu_sat_cmd\')-get(prev,\'previous2_ahu_sat_cmd\'),b(Gprev[gg[\'headcount_delta\']]/n),b(G[gg[\'headcount_delta\']]/n),b(Gprev[gg[\'headcount_gateway\']]/n),b(G[gg[\'schedule_now\']]),b(G[gg[\'clock_hour\']]),b(Gprev[gg[\'observed_peak_people\']]/n)]\n out=np.stack(vv,axis=1).astype(np.float32);out[~np.isfinite(out)]=np.nan\n return out\n')

_v81_install_helper('_g8v81_adaptive_flow_occupancy', '"""Causal network-flow smoother of past signed thermal occupancy events.\nEach room is an occupancy reservoir, constrained by aggregate headcount\nat each observed time. Later matured evidence can revise earlier ambiguous\nassignments. No future measurements, per-room labels or aggregate loss.\n"""\nimport numpy as np\nfrom scipy.optimize import linprog\nfrom scipy.sparse import coo_matrix\nfrom scipy.sparse.csgraph import dijkstra\nclass FlowOccupancy:\n def __init__(self,n,capprior=2,penalty=2.,excess_penalty=.25,max_events=180,margin_enabled=False,alt_enabled=True,state_weight=0.,state_interval=6):\n  self.n=n;self.capprior=capprior;self.penalty=penalty;self.excess_penalty=excess_penalty;self.max_events=max_events;self.margin_enabled=margin_enabled;self.alt_enabled=alt_enabled;self.state_weight=state_weight;self.state_interval=state_interval;self.reset()\n def reset(self):\n  self.N=[];self.P=[];self.Pstate=[];self.state_count=[];self.peak=0;self.last_count=np.zeros(self.n);self.last_alt=np.zeros(self.n);self.last_N=0;self.solve_count=0;self.failed=0;self.margin=np.full(self.n,30.);self.pending_solve=False;self.valid=False;self.overflow=False\n def observe(self,N,likelihood,force=False,state_prob=None,solve=True):\n  N=int(N);n=self.n;self.peak=max(N,self.peak)\n  if N==0:\n   self.N.clear();self.P.clear();self.Pstate.clear();self.state_count.clear();self.last_N=0;self.last_count[:]=0;self.last_alt[:]=0;self.margin[:]=30.;self.pending_solve=False;self.valid=True;self.overflow=False;return self.last_count.copy(),self.last_alt.copy()\n  likelihood=np.clip(np.asarray(likelihood,float),1.e-6,1.)\n  if likelihood.shape!=(n,5) or N<0 or N>n*8 or not np.isfinite(likelihood).all():\n   self.valid=False;return None\n  if self.overflow:\n   self.valid=False;return None\n  # Skip no-change frames without strong paired arrival/departure evidence.\n  # In an unchanged frame, a hidden room swap needs both signs supported.\n  delta=N-self.last_N\n  q=likelihood[:,2];dep=likelihood[:,:2].max(1);arr=likelihood[:,3:].max(1)\n  swap=(np.any(dep>q*5)&np.any(arr>q*5))\n  if delta==0 and not swap and not force:\n   if self.state_weight>0 and state_prob is not None and self.Pstate:\n    self.Pstate[-1]+=np.log(np.clip((1-np.asarray(state_prob))/np.maximum(np.asarray(state_prob),1e-5),.01,100.));self.state_count[-1]+=1\n    refresh=self.state_count[-1]%self.state_interval==0\n   else:refresh=False\n   if not solve:\n    self.pending_solve=True;self.valid=False\n    return None\n   if not refresh and not self.pending_solve:\n    return (self.last_count.copy(),self.last_alt.copy()) if self.valid and int(self.last_count.sum())==N else None\n  else:\n   if len(self.N)>=self.max_events:\n    # No valid starting count after truncation: abstain until an observed reset.\n    self.overflow=True;self.valid=False;self.failed+=1;self.N.clear();self.P.clear();self.Pstate.clear();self.state_count.clear();return None\n   self.N.append(N);self.P.append(likelihood.copy());self.last_N=N;self.valid=False\n   self.Pstate.append(np.zeros(n) if state_prob is None else np.log(np.clip((1-np.asarray(state_prob))/np.maximum(np.asarray(state_prob),1.e-5),.01,100.)));self.state_count.append(1)\n  if not solve:\n   self.pending_solve=True;self.valid=False\n   return None\n  self.pending_solve=False\n  if len(self.N)>self.max_events:\n   # No stale truncation without a valid initial count: fallback to posterior\n   # tracking rather than silently dropping the known history.\n   self.failed+=1;self.valid=False;return None\n  C=int(max(self.capprior,np.ceil(self.peak/n)))\n  sol=self._solve(C,self.penalty,self.excess_penalty,margin=self.margin_enabled)\n  alt=self._solve(C,self.penalty+2.,self.excess_penalty*.5) if self.alt_enabled else None\n  if sol is None:self.failed+=1;self.valid=False;return None\n  self.last_count=sol;self.last_alt=sol.copy()if alt is None else alt\n  self.solve_count+=1;self.valid=True\n  return self.last_count.copy(),self.last_alt.copy()\n def _solve(self,C,penalty,extra,margin=False):\n  n=self.n;K=len(self.N);P=np.stack(self.P);maxcap=min(8,C+2)\n  # U nodes: old count, E node: observed net population change,\n  # V nodes: post-event count. DAG with node balance exactly integral.\n  width=2*n+1;nodes=K*width+1;sink=nodes-1;rows=[];cols=[];vals=[];cost=[];bounds=[]\n  tail=np.empty(n,int);tail2=np.empty(n,int);tail3=None;orig_u=[];orig_v=[]\n  def arcs(u,v,c,cap):\n   u=np.broadcast_to(u,np.shape(c)).ravel();v=np.broadcast_to(v,np.shape(c)).ravel()\n   orig_u.extend(u.tolist());orig_v.extend(v.tolist());cc=np.ravel(c);bb=np.broadcast_to(cap,np.shape(c)).ravel();ids=np.arange(len(cost),len(cost)+len(cc))\n   rows.extend(u.tolist());rows.extend(v.tolist());cols.extend(ids.tolist());cols.extend(ids.tolist());vals.extend(np.ones(len(ids)).tolist());vals.extend((-np.ones(len(ids))).tolist());cost.extend(cc.tolist());bounds.extend(zip(np.zeros(len(ids)),bb.tolist()))\n   return ids\n  bal=np.zeros(nodes);bal[sink]=-self.N[-1];prev=0;ix=np.arange(n)\n  for t in range(K):\n   U=t*width+ix;E=t*width+n;V=t*width+n+1+ix;bal[E]=self.N[t]-prev;prev=self.N[t]\n   arcs(U,V,np.zeros(n),maxcap)\n   q=P[t];L=np.log(q)\n   for sign in (-1,1):\n    p1=L[:,2+sign];p2=L[:,2+2*sign];c1=L[:,2]-p1+penalty;c2=p1-p2+penalty\n    # convex incremental cost, preserving cost of a two-person event\n    avg=(c1+c2)*.5;bad=c2<c1;c1=np.where(bad,avg,c1);c2=np.where(bad,avg,c2)\n    u=U if sign<0 else E;v=E if sign<0 else V\n    arcs(u,v,c1,1.);arcs(u,v,c2,1.);arcs(u,v,np.maximum(c2+4,4.),max(0,maxcap-2))\n   nxt=(t+1)*width+ix if t+1<K else sink\n   if self.state_weight>0:\n    # First-person edge cost encodes occupied/vacant evidence, amortized\n    # because thermal estimates at nearby timestamps are correlated.\n    st=self.Pstate[t]/max(1,self.state_count[t])*min(6.,self.state_count[t]**.5)*self.state_weight\n    # Incremental cost is convex: later occupancy is no cheaper than first.\n    ids=arcs(V,nxt,st,1.);ids3=arcs(V,nxt,np.maximum(st,0.),max(0,C-1))\n   else:ids=arcs(V,nxt,np.zeros(n),C);ids3=None\n   ids2=arcs(V,nxt,np.full(n,extra),maxcap-C)\n   if t==K-1:tail=ids;tail2=ids2;tail3=ids3\n  A=coo_matrix((vals,(rows,cols)),shape=(nodes,len(cost))).tocsr()\n  res=linprog(np.asarray(cost),A_eq=A,b_eq=bal,bounds=bounds,method=\'highs\',options={\'time_limit\':1.})\n  if not res.success:return None\n  x=res.x[tail]+res.x[tail2]+(0. if tail3 is None else res.x[tail3]);y=np.rint(x)\n  if np.max(abs(x-y))>1.e-5 or int(y.sum())!=self.N[-1] or np.any(y<0):return None\n  if margin:\n   u=np.asarray(orig_u,int);v=np.asarray(orig_v,int);c=np.asarray(cost);upper=np.asarray(bounds)[:,1];dual=res.eqlin.marginals\n   reduced=c-dual[u]+dual[v]\n   forward=res.x<upper-1.e-6;back=res.x>1.e-6\n   uu=np.r_[u[forward],v[back]];vv=np.r_[v[forward],u[back]];ww=np.maximum(0.,np.r_[reduced[forward],-reduced[back]])\n   # Parallel residual arcs: shortest-path graph uses minimum cost, not sum.\n   keys=uu.astype(np.int64)*nodes+vv;order=np.argsort(keys);keys=keys[order];ww=ww[order];start=np.r_[0,np.flatnonzero(np.diff(keys))+1];k=keys[start];w=np.minimum.reduceat(ww,start)\n   residual=coo_matrix((w,(k//nodes,k%nodes)),shape=(nodes,nodes)).tocsr()\n   dist=dijkstra(residual,directed=True,indices=sink)\n   revdist=dijkstra(residual.T.tocsr(),directed=True,indices=sink)\n   gap=np.zeros(n)\n   for i in range(n):\n    edges=[tail[i],tail2[i]]+([]if tail3 is None else [tail3[i]])\n    if y[i]==0:\n     cmin=min([max(0.,reduced[e])+dist[u[e]] for e in edges if forward[e]]or[50.])\n    else:\n     cmin=min([max(0.,-reduced[e])+revdist[u[e]]for e in edges if back[e]]or[50.])\n    gap[i]=np.clip(cmin,0.,50.)\n   self.margin=gap\n  return y.astype(int)\n')

_v81_install_helper('_g8v81_adaptive_pulse_filter', '"""Public-only, fixed-lag, aggregate-conditioned occupancy pulse filter.\nNo true occupancy or score access. Soft capacity from observed peak,\nroom-specific thermal innovations; persists across all steps.\n"""\nimport numpy as np\nfrom math import comb\nclass PulseFilter:\n def __init__(self,n,capmax=6,noise=.025,sensitivity=1.,churn=.006,capprior=2.,decay=.998,event_strength=1.,belief_mix=0.,soft_cap=.01):\n  self.n=n;self.K=capmax;self.noise=noise;self.sensitivity=sensitivity;self.churn=churn;self.capprior=capprior;self.decay=decay;self.event_strength=event_strength;self.belief_mix=belief_mix;self.soft_cap=soft_cap;self.reset()\n def reset(self):\n  self.q=np.zeros((self.n,self.K+1));self.q[:,0]=1.;self.Nprev=None;self.Nstate=None;self.peak=0;self.t=0;self.old=None;self.background=np.zeros(self.n);self.sig=np.full(self.n,self.noise);self.hist=np.zeros(4);self.xprev=None\n def cond(self,mass,N):\n  n,k=mass.shape;N=int(N)\n  if N<0 or N>n*(k-1):return None\n  if N==0:\n   p=np.zeros_like(mass);p[:,0]=1;return p\n  # tilted masses avoid numerical underflow at headcount extremes.\n  logv=np.arange(k);l=-20.;h=20.\n  for _ in range(18):\n   z=(l+h)/2;v=mass*np.exp(np.clip(z*logv,-80,80));v/=np.maximum(v.sum(1,keepdims=True),1e-300)\n   if (v@logv).sum()<N:l=z\n   else:h=z\n  a=np.zeros((n+1,N+1));b=a.copy();a[0,0]=1.;b[n,0]=1.\n  for i in range(n):\n   z=np.convolve(a[i],v[i])[:N+1];a[i+1]=z/max(z.sum(),1e-300)\n  for i in range(n-1,-1,-1):\n   z=np.convolve(b[i+1],v[i])[:N+1];b[i]=z/max(z.sum(),1e-300)\n  out=np.zeros_like(v)\n  for i in range(n):\n   z=np.convolve(a[i],b[i+1])[:N+1]\n   out[i,:min(k,N+1)]=v[i,:min(k,N+1)]*z[N-np.arange(min(k,N+1))]\n  s=out.sum(1,keepdims=True)\n  return None if (s<=1e-250).any() else out/s\n def transition(self,q,N0,N1,innov=None,sigma=None,stable=None,event_likelihood=None):\n  n=self.n;K=self.K\n  if N1==0:\n   p=np.zeros_like(q);p[:,0]=1;return p\n  # Soft inferred count capacity; observed peak forces lower bound but never\n  # assume identical fixed office headcount. Small positive tail retained.\n  cap=max(1.,np.ceil(self.peak/n),self.capprior)\n  delta=N1-N0\n  if N0==0:\n   pm=np.zeros((n,K+1));pm[:,0]=1.;q=pm\n  j=np.arange(K+1);src=j[:,None];dst=j[None,:];diff=dst-src\n  # Revise a previously uncertain latent assignment when later thermal\n  # evidence contradicts it. This is a belief correction, not an actual\n  # unobserved occupant arrival used as a control input.\n  if self.belief_mix>0 and (innov is not None or event_likelihood is not None):\n   C=min(K,max(1,int(cap)));p=np.clip(N0/(n*C),1e-4,1-1e-4)\n   ref=np.array([comb(C,k)*p**k*(1-p)**(C-k) if k<=C else self.soft_cap**(k-C)*1e-3 for k in j]);ref/=max(ref.sum(),1e-300)\n   mix=self.belief_mix\n   q=(1-mix)*q+mix*ref[None]\n   qc=self.cond(q,N0)\n   if qc is not None:q=qc\n  lamplus=max(0.,delta)/max(1.,n*cap-N0);lamminus=max(0.,-delta)/max(1.,N0)\n  pplus=min(.95,max(self.churn,lamplus+self.churn));pminus=min(.95,max(self.churn,lamminus+self.churn))\n  # Independent binomial arrivals and departures in inferred room capacity.\n  # At low demand, no need to invent churn, but retain mass for hidden turnover.\n  W=np.zeros((K+1,K+1))\n  for s in range(K+1):\n   for x in range(K+1):\n    d=x-s\n    if d>0:\n     avail=max(0,int(cap)-s)\n     W[s,x]=(comb(avail,d)*pplus**d*(1-pplus)**(avail-d)*(1-pminus)**s if d<=avail else 1e-5*pplus**min(d,2)) \n    elif d<0:\n     W[s,x]=comb(s,-d)*pminus**(-d)*(1-pminus)**x*(1-pplus)**max(0,int(cap)-s)\n    else: W[s,x]=(1-pminus)**s*(1-pplus)**max(0,int(cap)-s)\n  W/=W.sum(1,keepdims=True)\n  J=q[:,:,None]*W[None]\n  if innov is not None:\n   sig=np.maximum(sigma,.009)\n   mu=(.07*diff)[None,:,:]\n   # Robust event likelihood. Gaussian core plus wide-support outlier term.\n   z=(innov[:,None,None]-mu)/sig[:,None,None]\n   lk=(.97*np.exp(-.5*np.minimum(z*z,100.))+.03*np.exp(-.5*np.minimum((z/5)**2,100.))/5.)**self.sensitivity\n   J*=lk\n  if event_likelihood is not None:\n   ev=np.asarray(event_likelihood,float);idx=np.clip(diff,-2,2)+2\n   lk=np.maximum(1e-5,ev[:,idx])**self.event_strength\n   J*=lk\n  # Apply exact marginal conditional on signed total changes, then count sum.\n  ev=np.zeros((n,2*K+1))\n  for d in range(-K,K+1):ev[:,d+K]=J[:,diff==d].sum(1)\n  if abs(delta)<=n*K:\n   e=self.cond(ev,delta+n*K)\n   if e is not None:\n    J*=np.divide(e,ev,out=np.zeros_like(e),where=ev>0)[:,diff+K]\n  Z=self.cond(J.sum(1)*np.where(j>cap,self.soft_cap**np.maximum(0,j-cap),1.)[None],N1)\n  if Z is None:\n   Z=self.cond(np.broadcast_to(np.exp(-.8*(j-N1/n)**2),(n,K+1)).copy(),N1)\n  return Z if Z is not None else q\n def step(self,head,innovation,stable,deltaT,deltaQ,event_likelihood=None):\n  N=int(round(head));n=self.n;self.peak=max(N,self.peak);self.t+=1\n  if N<0 or N>n*self.K or not np.isfinite(innovation).all():\n   self.reset();return None\n  i=np.asarray(innovation,float);center=i-np.median(i);stable=np.asarray(stable,bool)\n  # Local slowly varying biases only updated in no aggregate change, robust\n  # to concurrent changes; no true room labels needed.\n  prev=self.Nprev;last=self.Nstate\n  if prev is None:\n   self.q=self.transition(self.q,0,N);self.Nstate=N;self.Nprev=N;self.old=center.copy();return self.q.copy()\n  x=center-self.background\n  # Robust empirical noise grows under strong temperature/command changes.\n  if last==prev:\n   ok=np.abs(x)<.04\n   self.background[ok]+=.05*x[ok]\n   self.sig[ok]+= .03*(np.abs(x[ok])*1.253-self.sig[ok])\n  s=np.maximum(self.noise,np.clip(self.sig,.009,.08))\n  s=s+np.minimum(.15,.07*np.abs(deltaQ)+.05*np.abs(deltaT))\n  if self.xprev is not None:\n   x=.85*x+.15*(center-self.xprev)\n  self.xprev=center.copy()\n  # At step t thermal event is the previous observed aggregate transition.\n  self.q=self.transition(self.q,last,prev,x,s,stable,event_likelihood)\n  self.Nstate=prev;self.Nprev=N\n  now=self.transition(self.q,prev,N)\n  # Forecast two five-minute intervals using recent aggregate drift; cap\n  # change by plausible observed demand. Return uncertainty not hard labels.\n  self.hist=np.roll(self.hist,-1);self.hist[-1]=N-prev\n  Nfuture=int(np.clip(round(N+2*np.median(self.hist)),0,max(N,self.peak+max(2,n//6))))\n  f=self.transition(now,N,Nfuture)\n  return f\n')

_v81_install_helper('_g8v81_adaptive_rom_highpass', '"""Online causal high-pass impulse identification, with slowly varying\nunmeasured thermal drift state. No hidden labels or scenario-specific tables."""\nimport numpy as np\nclass HighPassROM:\n    def __init__(self,n,initial_gain,taus=(2.,8.,32.,128.),forget=.999,prior=.10,hp=.15,drift=.25):\n        self.n=n; self.taus=np.asarray(taus,float);self.alpha=1/self.taus;self.forget=forget;self.hp=hp;self.drift=drift;self.p=1+len(taus)\n        self.init=np.zeros((n,self.p));self.init[:,0]=np.clip(initial_gain,.07,1.8);self.init[:,1]=.5*self.init[:,0]\n        self.prior=np.r_[prior*5,np.full(len(taus),prior*.5)]\n        self.A=np.zeros((n,self.p,self.p));self.b=np.zeros((n,self.p));self.w=self.init.copy()\n        self.count=np.zeros(n);self.excitation=np.zeros(n);self.d=np.zeros(n);self.err1=np.zeros(n)\n        self.meanX=np.zeros((n,self.p));self.meanY=np.zeros(n);self.T=self.Q=self.E=None;self.good=np.zeros(n,bool);self.steps=0\n        self.eval_n=np.zeros((2,n));self.err_native=np.zeros((2,n));self.err_model=np.zeros((2,n));self.err_signed=np.zeros((2,n))\n    def reset_sequence(self):\n        self.T=self.Q=self.E=None;self.good[:]=False;self.d[:]=0;self.meanX[:]=0;self.meanY[:]=0\n    def free(self,T,Q,E,out=None,people=None,ids=None,prev_people=None,bias=True):\n        if ids is None:ids=np.arange(self.n)\n        w=self.w[ids];g=w[:,0];D=np.sum(np.moveaxis((Q[...,None,:]-E)*self.alpha.reshape((1,)*(E.ndim-2)+(-1,1)),-2,-1)*w[:,1:],axis=-1)\n        return T-g*Q+np.clip(D+(self.d[ids] if bias else 0.),-.8,.8),g\n    def advance(self,T,Q,E,air,intercept,out=None,people=None,ids=None,prev_people=None,bias=True):\n        F,g=self.free(T,Q,E,out,people,ids,prev_people,bias)\n        t=(F+g*intercept)/(1.+g*air);q=intercept-air*t\n        ee=E+(q[...,None,:]-E)*self.alpha.reshape((1,)*(E.ndim-2)+(-1,1))\n        return t,q,ee\n    def observe(self,T,Q,out,people,valid):\n        T=np.asarray(T,float);Q=np.asarray(Q,float);valid=np.asarray(valid,bool)\n        if self.T is None:\n            self.T=T.copy();self.Q=Q.copy();self.E=np.broadcast_to(Q,(len(self.taus),self.n)).copy();self.good=valid.copy();return\n        ok=valid & self.good & np.isfinite(Q)&np.isfinite(T)&np.isfinite(self.Q)&np.isfinite(self.T)\n        X=np.c_[Q-self.Q,((self.Q[None]-self.E)*self.alpha[:,None]).T]\n        y=T-self.T\n        pred=np.sum(self.w*X,axis=1)\n        resid=y-pred\n        self.err1[ok]=.97*self.err1[ok]+.03*np.abs(resid[ok]-self.d[ok])\n        self.d[ok]=(1-self.drift)*self.d[ok]+self.drift*np.clip(resid[ok],-.3,.3)\n        xx=np.where(ok[:,None],X-self.meanX,0.);yy=np.where(ok,y-self.meanY,0.)\n        wt=np.where(ok,1.,0.)\n        if self.steps>24:wt*=np.minimum(1.,.25/np.maximum(np.abs(resid-self.d),1e-8))\n        self.A*=self.forget;self.b*=self.forget\n        self.A+=wt[:,None,None]*xx[:,:,None]*xx[:,None,:]\n        self.b+=wt[:,None]*xx*yy[:,None]\n        self.count+=ok;self.excitation+=ok*np.minimum(4.,xx[:,0]**2)\n        self.meanX[ok]+=(X[ok]-self.meanX[ok])*self.hp;self.meanY[ok]+=(y[ok]-self.meanY[ok])*self.hp\n        self.steps+=1\n        if self.steps%2==0:\n            try:\n                A=self.A+np.diag(self.prior)[None];b=self.b+self.prior[None]*self.init\n                # Nonnegative positive thermal impulse, solve small box QP\n                # by cyclic exact coordinate updates (warm started).\n                w=np.clip(np.linalg.solve(A,b[...,None])[...,0],0.,4.)\n                w[:,0]=np.clip(w[:,0],.07,1.8)\n                for _ in range(3):\n                    for j in range(self.p):\n                        v=w[:,j]+(b[:,j]-(A[:,j,:]*w).sum(1))/A[:,j,j]\n                        w[:,j]=np.clip(v,.07 if j==0 else 0.,1.8 if j==0 else 4.)\n                self.w=np.where(np.isfinite(w),w,self.w)\n            except np.linalg.LinAlgError:pass\n        self.E += (Q[None]-self.E)*self.alpha[:,None]\n        self.E[:,~valid]=0.; self.T=T.copy();self.Q=Q.copy();self.good=valid.copy()\n    def evaluate(self,actual,pred,native,mode,valid):\n        for k in (0,1):\n            ok=(mode==k)&valid&np.isfinite(actual)&np.isfinite(pred)&np.isfinite(native)\n            a=1/np.minimum(self.eval_n[k,ok]+1,96)\n            self.err_native[k,ok]+=a*(abs(actual[ok]-native[ok])-self.err_native[k,ok])\n            self.err_model[k,ok]+=a*(abs(actual[ok]-pred[ok])-self.err_model[k,ok])\n            self.err_signed[k,ok]+=a*((actual[ok]-pred[ok])-self.err_signed[k,ok]);self.eval_n[k,ok]+=1\n    def trusted(self,mode=1):\n        return (self.count>=24)&(self.excitation>=3.)&(self.eval_n[mode]>=12)&(self.err_model[mode]<.95*self.err_native[mode])&self.good\n')

_v81_install_helper('_g8v81_adaptive_heat_signature', '"""Public causal building-specific thermal load and adaptive background.\nNo room occupancy labels, no score or future data. Fit thermal impulse online\nand learn each room\'s unoccupied thermal background using public total count.\n"""\nfrom _g8v81_adaptive_rom_highpass import HighPassROM\nimport numpy as np\nclass HeatSignature:\n    NAMES=(\'heat_kw\',\'heat_background_kw\',\'heat_residual_kw\',\'heat_relative_kw\',\'heat_area_relative\',\'heat_gain\',\'heat_fit_error\',\'heat_excitation\',\'heat_background_count\',\'heat_resid_mean3\',\'heat_resid_mean12\',\'heat_resid_mean36\',\'heat_resid_delta3\',\'heat_resid_delta12\',\'heat_resid_prior_workday\',\'heat_resid_prior5\',\'heat_resid_prior10\',\'heat_resid_same_clock_diff\',\'heat_resid_relative_mean12\',\'heat_resid_relative_delta3\',\'heat_rank_relative\',\'heat_q_change\')\n    def __init__(self,n,rn,gn):\n        self.n=n;self.rn={k:i for i,k in enumerate(rn)};self.gn={k:i for i,k in enumerate(gn)}\n        self.model=None;self.A=np.zeros((n,5,5));self.b=np.zeros((n,5));self.beta=np.zeros((n,5));self.bgcount=np.zeros(n)\n        self.ring=np.full((2881,n),np.nan,np.float32);self.short=np.full((36,n),np.nan,np.float32);self.week=np.full(2881,-1,int);self.t=-1;self.lastQ=None\n    def step(self,X,G):\n        n=self.n;xx={k:np.asarray(X[:,i],float) for k,i in self.rn.items()};gg={k:float(G[i])for k,i in self.gn.items()}\n        T=xx[\'measured_K\'];Q=xx[\'observed_net_kW\'];O=xx[\'outdoor_K\'];P=gg[\'headcount_gateway\']\n        valid=np.isfinite(T)&np.isfinite(Q)&np.isfinite(O)&(xx[\'previous2_water_run\']<.5)\n        if self.model is None:self.model=HighPassROM(n,np.where(np.isfinite(xx[\'gain_K_per_kW\']),xx[\'gain_K_per_kW\'],.4),forget=.9995,prior=.1)\n        m=self.model\n        # Invalid samples do not enter model, nor generate trusted thermal heat.\n        T=np.where(np.isfinite(T),T,295.);Q=np.where(np.isfinite(Q),Q,0.);O=np.where(np.isfinite(O),O,295.)\n        m.observe(T,Q,O,None,valid);self.t+=1;t=self.t\n        g=np.maximum(.07,m.w[:,0]);heat=m.d/g\n        hour=gg[\'clock_hour\'];week=int(gg[\'weekday\'])if np.isfinite(gg[\'weekday\'])else -1\n        slab=xx[\'slab_gap_K\'];slab=np.where(np.isfinite(slab),slab,0.)\n        phi=np.stack([np.ones(n),(O-T)/10.,slab/4.,np.full(n,np.sin(2*np.pi*hour/24)) if np.isfinite(hour)else np.zeros(n),np.full(n,np.cos(2*np.pi*hour/24)) if np.isfinite(hour)else np.zeros(n)],axis=1)\n        bg=np.sum(phi*self.beta,axis=1)\n        # Background fitted solely under observed whole-building vacancy,\n        # independent of unobservable per-room occupancy.\n        if P==0:\n            ok=valid&(m.count>=4)\n            self.A*=.9998;self.b*=.9998\n            self.A+=ok[:,None,None]*phi[:,:,None]*phi[:,None,:]\n            self.b+=ok[:,None]*phi*heat[:,None];self.bgcount+=ok\n            if t%6==0:\n                try:self.beta=np.linalg.solve(self.A+np.diag([2.,5.,8.,8.,8.])[None],self.b[...,None])[...,0]\n                except np.linalg.LinAlgError:pass\n        resid=heat-bg\n        trusted=valid&(self.bgcount>=8)&(m.count>=12)\n        resid=np.where(trusted,resid,np.nan);mean=np.nanmedian(resid)if np.isfinite(resid).any()else np.nan\n        rel=resid-mean\n        area=xx[\'area_cells\'];area=np.where(np.isfinite(area)&(area>0),area,1.)\n        scaled=resid/np.maximum(np.sqrt(area/np.median(area)),.2)\n        scaled=scaled-(np.nanmedian(scaled)if np.isfinite(scaled).any()else np.nan)\n        self.ring[t%2881]=resid;self.week[t%2881]=week;self.short[t%36]=resid\n        def avg(w):\n            z=self.short[(t-np.arange(min(w,t+1)))%36];good=np.isfinite(z);cnt=good.sum(0)\n            return np.divide(np.where(good,z,0).sum(0),cnt,out=np.full(n,np.nan),where=cnt>0)\n        def lag(k):return self.ring[(t-k)%2881]if t>=k else np.full(n,np.nan)\n        def prior(d):\n            ix=t-288*np.arange(1,d+1);valid_d=(ix>=0)&((self.week[ix%2881]<5)==(week<5));z=self.ring[ix%2881];good=valid_d[:,None]&np.isfinite(z)\n            w=(1./np.arange(1,d+1))[:,None]*good;sw=w.sum(0)\n            return np.divide((np.where(good,z,0)*w).sum(0),sw,out=np.full(n,np.nan),where=sw>0)\n        avg3,avg12,avg36=avg(3),avg(12),avg(36);p1,p5,p10=prior(1),prior(5),prior(10)\n        rank=np.full(n,np.nan);ids=np.flatnonzero(np.isfinite(rel))\n        if ids.size:rank[ids[np.argsort(rel[ids],kind=\'stable\')]]=np.arange(len(ids))/max(1,len(ids)-1)\n        rel12=avg12-(np.nanmedian(avg12)if np.isfinite(avg12).any()else np.nan)\n        dd=resid-lag(3);rel_delta=dd-(np.nanmedian(dd)if np.isfinite(dd).any()else np.nan)\n        qdiff=Q-self.lastQ if self.lastQ is not None else np.zeros(n);self.lastQ=Q.copy()\n        Z=np.stack([heat,bg,resid,rel,scaled,g,m.err1,np.log1p(m.excitation),np.log1p(self.bgcount),avg3,avg12,avg36,resid-lag(3),resid-lag(12),p1,p5,p10,resid-p5,rel12,rel_delta,rank,qdiff],axis=-1).astype(np.float32)\n        Z[~np.isfinite(Z)]=np.nan\n        return Z\n')

_v81_install_helper('_g8v81_adaptive_stream_features', '"""Incremental exact-order public-feature adapter for the research return head.\nFixed-size ring, never stores true room count or evaluator signals. This is\nnot integrated into V81. The context clock is the causal request index.\n"""\nimport numpy as np\nclass OnlineReturnFeatures:\n    HISTORY=10*288+1\n    def __init__(self,rooms,room_names,global_names,pred_names):\n        self.R=rooms;self.rn=list(room_names);self.gn=list(global_names);self.pn=list(pred_names);self.t=-1\n        self.daily=np.full((self.HISTORY,rooms,2),np.nan,np.float32)\n        self.weekday=np.full(self.HISTORY,np.nan,np.float32)\n        self.short=np.full((36,rooms,6),np.nan,np.float64)\n        self.names=None\n    def step(self,X,G,P):\n        X=np.asarray(X,float);G=np.asarray(G,float);P=np.asarray(P,float);R=self.R\n        assert X.shape==(R,len(self.rn)) and G.shape==(len(self.gn),) and P.shape==(R,len(self.pn))\n        self.t+=1;t=self.t;xx=dict(zip(self.rn,X.T));gg=dict(zip(self.gn,G));pp=dict(zip(self.pn,P.T))\n        def b(v):return np.broadcast_to(np.asarray(v),(R,))\n        def relative(v):\n            m=np.isfinite(v);return v-np.mean(v[m]) if m.any() else np.full(R,np.nan)\n        features=[];names=[]\n        def add(k,v):features.append(b(v));names.append(k)\n        hour=gg[\'clock_hour\'];weekday=gg[\'weekday\'];head=gg[\'headcount_gateway\']\n        for k,v in [\n          (\'hour_sin\',np.sin(2*np.pi*hour/24)),(\'hour_cos\',np.cos(2*np.pi*hour/24)),\n          (\'weekday_sin\',np.sin(2*np.pi*weekday/7)),(\'weekday_cos\',np.cos(2*np.pi*weekday/7)),\n          (\'is_weekend\',float(weekday>=5)),(\'headcount_per_room\',head/R),(\'headcount_delta_per_room\',gg[\'headcount_delta\']/R),\n          (\'schedule_now\',gg[\'schedule_now\']),(\'schedule_soon\',gg[\'schedule_soon\']),(\'days_experience\',t/288.),(\'log_num_rooms\',np.log1p(R))]:add(k,v)\n        base=pp[\'base_supported\']>.5;scaled=pp[\'scaled_supported\']>.5\n        add(\'v72_base_supported\',base);add(\'v72_scaled_supported\',scaled)\n        for k in (\'room_supported\',\'room_evidence_supported\',\'p_vacant_now\',\'p_vacant_action\',\'p_joint_vacant\',\'expected_now\',\'expected_action\',\'present_p0\',\'present_mean\',\'present_sd\',\'future60_supported\',\'future60_p0\',\'future60_mean\',\'future60_sd\',\'matching_days\',\'complete_weekdays\',\'scaled_p0\',\'scaled_p_action\',\'scaled_p_joint\',\'scaled_mean\',\'scaled_action_mean\',\'profile_urgency\',\'profile_lead_slot\',\'profile_matching_days\'):add(\'v72_\'+k,pp[k])\n        p0=np.where(base,pp[\'p_vacant_action\'],np.where(scaled,pp[\'scaled_p_action\'],np.nan));mu=np.where(base,pp[\'expected_action\'],np.where(scaled,pp[\'scaled_action_mean\'],np.nan));pn=np.where(base,pp[\'p_vacant_now\'],np.where(scaled,pp[\'scaled_p0\'],np.nan))\n        add(\'effective_p_action\',p0);add(\'effective_p_now\',pn);add(\'effective_expected_count\',mu)\n        lo=gg[\'comfort_low_K\'];hi=gg[\'comfort_high_K\'];meas=xx[\'measured_K\'];out=xx[\'outdoor_K\']\n        for k,v in [\n         (\'measured_minus_high\',meas-hi),(\'measured_minus_low\',meas-lo),(\'outside_minus_room\',out-meas),(\'outside_minus_high\',out-hi),\n         (\'room_delta\',xx[\'delta_measured_K\']),(\'innovation\',xx[\'innovation_kW\']),(\'innovation_relative\',relative(xx[\'innovation_kW\'])),\n         (\'gain\',xx[\'gain_K_per_kW\']),(\'memory\',xx[\'thermal_memory\']),(\'sigma\',xx[\'prediction_sigma_K\']),(\'idle_minus_current\',xx[\'idle_pred_K\']-xx[\'current_pred_K\']),\n         (\'current_minus_high\',xx[\'current_pred_K\']-hi),(\'slab_gap\',xx[\'slab_gap_K\']),(\'slab_coupling\',xx[\'slab_coupling\']),(\'ua_env\',xx[\'ua_env\']),\n         (\'observed_net\',xx[\'observed_net_kW\']),(\'pending_net\',xx[\'pending_net_kW\']),(\'log_area\',np.log1p(np.maximum(0,xx[\'area_cells\']))),\n         (\'relative_area\',relative(np.log1p(np.maximum(0,xx[\'area_cells\'])))),(\'wall_exposure\',xx[\'wall_exposure\']),(\'ahu_area_fraction\',xx[\'ahu_area_fraction\']),\n         (\'stable\',xx[\'stable\']),(\'previous1_damper\',xx[\'previous1_damper_cmd\']),(\'previous1_valve\',xx[\'previous1_valve_cmd\']),(\'previous1_run\',xx[\'previous1_ahu_run\']),\n         (\'previous1_sat\',xx[\'previous1_ahu_sat_cmd\']),(\'previous1_pressure\',xx[\'previous1_ahu_pressure_cmd\']),(\'damper_change\',xx[\'previous1_damper_cmd\']-xx[\'previous2_damper_cmd\']),\n         (\'temp_relative\',relative(meas)),(\'delta_relative\',relative(xx[\'delta_measured_K\'])),(\'innovation_per_area\',xx[\'innovation_kW\']/np.maximum(1.,xx[\'area_cells\']))]:add(k,v)\n        slot=t%self.HISTORY;self.daily[slot,:,0]=p0;self.daily[slot,:,1]=mu;self.weekday[slot]=weekday\n        sr=t%36;self.short[sr]=np.stack([p0,mu,b(head/R),xx[\'innovation_kW\'],xx[\'delta_measured_K\'],out],-1)\n        rolling={}\n        for h in (3,12,36):\n            z=self.short[(t-np.arange(min(h,t+1)))%36];good=np.isfinite(z);n=good.sum(0)\n            rolling[h]=np.divide(np.where(good,z,0).sum(0),n,out=np.full((R,6),np.nan),where=n>0)\n        keys=(\'p_action\',\'expected_count\',\'headcount\',\'innovation\',\'delta\',\'outdoor\')\n        for j,k in enumerate(keys):\n            for h in (3,12,36):add(k+\'_rolling\'+str(h),rolling[h][:,j])\n            for h in (1,6,12):add(k+\'_change\'+str(h),self.short[sr,:,j]-(self.short[(t-h)%36,:,j] if t>=h else np.nan))\n        starts=t-288*np.arange(1,11)\n        idx=starts[:,None]+np.arange(36)[None,:]\n        prior=self.daily[idx%self.HISTORY].astype(np.float64);prior[starts<0]=np.nan\n        same=(starts>=0)&((self.weekday[starts%self.HISTORY]<5)==(weekday<5))\n        wt=(1./np.arange(1,11))*same\n        def combine(x,days):\n            good=np.isfinite(x[:days]);w=wt[:days,None]*good;ws=w.sum(0)\n            return np.divide((np.where(good,x[:days],0)*w).sum(0),ws,out=np.full(R,np.nan),where=ws>0),ws\n        for h in (3,6,12,24,36):\n            z=prior[:,:h,:,0];valid=np.isfinite(z).all(1);m=np.where(valid,np.min(np.where(np.isfinite(z),z,1.),axis=1),np.nan)\n            add(\'prior_day_vacancy_min_\'+str(h),m[0])\n            for d in (5,10):\n                value,w=combine(m,d);add(\'daily\'+str(d)+\'_vacancy_min_\'+str(h),value)\n                if h==12:add(\'daily\'+str(d)+\'_history_weight\',w)\n        for h in (1,12,36):\n            z=prior[:,:h,:,1];valid=np.isfinite(z).all(1);m=np.where(valid,np.mean(np.where(np.isfinite(z),z,0.),axis=1),np.nan)\n            for d in (5,10):\n                value,_=combine(m,d);add(\'daily\'+str(d)+\'_count_mean_\'+str(h),value)\n        for j,k in enumerate((\'p_action\',\'expected\')):\n            for dd,word in ((288,\'yesterday\'),(576,\'two_days_ago\')):\n                add(k+\'_\'+word,self.daily[(t-dd)%self.HISTORY,:,j] if t>=dd else np.nan)\n        f=np.stack(features,-1).astype(np.float32);f[~np.isfinite(f)]=np.nan\n        if self.names is None:self.names=names\n        else:assert self.names==names\n        return f\n')


_v81_install_helper('_g8v81_adaptive_v82_runtime', '"""Only the count model feature adapter is used by production V81."""\nimport math\nimport numpy as np\n\nPRED_NAMES=[\'base_supported\',\'scaled_supported\',\'room_supported\',\'room_evidence_supported\',\'p_vacant_now\',\'p_vacant_action\',\'p_joint_vacant\',\'expected_now\',\'expected_action\',\'present_p0\',\'present_mean\',\'present_sd\',\'future60_supported\',\'future60_p0\',\'future60_mean\',\'future60_sd\',\'matching_days\',\'complete_weekdays\',\'admission_score\',\'scaled_p0\',\'scaled_p_action\',\'scaled_p_joint\',\'scaled_mean\',\'scaled_action_mean\',\'profile_urgency\',\'profile_lead_slot\',\'profile_matching_days\']\n\ndef prediction_frame(actor,R):\n    """Exact existing collector schema; no private or prospective label."""\n    def vec(x):\n        try:\n            y=np.asarray(x,float)\n            return y if y.shape==(R,) else np.full(R,np.nan)\n        except (TypeError,ValueError):return np.full(R,np.nan)\n    def scalar(x):\n        try:\n            v=float(x);return v if math.isfinite(v) else np.nan\n        except (TypeError,ValueError):return np.nan\n    p=getattr(actor,\'_v72_prediction\',None)\n    z=np.full((R,len(PRED_NAMES)),np.nan,np.float32)\n    z[:,0:3]=0.;z[:,12]=0.\n    if not isinstance(p,dict):return z\n    supported=bool(p.get(\'supported\',False));z[:,0]=float(supported)\n    sc=p.get(\'v75_scaled_prediction\')\n    if isinstance(sc,dict) and sc.get(\'supported\',False):\n        z[:,1]=1.\n        for j,k in zip(range(19,24),(\'raw_p0\',\'raw_p_action\',\'raw_p_joint\',\'expected_count_now\',\'expected_count_action\')):z[:,j]=vec(sc.get(k))\n        z[:,3]=vec(sc.get(\'room_evidence_supported\'))\n    if supported:\n        z[:,2]=vec(p.get(\'room_supported\',getattr(actor,\'_v72_room_valid\',None)))\n        if np.isfinite(z[:,2]).sum()==0:z[:,2]=vec(getattr(actor,\'_v72_room_valid\',None))\n        for j,k in zip(range(4,9),(\'vacancy_now\',\'vacancy_action\',\'p_joint_vacant\',\'expected_count_now\',\'expected_count_action\')):z[:,j]=vec(p.get(k))\n        z[:,18]=vec(p.get(\'admission_score\'))\n        cp=p.get(\'count_prediction\')\n        if isinstance(cp,dict) and cp.get(\'supported\',False):\n            z[:,16]=scalar(cp.get(\'matching_history_days\'));z[:,17]=scalar(cp.get(\'completed_observed_weekdays\'))\n            for part,cols in [(\'current\',(9,10,11)),(\'future_60min\',(13,14,15))]:\n                d=cp.get(part)\n                if not isinstance(d,dict) or not d.get(\'supported\',False):continue\n                q=np.asarray(d.get(\'distribution\'),float)\n                if q.ndim!=2 or q.shape[0]!=R or not np.isfinite(q).all() or np.any(q<0) or not np.allclose(q.sum(1),1.,atol=2e-6):continue\n                k=np.arange(q.shape[1]);mu=q@k;sd=np.sqrt(np.maximum(0.,q@(k*k)-mu*mu))\n                z[:,cols[0]]=q[:,0];z[:,cols[1]]=mu;z[:,cols[2]]=sd\n                if part==\'future_60min\':\n                    if tuple(d[\'interval_minutes\'])!=(55,60) or d.get(\'conditioned_on_future_total\') is not False:raise ValueError(\'forecast contract\')\n                    z[:,12]=1.\n    intent=getattr(actor,\'_v73_planning_intent\',None)\n    if isinstance(intent,dict):\n        z[:,24]=vec(intent.get(\'urgency\'));z[:,25]=vec(intent.get(\'lead_slot\'));z[:,26]=scalar(intent.get(\'matching_complete_days\'))\n    return z\n\ndef preview_features(stream,X,G,P):\n    """Rollback just the touched ring slots, not the full building archive."""\n    old_t=stream.t;old_names=stream.names\n    p=(old_t+1)%stream.HISTORY;q=(old_t+1)%36\n    a=stream.daily[p].copy();w=stream.weekday[p].copy();b=stream.short[q].copy()\n    try:\n        F=stream.step(X,G,P);names=list(stream.names)\n        return F,names\n    finally:\n        stream.daily[p]=a;stream.weekday[p]=w;stream.short[q]=b\n        stream.t=old_t;stream.names=old_names\n')

_v81_install_helper('_g8v81_adaptive_diff_observer', '"""Public causal thermal impulse observer from alternative trajectory fits.\nKnown HVAC response is subtracted from each matured measurement; latent\nenvironment/occupant heat is updated online, never taken from a replay.\n"""\nimport numpy as np\nclass DiffObserver:\n def __init__(self,G,taus,trend=.3,adapt=.04,clip=.2,diagonal=False):\n  self.G=np.array(G,float);self.G0=self.G[0].copy();self.n=len(self.G0);self.alpha=1/np.asarray(taus,float)\n  self.trend=trend;self.adapt=adapt;self.clip=clip;self.diagonal=diagonal;self.reset()\n def reset(self):\n  self.E=np.zeros((len(self.alpha),self.n));self.H=None;self.d=np.zeros(self.n);self.q=None;self.temp=None;self.t=0;self.scale=np.ones(self.n);self.pending={}\n  self.err=np.zeros((3,self.n));self.nerr=np.zeros((3,self.n));self.errnative=np.zeros((3,self.n));self.bias=np.zeros((3,self.n))\n def slow(self,E):\n  return np.einsum(\'kij,kj->i\',self.G[1:],E)\n def solve(self,F,air,intercept):\n  B=self.G0*self.scale[:,None]\n  if self.diagonal:return (F+np.diag(B)*intercept)/(1+np.diag(B)*air)\n  return np.linalg.solve(np.eye(self.n)+B*air[None,:],F+B@intercept)\n def step(self,T,Q,pa,pi,phase,people,good=True):\n  T=np.asarray(T,float);Q=np.asarray(Q,float);pa=np.asarray(pa,float);pi=np.asarray(pi,float)\n  if not good or not np.isfinite(np.r_[T,Q,pa,pi]).all():\n   self.reset();return None\n  self.t+=1;t=self.t\n  # Factual outcome is only matured after two public callbacks.\n  old=self.pending.pop(t,None)\n  if old is not None:\n   ph,native,pred=old;e=T-pred;en=T-native;eta=1/np.minimum(self.nerr[ph]+1,96)\n   self.err[ph]+=eta*(abs(e)-self.err[ph]);self.errnative[ph]+=eta*(abs(en)-self.errnative[ph]);self.bias[ph]+=eta*(e-self.bias[ph]);self.nerr[ph]+=1\n  # Gain calibration from command/temperature differences. Strong excitation\n  # and stable aggregate count only; no ground-truth occupancy or loss.\n  slow=self.slow(self.E)\n  if self.q is not None and self.adapt>0 and self.last_people==people:\n   qd=Q-self.q;gd=self.G0@qd\n   # Difference of latent H should normally be small; adapt scale only on\n   # informative changes, preventing observations under steady commands\n   # from corrupting the identified gain.\n   pred=self.temp+(slow-self.last_slow)+self.scale*gd+self.d\n   e=T-pred;mask=abs(gd)>.08\n   self.scale=np.clip(self.scale+np.where(mask,self.adapt*np.clip(e,-.20,.20)*gd/(.04+gd*gd),0.),.65,1.35)\n  H=T-self.scale*(self.G0@Q)-slow\n  if self.H is not None:\n   dh=np.clip(H-self.H,-self.clip,self.clip);self.d=(1-self.trend)*self.d+self.trend*dh\n  self.H=H;self.q=Q.copy();self.temp=T.copy();self.last_slow=slow;self.last_people=people\n  self.E+=self.alpha[:,None]*(Q-self.E)\n  # Extrapolate unobserved background for pending and candidate steps.\n  H1=H+self.d\n  F1=H1+self.slow(self.E)\n  cur=self.solve(F1,pa,pi);Q1=pi-pa*cur\n  E1=self.E+self.alpha[:,None]*(Q1-self.E)\n  F2=H+2*self.d+self.slow(E1)\n  self.E1=E1;self.H2=H+2*self.d;self.F2=F2;self.Q1=Q1;self.cur=cur\n  # Bias correction capped; all learning based on prior predictions.\n  return cur,F2,self.G0*self.scale[:,None],self.err[phase],self.nerr[phase],self.errnative[phase]\n def commit(self,F,air,intercept,native,phase):\n  T=self.solve(F,air,intercept);self.pending[self.t+2]=(phase,np.array(native,float),T.copy());return T\n')

_v81_install_helper('_g8v81_adaptive_rom_context', '"""Transactional causal thermal-state context, no simulator or scorer."""\nimport copy,numpy as np\nfrom _g8v81_adaptive_diff_observer import DiffObserver\nclass RomContext:\n def __init__(self,n,rn,gn,path,cfg):\n  self.n=n;self.rn=list(rn);self.gn=list(gn);self.art=np.load(path);self.cfg=cfg;self.reset()\n def reset(self):\n  self.obs=None;self.frame=None;self.clock=None;self.previews={}\n def begin(self,f):\n  self.previews.clear();self.frame=f\n  if f is None:self.reset();return\n  k=f[0]\n  if self.clock is not None and (k-self.clock)%2016!=1:self.reset();self.frame=f\n  self.clock=k\n def phase(self,G,a):\n  now=G[self.gn.index(\'schedule_now\')]>.5;h=G[self.gn.index(\'clock_hour\')];m=a.baseline.morning;e=a.baseline.evening\n  if not now or h<m+1.5:return 0\n  if h>=e-3:return 2\n  return 1\n def prepare(self,a,X,G):\n  if self.frame is None or a._v72_call_tick!=self.clock:return None\n  if id(a) in self.previews:return self.previews[id(a)][1]\n  xx=dict(zip(self.rn,X.T));gg=dict(zip(self.gn,G));cfg=self.cfg();n=self.n\n  if self.obs is None:\n   if cfg.get(\'rom_full\',False):\n    # Explicit same-building diagnostic, never silently map a different\n    # floor plan by room numbers.\n    names=[]\n    fields=a.baseline.building_meta_data[\'observation_field_names\']\n    for u in a.baseline.ahus:\n     for z in u[\'zones\']:names.append(fields[z[\'temperature\']].split(\'_zone_air_temperature\')[0].replace(\'VAV_\',\'room_\'))\n    ref=list(self.art[\'room_names\'])\n    if len(ref)!=n or set(names)!=set(ref):return None\n    ids=np.array([ref.index(v)for v in names]);W=self.art[\'G\'][:,ids][:,:,ids]\n    if not np.allclose(xx[\'area_cells\'],self.art[\'area\'][ids],rtol=0.,atol=.01):return None\n   else:\n    g=np.clip(float(self.art[\'generic_gain\'])/np.sqrt(np.maximum(1,xx[\'area_cells\'])),.07,1.8)\n    W=np.stack([np.diag(g*k)for k in self.art[\'generic_decay\']])\n   ob=DiffObserver(W,self.art[\'taus\'],trend=float(cfg.get(\'rom_trend\',.4)),adapt=float(cfg.get(\'rom_adapt\',.03)),diagonal=not cfg.get(\'rom_full\',False))\n  else:ob=copy.deepcopy(self.obs)\n  ph=self.phase(G,a)\n  good=np.isfinite(xx[\'observed_net_kW\']).all() and np.nan_to_num(xx[\'previous2_water_run\'],nan=0.).max()<.5 and np.nan_to_num(xx[\'previous1_water_run\'],nan=0.).max()<.5\n  z=ob.step(xx[\'measured_K\'],xx[\'observed_net_kW\'],xx[\'pending_conductance_kW_per_K\'],xx[\'pending_intercept_kW\'],ph,gg[\'headcount_gateway\'],good)\n  if z is None:self.previews[id(a)]=(ob,None,ph);return None\n  cur,F,W,err,nerr,native=z\n  payload=dict(cur=cur.copy(),F=F.copy(),G=W.copy(),E1=ob.E1.copy(),H2=ob.H2.copy(),drift=ob.d.copy(),slowG=ob.G[1:].copy(),alpha=ob.alpha.copy(),q1=ob.Q1.copy(),err=err.copy(),nerr=nerr.copy(),native_err=native.copy(),phase=ph)\n  self.previews[id(a)]=(ob,payload,ph);return payload\n def commit(self,a,X,G):\n  self.prepare(a,X,G)\n  if id(a) not in self.previews:self.reset();return None\n  self.obs,z,ph=self.previews[id(a)]\n  if z is None:return None\n  x=a.response.pending;intercept=np.asarray(x[0],float);air=np.asarray(x[1],float)\n  if not np.isfinite(np.r_[air,intercept]).all():return None\n  xx=dict(zip(self.rn,X.T));native=(xx[\'idle_pred_K\']+xx[\'gain_K_per_kW\']*intercept)/(1+xx[\'gain_K_per_kW\']*air)\n  return self.obs.commit(z[\'F\'],air,intercept,native,ph)\n')

_v81_install_helper('_g8v81_adaptive_rom_live', '"""Causal high-pass physics model bound to final committed command archive."""\nfrom _g8v81_adaptive_rom_highpass import HighPassROM\nimport numpy as np\nclass OnlineROM:\n    def __init__(self,n,initial_gain):\n        self.model=HighPassROM(n,initial_gain,forget=.9995,prior=.1)\n        self.pending=None;self.preds={};self.n=n;self.counters={}\n    @staticmethod\n    def physical(p):\n        x=np.asarray(p[\'x\'],float);air=x[:,7];intercept=x[:,8]+air*x[:,0]\n        return air,intercept\n    def reset(self):\n        self.model.reset_sequence();self.pending=None;self.preds.clear()\n    def observe(self,key,T,p,next_,now):\n        if p is None:\n            self.model.reset_sequence();self.pending=None;return\n        air,I=self.physical(p);Q=I-air*np.asarray(T,float)\n        valid=(np.asarray(p[\'mode\'])>=0)&np.isfinite(Q)&np.isfinite(T)&(p[\'now\']==now)\n        # Compare forecasts issued at k-2 before updating any weights.\n        forecast=self.preds.pop(key,None)\n        if forecast is not None:\n            y,native,mode,ok=forecast\n            self.model.evaluate(np.asarray(T),y,native,mode,ok&valid)\n        self.model.observe(T,Q,None,None,valid);self.pending=next_\n    def state(self,sl=None):\n        m=self.model\n        if self.pending is None or m.T is None:return None\n        ids=np.arange(self.n) if sl is None else np.arange(self.n)[sl]\n        aa,ii=self.physical(self.pending)\n        aa=aa[ids];ii=ii[ids]\n        mode=np.asarray(self.pending[\'mode\'])[ids]\n        good=m.good[ids]&(mode>=0)&np.isfinite(aa)&np.isfinite(ii)\n        x,q,e=m.advance(m.T[ids],m.Q[ids],m.E[:,ids],aa,ii,ids=ids)\n        F,g=m.free(x,q,e,ids=ids)\n        # effective first memory estimated from positive delayed impulse\n        mem=np.clip(np.sum(m.w[ids,1:]*m.alpha*(1-m.alpha),axis=1)/np.maximum(g,.07),.05,.95)\n        trust=m.trusted(1)[ids]&good\n        err=m.err_model[1,ids]\n        return x,F,g,mem,err,trust,q,e,good\n    def forecast(self,sl,outside,people):\n        x=self.state(sl)\n        return x[:6] if x is not None else None\n    def enqueue(self,key,x,pred,mode):\n        q=self.state()\n        if q is None:return\n        x1,F,g,mem,e,tr,Q,E,good=q\n        U=np.asarray(x,float);air=U[:,7];I=U[:,8]+air*U[:,0]\n        y=(F+g*I)/(1.+g*air)\n        self.preds[(key+2)%2016]=(y.copy(),np.asarray(pred,float).copy(),np.asarray(mode,int).copy(),good.copy())\n')

_v81_install_helper('_g8v81_adaptive_opening_prior_features', '"""Public static causal features for cross-building opening thermal rebound."""\nimport numpy as np\ndef prior_features(X,G,rn,gn,morning,evening,h=0):\n    X=np.asarray(X,float);G=np.asarray(G,float);n=len(X);r=dict(zip(rn,X.T));g=dict(zip(gn,G))\n    b=lambda x:np.full(n,float(x))\n    T=r[\'measured_K\'];O=r[\'outdoor_K\'];lo=g[\'comfort_low_K\'];hi=g[\'comfort_high_K\'];hr=g[\'clock_hour\']\n    area=np.maximum(1.,r[\'area_cells\']);rel=lambda x:x-np.nanmedian(x)\n    feat=[T-hi,T-lo,r[\'current_pred_K\']-hi,r[\'idle_pred_K\']-hi,r[\'idle_pred_K\']-r[\'current_pred_K\'],O-T,O-hi,r[\'delta_measured_K\'],r[\'gain_K_per_kW\'],r[\'thermal_memory\'],r[\'prediction_sigma_K\'],r[\'slab_gap_K\'],r[\'slab_coupling\'],r[\'ua_env\'],r[\'observed_net_kW\'],r[\'pending_net_kW\'],r[\'pending_net_kW\']-r[\'observed_net_kW\'],r[\'observed_conductance_kW_per_K\'],r[\'pending_conductance_kW_per_K\'],r[\'innovation_kW\'],r[\'innovation_centered_kW\'],np.log1p(area),np.log(area)-np.nanmedian(np.log(area)),r[\'wall_exposure\'],r[\'ahu_area_fraction\'],rel(T),rel(r[\'delta_measured_K\']),rel(r[\'pending_net_kW\']),r[\'previous1_ahu_run\'],r[\'previous2_ahu_run\'],r[\'previous1_ahu_sat_cmd\'],r[\'previous2_ahu_sat_cmd\'],r[\'previous1_damper_cmd\']-r[\'previous2_damper_cmd\'],\n          b(g[\'headcount_gateway\']/n),b(g[\'headcount_delta\']/n),b(g[\'schedule_now\']),b(g[\'schedule_soon\']),b(np.clip((hr-morning)*12,-48.,48.)),b(np.clip((hr-evening)*12,-48.,48.)),b(g[\'skip_adapt\']),b(h),b(g[\'day_steps\'])]\n    return np.stack(feat,axis=1).astype(np.float32)\n')

_v81_install_helper('_g8v81_adaptive_pulse_context', '"""Transactional public pulse estimator for research actor callbacks."""\nimport numpy as np,copy\nimport _g8v81_adaptive_assets as joblib\nfrom _g8v81_adaptive_pulse_features import event_features\nfrom _g8v81_adaptive_flow_occupancy import FlowOccupancy\nfrom _g8v81_adaptive_pulse_filter import PulseFilter\nclass PulseContext:\n def __init__(self,n,rn,gn,model_path=None):\n  self.n=n;self.rn=list(rn);self.gn=list(gn);self.model=joblib.load(model_path) if self.event_strength>0 else None;self.reset()\n def reset(self):\n  self.filter=None;self.flow=None;self.day_peak=0.;self.lastq=None;self.x1=self.x2=self.g1=None;self.clock=None;self.frame=None;self.frames={};self.previews={}\n def begin(self,frame):\n  self.frames.clear();self.previews.clear();self.frame=frame\n  if frame is None:self.reset();return\n  k=frame[0]\n  if self.clock is not None and (k-self.clock)%2016!=1:self.reset();self.frame=frame\n  self.clock=k\n def capture(self,a,X,G):\n  if self.frame is not None and X.shape==(self.n,len(self.rn)) and G.shape==(len(self.gn),):\n   self.frames[id(a)]=(a,X.copy(),G.copy());self.previews.pop(id(a),None)\n def prepare(self,a):\n  q=self.frames.get(id(a))\n  if q is None or q[0] is not a or self.frame is None or a._v72_call_tick!=self.clock:return None\n  if id(a) in self.previews:return self.previews[id(a)][0]\n  X,G=q[1:];xx=dict(zip(self.rn,X.T));gg=dict(zip(self.gn,G))\n  if not np.allclose(xx[\'measured_K\'],self.frame[1],rtol=0.,atol=5e-5):return None\n  f=copy.deepcopy(self.filter) if self.filter is not None else PulseFilter(self.n,noise=self.noise,sensitivity=self.sensitivity,churn=self.churn,capprior=self.capprior,event_strength=self.event_strength,belief_mix=getattr(self,"belief_mix",0.),soft_cap=getattr(self,"soft_cap",.01))\n  actualq=xx[\'observed_net_kW\'];dq=actualq-self.lastq if self.lastq is not None else np.zeros(self.n)\n  likelihood=None\n  if self.model is not None and self.x1 is not None and self.x2 is not None and self.g1 is not None:\n   Z=event_features(X,self.x1,self.x2,G,self.g1,self.rn,self.gn);p=self.model.predict_proba(Z);likelihood=np.full((self.n,5),.0001)\n   for j,k in enumerate(self.model.classes_):likelihood[:,int(k)+2]=p[:,j]\n  dist=f.step(gg[\'headcount_gateway\'],xx[\'innovation_kW\'],xx[\'stable\']>.5,xx[\'delta_measured_K\'],dq,likelihood)\n  if dist is None:return None\n  flow=None\n  if getattr(self,\'flow_enabled\',False) and likelihood is not None:\n   flow=copy.deepcopy(self.flow) if self.flow is not None else FlowOccupancy(self.n,capprior=self.capprior,penalty=getattr(self,\'flow_penalty\',2.),excess_penalty=.15,margin_enabled=getattr(self,\'flow_margin_enabled\',False),alt_enabled=not getattr(self,\'flow_margin_enabled\',False),state_weight=getattr(self,\'flow_state_weight\',0.))\n   N=int(f.Nstate)\n   solve=True\n   if getattr(self,\'flow_deferred\',False):\n    now=float(gg[\'headcount_gateway\']);daypk=max(now,self.day_peak);buildingpk=max(daypk,float(gg[\'observed_peak_people\']))\n    solve=daypk>=.5*max(1.,buildingpk) and now<.70*daypk\n   got=flow.observe(N,likelihood,state_prob=getattr(self,"state_prob",None),solve=solve)\n   if got is not None:\n    c,c2=got;idx=np.arange(dist.shape[1]);emp=.75*(idx[None]==c[:,None])+.25*(idx[None]==c2[:,None])\n    if getattr(self,\'flow_margin_enabled\',False):\n     w=.3+.65*(1-np.exp(-flow.margin/max(.1,getattr(self,\'flow_gap_temp\',2.))))\n     mass=f.cond(w[:,None]*emp+(1-w[:,None])*f.q,N)\n    else:mass=f.cond(.85*emp+.15*f.q,N)\n    if mass is not None:\n     nnow=int(gg[\'headcount_gateway\']);now=f.transition(mass,N,nnow)\n     nf=int(np.clip(round(nnow+2*np.median(f.hist)),0,max(nnow,f.peak+max(2,self.n//6))))\n     dist=f.transition(now,nnow,nf)\n  mu=dist@np.arange(dist.shape[1]);pr=1-dist[:,0]\n  # Future probability should include possible hidden turnover and rising headcount.\n  fut=np.maximum(pr, np.clip(pr+(1-pr)*max(0.,np.mean(f.hist))*6/max(1.,self.n),0,1))\n  result=(X,G,None,mu,pr,np.array([0,6]),np.stack([mu,mu]),np.stack([pr,fut]))\n  self.previews[id(a)]=(result,f,actualq.copy(),flow);return result\n def commit(self,a):\n  result=self.prepare(a)\n  if result is None:self.reset();return None\n  _,self.filter,self.lastq,self.flow=self.previews[id(a)]\n  N=float(result[1][self.gn.index(\'headcount_gateway\')]);self.day_peak=max(self.day_peak,N) if N>0 else 0.\n  self.x2=self.x1;self.x1=result[0].copy();self.g1=result[1].copy()\n  return result[3],result[4]\n')

_v81_install_helper('_g8v81_adaptive_count_runtime', '"""Public-only causal room-count model adapter.\nFit artifact only from other buildings; no future room labels on controller.\n"""\nimport numpy as np\nimport _g8v81_adaptive_assets as joblib\nimport copy\nfrom _g8v81_adaptive_heat_signature import HeatSignature\nfrom _g8v81_adaptive_stream_features import OnlineReturnFeatures\nfrom _g8v81_adaptive_v82_runtime import PRED_NAMES,prediction_frame,preview_features\nclass CountContext:\n    def __init__(self,n,rn,gn,model_path):\n        self.n=n;self.rn=list(rn);self.gn=list(gn);self.model=joblib.load(model_path)\n        self.reset()\n    def reset(self):\n        self.stream=OnlineReturnFeatures(self.n,self.rn,self.gn,PRED_NAMES);self.clock=None;self.frame=None;self.frames={};self.previews={};self.heat=HeatSignature(self.n,self.rn,self.gn) if \'heat_names\' in self.model else None;self.heat_previews={}\n    def begin(self,frame):\n        self.frames.clear();self.previews.clear();self.heat_previews.clear();self.frame=frame\n        if frame is None:self.reset();return\n        k=frame[0]\n        if self.clock is not None and (k-self.clock)%2016!=1:self.reset();self.frame=frame\n        self.clock=k\n    def capture(self,a,X,G):\n        if self.frame is not None and X.shape==(self.n,len(self.rn)) and G.shape==(len(self.gn),):\n            self.frames[id(a)]=(a,X.copy(),G.copy());self.previews.pop(id(a),None)\n    def prepare(self,a):\n        q=self.frames.get(id(a))\n        if q is None or q[0] is not a or self.frame is None or a._v72_call_tick!=self.clock:return None\n        if id(a) in self.previews:return self.previews[id(a)]\n        X,G=q[1:];P=prediction_frame(a,self.n)\n        if not np.allclose(X[:,self.rn.index(\'measured_K\')],self.frame[1],rtol=0.,atol=5e-5):return None\n        F,names=preview_features(self.stream,X,G,P)\n        if names!=self.model[\'feature_names\']:raise ValueError(\'schema mismatch\')\n        Z=F[:,self.model[\'idx\']]\n        if self.heat is not None:\n            if tuple(self.model[\'heat_names\'])!=HeatSignature.NAMES:raise ValueError(\'heat schema\')\n            replica=copy.deepcopy(self.heat);zh=replica.step(X,G);Z=np.c_[Z,zh];self.heat_previews[id(a)]=replica\n        if \'iso_h\' in self.model:\n            hs=np.asarray(self.model[\'horizons\'],int)\n            zz=np.concatenate([np.c_[Z,np.full(len(Z),h/18.)] for h in hs],axis=0)\n            raw=self.model[\'clf\'].predict_proba(zz)[:,1].reshape(len(hs),self.n)\n            probs=np.stack([self.model[\'iso_h\'][int(h)].predict(raw[i])for i,h in enumerate(hs)])\n            means=np.maximum(0.,self.model[\'reg\'].predict(zz)).reshape(len(hs),self.n)\n            means=probs*np.clip(means/np.maximum(probs,.05),1.,12.)\n            prob=probs[0];mu=means[0]\n        else:\n            prob=np.clip(self.model[\'iso\'].predict(self.model[\'clf\'].predict_proba(Z)[:,1]),.005,.995)\n            mu=np.maximum(0.,self.model[\'reg\'].predict(Z))\n            mu=prob*np.clip(mu/np.maximum(prob,.05),1.,12.)\n            hs=np.array([0]);means=mu[None];probs=prob[None]\n        if not np.isfinite(means).all() or not np.isfinite(probs).all() or mu.sum()<=1.e-9:return None\n        result=(X,G,P,mu,prob,hs,means,probs);self.previews[id(a)]=result;return result\n    def commit(self,a):\n        result=self.prepare(a)\n        if result is None:self.reset();return None\n        X,G,P,mu,prob,*_=result\n        self.stream.step(X,G,P)\n        if self.heat is not None:self.heat=self.heat_previews[id(a)]\n        return mu,prob\n')

_v81_install_helper('_g8v81_adaptive_hybrid_context', '"""Transactional ensemble of independent thermal-event and heat signatures."""\nfrom _g8v81_adaptive_pulse_context import PulseContext\nfrom _g8v81_adaptive_count_runtime import CountContext as HeatContext\nimport numpy as np\nfrom _g8v81_adaptive_rom_context import RomContext\nclass HybridContext:\n def __init__(self,n,rn,gn,event_path,heat_path,config_provider,rom_path=None):\n  self.cfg=config_provider\n  class PC(PulseContext):\n   pass\n  cfg=self.cfg()\n  PC.noise=float(cfg.get(\'pulse_noise\',.025));PC.sensitivity=float(cfg.get(\'pulse_sensitivity\',0.));PC.churn=float(cfg.get(\'pulse_churn\',.002));PC.capprior=float(cfg.get(\'pulse_capprior\',2.));PC.event_strength=float(cfg.get(\'event_strength\',1.))\n  PC.belief_mix=float(cfg.get(\'belief_mix\',0.));PC.soft_cap=float(cfg.get(\'soft_cap\',.01));PC.flow_enabled=bool(cfg.get(\'flow_enabled\',False));PC.flow_deferred=bool(cfg.get(\'flow_deferred\',False));PC.flow_penalty=float(cfg.get(\'flow_penalty\',2.));PC.flow_margin_enabled=bool(cfg.get(\'flow_margin_enabled\',False));PC.flow_state_weight=float(cfg.get(\'flow_state_weight\',0.));PC.flow_gap_temp=float(cfg.get(\'flow_gap_temp\',2.))\n  self.pulse=PC(n,rn,gn,event_path);self.heat=HeatContext(n,rn,gn,heat_path);self.n=n;self.rom=RomContext(n,rn,gn,rom_path,self.cfg) if rom_path is not None else None;self.frames={};self.heat_history=[];self.last_clock=None\n def reset(self):\n  self.pulse.reset();self.heat.reset();self.frames.clear();self.heat_history.clear();self.last_clock=None\n  if self.rom is not None:self.rom.reset()\n def begin(self,f):\n  if f is None or (self.last_clock is not None and (f[0]-self.last_clock)%2016!=1):self.heat_history.clear()\n  self.last_clock=f[0] if f is not None else None\n  self.pulse.state_prob=self.heat_history[-3] if len(self.heat_history)>=3 else None\n  self.pulse.begin(f);self.heat.begin(f);self.frames.clear()\n  if self.rom is not None:self.rom.begin(f)\n def capture(self,a,X,G):\n  self.pulse.capture(a,X,G);self.heat.capture(a,X,G);self.frames[id(a)]=(X,G)\n def prepare(self,a):\n  v=self.pulse.prepare(a);h=self.heat.prepare(a)\n  a._r3_flow_gap=None;a._r3_flow_count=None;a._r3_heat_prob=None\n  preview=self.pulse.previews.get(id(a))\n  if preview is not None and preview[3] is not None and getattr(preview[3],"valid",False):\n   a._r3_flow_gap=preview[3].margin.copy();a._r3_flow_count=preview[3].last_count.copy()\n  if h is not None:a._r3_heat_prob=np.asarray(h[4],float).copy()\n  if self.rom is not None and id(a) in self.frames:\n   a._r3_rom=self.rom.prepare(a,*self.frames[id(a)])\n  if h is None:return v\n  if v is None:return h\n  cfg=self.cfg();alpha=float(cfg.get(\'pulse_blend\',0.))\n  if cfg.get(\'phase_blend\',False):\n   G=v[1];N=float(G[self.pulse.gn.index(\'headcount_gateway\')]);daypk=max(N,self.pulse.day_peak);buildingpk=max(daypk,float(G[self.pulse.gn.index(\'observed_peak_people\')]))\n   close=daypk>=.5*max(1.,buildingpk) and N<.70*daypk\n   open1=daypk<.70*max(1.,buildingpk) or (a.ctx_hod<a.baseline.morning+1.5)\n   phase=\'close\' if close else (\'open\' if open1 else \'core\')\n   a._r3_phase=phase\n   alpha=float(cfg.get(\'pulse_blend_\'+phase,alpha))\n  if alpha<=0:return h\n  p=alpha*v[4]+(1-alpha)*h[4];mu=alpha*v[3]+(1-alpha)*h[3]\n  # Future risk is no smaller than the current probability. Preserve heat\n  # prior and pulse forecast of aggregate arrival hazard.\n  q=np.maximum(p,alpha*v[7][-1]+(1-alpha)*h[7][-1])\n  return (v[0],v[1],h[2],mu,p,np.array([0,6]),np.stack([mu,mu]),np.stack([p,q]))\n def commit(self,a):\n  v=self.pulse.commit(a);h=self.heat.commit(a)\n  if getattr(self.pulse,\'flow_margin_enabled\',False):\n   self.heat_history.append(np.asarray(h[1],float).copy() if h is not None else np.full(self.n,.5))\n   self.heat_history=self.heat_history[-4:]\n  if self.rom is not None and id(a) in self.frames:self.rom.commit(a,*self.frames[id(a)])\n  return h if h is not None else v\n')

_v81_install_helper('_g8v81_adaptive_opening_prior_runtime', '"""Frozen cross-building thermal error prior and optional prequential\nbuilding-specific calibration. New readings update only matured actions."""\nimport numpy as np\nimport _g8v81_adaptive_assets as joblib\nfrom _g8v81_adaptive_opening_prior_features import prior_features\nclass OpeningPriorContext:\n    def __init__(self,path,rn,gn):\n        self.model=joblib.load(path);self.rn=list(rn);self.gn=list(gn);self.frames={};self.pending={};self.predictions={};self.last=None;self.stats=None\n    def begin(self,frame=None,db=None):\n        self.frames={};self.predictions={}\n        if frame is None:self.pending.clear();self.last=None;return\n        key,T,people,now=frame\n        if self.last is not None and (key-self.last)%2016!=1:self.pending.clear()\n        self.last=key\n        if self.stats is None:\n            R=len(T);self.stats=dict(n=np.zeros((3,R)),A=np.zeros((3,R,2,2)),B=np.zeros((3,R,2)),mae0=np.zeros((3,R)),maer=np.zeros((3,R)),maea=np.zeros((3,R)),beta=np.broadcast_to(np.array([0.,1.]),(3,R,2)).copy())\n        record=self.pending.pop(key,None)\n        if record is None:return\n        kind,raw,adapt,native,valid=record;s=self.stats\n        y=np.asarray(T,float)-native;ok=valid&np.isfinite(y)&np.isfinite(raw)&np.isfinite(adapt)\n        if not ok.any():return\n        # Compare predictions made BEFORE seeing y, then update calibration.\n        n=s[\'n\'][kind];alpha=1/np.minimum(n[ok]+1,96.)\n        for name,val in [(\'mae0\',np.abs(y)),(\'maer\',np.abs(y-raw)),(\'maea\',np.abs(y-adapt))]:\n            s[name][kind,ok]+=alpha*(val[ok]-s[name][kind,ok])\n        n[ok]+=1\n        X=np.c_[np.ones(len(raw)),raw]\n        s[\'A\'][kind]*=.995;s[\'B\'][kind]*=.995\n        s[\'A\'][kind]+=np.where(ok[:,None,None],X[:,:,None]*X[:,None,:],0.)\n        s[\'B\'][kind]+=np.where(ok[:,None],X*np.clip(y,-1.,1.)[:,None],0.)\n        A=s[\'A\'][kind]+np.diag([8.,.6])[None];B=s[\'B\'][kind]+np.array([0.,.6])[None]\n        try:\n            w=np.linalg.solve(A,B[...,None])[...,0];w[:,0]=np.clip(w[:,0],-.15,.15);w[:,1]=np.clip(w[:,1],0.,2.)\n            s[\'beta\'][kind]=np.where(np.isfinite(w),w,s[\'beta\'][kind])\n        except np.linalg.LinAlgError:pass\n    def capture(self,a,X,G):self.frames[id(a)]=(a,X.copy(),G.copy())\n    def predict(self,a,b):\n        q=self.frames.get(id(a))\n        if q is None or q[0] is not a:return None\n        X,G=q[1:];hr=float(G[self.gn.index(\'clock_hour\')])\n        if not np.isfinite(hr):return None\n        phase=(hr-b.morning)*12.\n        full=bool(self.model.get(\'full_day\',False))\n        if not full and (phase<-15 or phase>18):return None\n        if full and not (float(G[self.gn.index(\'schedule_now\')])>.5 or float(G[self.gn.index(\'schedule_soon\')])>.5):return None\n        Z=np.concatenate([prior_features(X,G,self.rn,self.gn,b.morning,b.evening,h)for h in (0,1,2)])\n        bias=self.model[\'model\'].predict(Z).reshape(3,len(X))*float(self.model[\'scale\'])\n        kind=0 if -15<=phase<18 else (1 if phase<100 else 2)\n        if full:\n            for h in range(3):\n                weights=self.model[\'scale_map\'];rg=self.model[\'phase_ranges\']\n                scale=next((v for (l,u),v in zip(rg,weights)if l<=phase+h<u),0.)\n                bias[h]*=scale\n        raw=np.clip(bias,-.7,.7)\n        if not np.isfinite(raw).all():return None\n        if self.stats is not None:\n            s=self.stats;beta=s[\'beta\'][kind]\n            adap=np.clip(beta[:,0][None]+beta[:,1][None]*raw,-.7,.7)\n            n=s[\'n\'][kind];use_adapt=(n>=16)&(s[\'maea\'][kind]<s[\'maer\'][kind])\n            result=np.where(use_adapt[None],adap,raw)\n            if full and kind!=0:\n                # Broad intervention only after factual prediction accuracy\n                # beats the native model on this building and regime.\n                trusted=(n>=16)&(np.minimum(s[\'maer\'][kind],s[\'maea\'][kind])<.95*s[\'mae0\'][kind])\n                result=np.where(trusted[None],result,0.)\n            elif full:\n                # External hot-opening prior is independently evaluated;\n                # if live evidence rejects it, shrink instead of extrapolate.\n                bad=(n>=12)&(np.minimum(s[\'maer\'][kind],s[\'maea\'][kind])>1.15*s[\'mae0\'][kind])\n                result=np.where(bad[None],.2*result,result)\n        else:adap=raw;result=raw if not full or kind==0 else np.zeros_like(raw)\n        self.predictions[id(a)]=(kind,raw[0].copy(),adap[0].copy())\n        return result if full else raw\n    def commit(self,a,db):\n        record=self.predictions.get(id(a))\n        if record is None or db is None or self.last is None:return\n        key=(self.last+2)%2016;p=db.pending.get(key)\n        if p is None:return\n        kind,raw,adapt=record;valid=np.asarray(p[\'mode\'])>=0\n        self.pending[key]=(kind,raw,adapt,np.asarray(p[\'pred\'],float).copy(),valid.copy())\n        if self.stats is not None:\n            return dict(n=self.stats[\'n\'].sum(axis=1).tolist(),mae0=np.mean(self.stats[\'mae0\'],axis=1).tolist(),maer=np.mean(self.stats[\'maer\'],axis=1).tolist(),maea=np.mean(self.stats[\'maea\'],axis=1).tolist())\n')

_v81_install_helper('_g8v81_adaptive_round4_lp_thermal', '"""Linear heat-service trajectory optimizer. No gateway, evaluator, room IDs,\nfuture readings or simulator imports. Positive q removes thermal kW.\nFor fixed SAT/pressure/run, exact T(q) is affine; the flow envelope is linear.\nA nonlinear physical-cost and quantization check follows the LP ranking.\n"""\nimport numpy as np\nfrom scipy.optimize import linprog\n\ndef native_model(x,F,g,m,H,drift=None):\n    n=len(x);drift=np.zeros(n) if drift is None else np.asarray(drift,float)\n    z=np.empty((H,n));A=np.zeros((H,n,H,n));I=np.diag(g)\n    prev=np.asarray(x,float);D=np.zeros((n,H,n))\n    for t in range(H):\n        z[t]=F+m*(prev-x)+t*drift\n        A[t]=m[:,None,None]*D;A[t,:,t,:]-=I\n        prev=z[t];D=A[t]\n    return z,A.reshape(H*n,H*n)\n\ndef rom_model(cur,H0,drift,E,B,slow,alpha,H):\n    n=len(cur);K=len(alpha);E=np.array(E,float).copy();alpha=np.array(alpha,float)\n    z=np.empty((H,n));A=np.zeros((H,n,H,n));D=np.zeros((K,n,H,n))\n    for t in range(H):\n        z[t]=H0+t*drift+np.einsum(\'kij,kj->i\',slow,E)\n        A[t]=np.einsum(\'kij,kjwh->iwh\',slow,D);A[t,:,t,:]-=B\n        E*=1-alpha[:,None];D*=1-alpha[:,None,None,None]\n        for k in range(K):D[k,:,t,:]-=alpha[k]*np.eye(n)\n    return z,A.reshape(H*n,H*n)\n\ndef q_from_flow(F,B,air,S):\n    n=len(F);air=np.asarray(air,float)\n    T=np.linalg.solve(np.eye(n)+B*air[None,:],F+B@(air*S))\n    return air*(T-S),T\n\ndef eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,air_min,air_max,upper,lower,term=None):\n    H,n=z.shape;T=z+(A@q.ravel()).reshape(H,n);S=np.asarray(S,float);p=np.asarray(peak,float);pat=np.asarray(pat,bool)\n    ret=np.r_[float(cur@area),T[:-1]@area];mix=R*ret+(1-R)*out\n    sup=np.minimum(S,mix)\n    flow=np.divide(q,np.maximum(T-sup[:,None],.1),where=np.ones_like(q,dtype=bool));flow[~pat]=0.\n    power=flow.sum(1)*(fan*p*p*(2-R)+np.maximum(0.,mix-S)/COP)\n    cost=float(we@power)\n    valid=(np.isfinite(T).all() and np.isfinite(flow).all() and np.all(q>=-1e-7) and np.all(flow[pat]>=air_min[pat,None]-3e-6) and np.all(flow<=air_max[:,None]+3e-6) and np.all(flow.sum(1)<=air_cap+1e-6) and np.all(T<=upper+2e-6) and np.all(T>=lower-2e-6))\n    if np.any(np.abs(q[~pat])>1e-6):valid=False\n    if term is not None:cost+=float(term(T,q))\n    return dict(valid=bool(valid),cost=cost,temperature=T,air=flow,q=q,power=power)\n\ndef solve(z,A,pat,S,R,peak,area,out,cur,we,fan,COP,air_cap,AIR,dmin,upper,lower,first_q=None,terminal_extra=None,objective=\'energy\',q_anchor=None):\n    """For one shared schedule, optimize all room heat service simultaneously.\n    Temperature, legal minimum/maximum airflow, total capacity, and optional\n    terminal bounds are linear constraints. Fix first q for a matched baseline.\n    S is conservative fixed supply for each step; mixed return is checked outside.\n    """\n    H,n=z.shape;N=H*n;pat=np.asarray(pat,bool);S=np.asarray(S,float);R=np.asarray(R,float);peak=np.asarray(peak,float)\n    mflat=pat.repeat(n);Z=z.ravel();I=np.eye(N);L=np.asarray(lower,float).ravel();U=np.asarray(upper,float).ravel();Sx=np.repeat(S,n)\n    mn=AIR*peak*dmin;mx=AIR*peak\n    loair=np.repeat(mn,n);hiair=np.repeat(mx,n);ix=np.flatnonzero(mflat)\n    # q<=amax*(T-S); q>=amin*(T-S). For off, bound q=0.\n    mats=[A,-A,(I-hiair[:,None]*A)[ix],(-I+loair[:,None]*A)[ix]]\n    vals=[U-Z,Z-L,(hiair*(Z-Sx))[ix],(-loair*(Z-Sx))[ix]]\n    capmat=np.zeros((H,N));lowtemp=np.asarray(lower,float)\n    # Conservative airflow capacity, using lowest allowed room temperature.\n    for t in range(H):\n        if pat[t]:capmat[t,t*n:(t+1)*n]=1/np.maximum(lowtemp[t]-S[t],.2)\n    mats.append(capmat[pat]);vals.append(np.full(pat.sum(),air_cap))\n    if terminal_extra is not None:\n        mat,b=terminal_extra;mats.append(mat);vals.append(b)\n    if first_q is not None:\n        first_q=np.asarray(first_q,float)\n        if np.any(first_q < -1e-7):return None\n        fixed=[(max(0.,float(q)),max(0.,float(q))) for q in first_q]\n    else:fixed=[]\n    bounds=fixed+[(0.,None) if mflat[i] else (0.,0.) for i in range(len(fixed),N)]\n    target=np.clip((np.asarray(upper)+np.asarray(lower))/2.,np.asarray(lower),np.asarray(upper))\n    # Approximate energy per kW of delivered room cooling. Linearization near\n    # the upper comfort boundary, updated on a second LP only if needed.\n    target=np.asarray(upper) if q_anchor is None else np.asarray(q_anchor)\n    ret=np.r_[float(cur@area),target[:-1]@area]\n    mix=R*ret+(1-R)*out\n    supply=np.minimum(S,mix)\n    per_air=we*(fan*peak*peak*(2-R)+np.maximum(0.,mix-S)/COP)\n    cost=(per_air[:,None]/np.maximum(target-supply[:,None],.2)).ravel()\n    if objective==\'thermal\':cost=np.repeat(we,n)\n    try:\n        res=linprog(cost,A_ub=np.vstack(mats),b_ub=np.concatenate(vals),bounds=bounds,method=\'highs-ds\', options={\'maxiter\':250})\n    except (ValueError,TypeError,ArithmeticError):return None\n    if not res.success or not np.isfinite(res.x).all():return None\n    q=res.x.reshape(H,n)\n    e=eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,mn,mx,upper,lower)\n    if not e[\'valid\']:return None\n    e.update(pattern=pat.copy(),sat=S.copy(),recirc=R.copy(),pressure=peak.copy(),linear_cost=float(res.fun))\n    return e\n\ndef post_model(n,H,offsets,*,g=None,m=None,B=None,slow=None,alpha=None):\n    """Linear effect of heat services on passive post-horizon temperature.\n    Only differences matter; weather and future occupancy cancel by comparing\n    identical forecast disturbances. No future measurements needed.\n    Offsets start at 1 for the first post-horizon step.\n    """\n    rows=[]\n    for h in offsets:\n        t=H+int(h)-1;R=np.zeros((n,H,n))\n        for j in range(H):\n            lag=t-j\n            if B is None:R[:,j,:]=-np.diag(g*m**lag)\n            else:R[:,j,:]=-np.einsum(\'kij,k->ij\',slow,alpha*(1-alpha)**(lag-1))\n        rows.append(R.reshape(n,H*n))\n    return np.vstack(rows)\n')

_v81_install_helper('_g8v81_adaptive_round4_lp_soft', '"""LP with expected occupancy-weighted comfort cost, a hard temperature\nsafety envelope, and explicit future thermal debt. Forecast occupancy weights\nmust be provided by causal public observations, normalized building-wide.\n"""\nimport numpy as np\nfrom scipy.optimize import linprog\nfrom _g8v81_adaptive_round4_lp_thermal import eval_plan\n\ndef solve_soft(z,A,pat,S,R,peak,area,out,cur,we,fan,COP,air_cap,AIR,dmin,upper,lower,first_q=None,terminal_extra=None,objective=\'energy\',q_anchor=None,soft_hi=None,soft_weight=None,soft_sigma=None):\n H,n=z.shape;N=H*n;mflat=np.asarray(pat,bool).repeat(n);Z=z.ravel();I=np.eye(N);L=np.asarray(lower,float).ravel();U=np.asarray(upper,float).ravel();Sx=np.repeat(S,n);mn=AIR*peak*dmin;mx=AIR*peak;loair=np.repeat(mn,n);hiair=np.repeat(mx,n);ix=np.flatnonzero(mflat)\n # Add two hot-discomfort variables per occupied room-time, one for mean and\n # one for the hotter uncertainty scenario. Cold side stays hard.\n W=np.zeros(N)if soft_weight is None else np.asarray(soft_weight,float).ravel();si=np.flatnonzero(W>0);K=len(si);sh=np.asarray(soft_hi,float).ravel() if soft_hi is not None else U;sg=np.asarray(soft_sigma,float).ravel()if soft_sigma is not None else np.zeros(N)\n mats=[A,-A,(I-hiair[:,None]*A)[ix],(-I+loair[:,None]*A)[ix]];vals=[U-Z,Z-L,(hiair*(Z-Sx))[ix],(-loair*(Z-Sx))[ix]]\n capmat=np.zeros((H,N));lowtemp=np.asarray(lower,float)\n for t in range(H):\n  if pat[t]:capmat[t,t*n:(t+1)*n]=1/np.maximum(lowtemp[t]-S[t],.2)\n mats.append(capmat[pat]);vals.append(np.full(pat.sum(),air_cap))\n if terminal_extra is not None:\n  mat,b=terminal_extra;mats.append(mat);vals.append(b)\n M=np.vstack(mats);v=np.concatenate(vals)\n if K:\n  M=np.hstack([M,np.zeros((M.shape[0],2*K))]);eye=np.eye(K);zero=np.zeros((K,K));M=np.vstack([M,np.hstack([A[si],-eye,zero]),np.hstack([A[si],zero,-eye])]);v=np.r_[v,sh[si]-Z[si],sh[si]-sg[si]-Z[si]]\n if first_q is not None:\n  if np.any(np.asarray(first_q)<-1e-7):return None\n  fixed=[(max(0.,float(q)),max(0.,float(q))) for q in first_q]\n else:fixed=[]\n bounds=fixed+[(0.,None)if mflat[i] else (0.,0.) for i in range(len(fixed),N)]+[(0.,None)]*(2*K)\n target=np.minimum(np.asarray(upper),np.broadcast_to(sh.reshape(H,n),(H,n))) if q_anchor is None else np.asarray(q_anchor)\n ret=np.r_[float(cur@area),target[:-1]@area];mix=R*ret+(1-R)*out;supply=np.minimum(S,mix);per_air=we*(fan*peak*peak*(2-R)+np.maximum(0.,mix-S)/COP);cost=(per_air[:,None]/np.maximum(target-supply[:,None],.2)).ravel()\n if K:cost=np.r_[cost,.5*W[si],.5*W[si]]\n try:r=linprog(cost,A_ub=M,b_ub=v,bounds=bounds,method=\'highs-ds\',options={\'maxiter\':350})\n except (ValueError,TypeError,ArithmeticError):return None\n if not r.success or not np.isfinite(r.x).all():return None\n q=r.x[:N].reshape(H,n);e=eval_plan(z,A,q,S,R,peak,pat,area,out,cur,we,fan,COP,air_cap,mn,mx,upper,lower)\n if not e[\'valid\']:return None\n T=e[\'temperature\'].ravel();dis=float(np.dot(W,.5*np.maximum(0.,T-sh)+.5*np.maximum(0.,T+sg-sh)));e[\'energy_cost\']=e[\'cost\'];e[\'comfort_cost\']=dis;e[\'cost\']+=dis;e.update(pattern=pat.copy(),sat=S.copy(),recirc=R.copy(),pressure=peak.copy(),linear_cost=float(r.fun));return e\n')

from dataclasses import dataclass
import math
import re
import numpy as np
# Gateway imported by the compact bootstrap


def project_shared_capacity(requested, priority, capacity):
    """Weighted Euclidean projection onto a shared nonnegative resource cap.

    Minimize sum_i 0.5 * priority_i * (x_i - requested_i)^2
    subject to 0 <= x_i <= requested_i and sum(x_i) <= capacity.
    Bisection on the common shadow price avoids SciPy and scales linearly.
    """
    requested = np.maximum(np.asarray(requested, dtype=np.float64), 0.0)
    priority = np.asarray(priority, dtype=np.float64)
    if requested.ndim != 1 or priority.shape != requested.shape:
        raise ValueError("resource vectors must have identical 1D shape")
    if (not np.isfinite(requested).all() or not np.isfinite(priority).all()
            or np.any(priority <= 0.0) or not np.isfinite(capacity)
            or capacity < 0.0):
        raise ValueError("invalid resource projection input")
    if requested.size == 0 or capacity == 0.0:
        return np.zeros_like(requested)
    if float(np.sum(requested)) <= capacity:
        return requested.copy()

    lower, upper = 0.0, float(np.max(priority * requested))
    for _ in range(32):
        price = 0.5 * (lower + upper)
        proposal = np.maximum(0.0, requested - price / priority)
        if float(np.sum(proposal)) > capacity:
            lower = price
        else:
            upper = price
    return np.maximum(0.0, requested - upper / priority)


class Version23Policy(smart_buildings_inference_server.Policy):
    """Hierarchical coupled-zone dispatch with explicit shared-equipment constraints.

    Action contract: continuous float32 in [-1, 1], discrete int32 in {0, 1}.
    All equipment topology and sensor locations come from episode metadata.
    """

    # Physical constants from the starter-kit action descriptions.
    MIN_SUPPLY_K = 285.0
    MAX_SUPPLY_K = 305.0
    MAX_RETURN_FRACTION = 0.70
    ACTIVE_THRESHOLD_K = 0.18
    MIN_VAV_FRACTION = 0.10
    MIN_FAN_PRESSURE_PA = 200.0
    # A cooling-only AHU admits at least 30% outside air.
    MIN_ECONOMIZER_OUTDOOR_K = 287.0
    MIN_ECONOMIZER_RECIRC = 0.15

    # One-step, deliberately uncalibrated zone thermal surrogate.
    # delta_temperature_K = AIR_GAIN * damper * (supply_K - zone_K)
    #                       + REHEAT_GAIN * damper * reheat_valve
    AIR_GAIN = 0.19
    REHEAT_GAIN = 3.6
    COMFORT_RESPONSE = 0.52
    SUPPLY_CANDIDATES_K = (285.0, 289.0, 293.0, 297.0, 301.0, 305.0)

    # Command-space budgets, NOT measured CFM/kW capacities.
    AIR_CAPACITY_FIRST = 0.80
    AIR_CAPACITY_ADDITIONAL = 0.50
    WATER_CAPACITY_FIRST = 0.80
    WATER_CAPACITY_ADDITIONAL = 0.42

    # Surrogate objective weights; tune only against held-out buildings.
    COIL_COST = 0.022
    FAN_COST = 0.080
    REHEAT_COST = 0.22
    ECONOMIZER_COST = 0.15
    WARM_SUPPLY_TIE_BREAK = 0.00001

    def __init__(self, building_meta_data, action_spec):
        """Index observations and actions once, never during each time step."""
        super().__init__(building_meta_data, action_spec)
        meta = building_meta_data
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        self.fields = {str(s): i for i, s in enumerate(meta["observation_field_names"])}
        self.supply_indices = list(map(int, meta["temp_indices"]))
        self.pressure_indices = list(map(int, meta["pressure_indices"]))
        self.recirc_indices = list(map(int, meta["recirculation_indices"]))
        self.water_indices = list(map(int, meta["water_indices"]))
        self.ahu_count = len(self.supply_indices)
        self.water_supply = self.water_indices[0] if self.water_indices else None
        self.water_pressure = (self.pressure_indices[self.ahu_count]
                               if len(self.pressure_indices) > self.ahu_count else None)
        # The optional boiler switch follows all AHU switches. Never reuse
        # an AHU switch as a boiler when no hot-water plant is described.
        self.water_run = (
            self.n_discrete - 1
            if self.water_supply is not None and self.n_discrete > self.ahu_count
            else None
        )

        self.comfort = tuple(map(float, meta["comfort_temp_window"]))
        self.eco = tuple(map(float, meta["eco_temp_window"]))
        self.morning = float(meta["morning_start_hour"])
        self.evening = float(meta["evening_start_hour"])
        normalizer = meta.get("observation_normalization_metadata", {}).get(
            "zone_air_temperature_sensor", {})
        self.zone_mean = float(normalizer.get("sample_mean", 0.0))
        self.zone_std = float(normalizer.get("sample_std", 1.0))
        if not np.isfinite(self.zone_std) or self.zone_std <= 0:
            self.zone_std = 1.0

        def unit_order(key):
            match = re.search(r"\d+", str(key))
            return (int(match.group()) if match else -1, str(key))

        self.ahus = []
        assignments = meta["ahu_zone_assignments"]
        indices = meta["zone_action_indices"]
        for i, identifier in enumerate(sorted(assignments, key=unit_order)[:self.ahu_count]):
            zones = []
            for room in assignments[identifier]:
                vav = str(room).replace("room_", "VAV_")
                temp = self.fields.get(vav + "_zone_air_temperature_sensor")
                if temp is None:
                    continue
                actuators = indices.get(vav, {})
                zones.append({
                    "temperature": temp,
                    "low": self.fields.get(vav + "_zone_air_heating_temperature_setpoint_sensor"),
                    "high": self.fields.get(vav + "_zone_air_cooling_temperature_setpoint_sensor"),
                    "damper": actuators.get("supply_air_damper_percentage_command"),
                    "valve": actuators.get("reheat_valve_percentage_command"),
                })
            self.ahus.append({
                "zones": zones,
                "run": i,
                "supply": self.supply_indices[i],
                "pressure": (self.pressure_indices[i]
                             if i < len(self.pressure_indices) else None),
                "recirc": (self.recirc_indices[i]
                           if i < len(self.recirc_indices) else None),
                "outdoor": self.fields.get(
                    f"ahs_{identifier}_outside_air_temperature_sensor"),
            })
        # A shared boiler serves all mapped zones. Its rated capacity proxy
        # must not vary just because a different number of zones request heat.
        self.zone_count = sum(len(ahu["zones"]) for ahu in self.ahus)
        outside_stats = meta.get("observation_normalization_metadata", {}).get(
            "outside_air_temperature_sensor", {})
        self.outside_mean = float(outside_stats.get("sample_mean", np.nan))
        self.outside_std = float(outside_stats.get("sample_std", np.nan))
        self.reset()

    def reset(self):
        """No episode state: decisions depend only on the current observation."""
        return None

    @staticmethod
    def _clamp(value, low, high):
        return float(np.clip(value, low, high))

    @classmethod
    def _fraction_action(cls, fraction):
        """Convert physical 0..1 actuator opening to normalized action."""
        return 2.0 * cls._clamp(fraction, 0.0, 1.0) - 1.0

    @staticmethod
    def _temperature_action(kelvin):
        """Supply air 285..305 K maps to -1..1."""
        return float(np.clip((kelvin - 295.0) / 10.0, -1.0, 1.0))

    def _value(self, obs, index):
        """Read an optional sensor without indexing outside the observation."""
        if index is None or not 0 <= index < len(obs):
            return float("nan")
        return float(obs[index])

    def _schedule_fallback(self, obs):
        """Fall back to the occupied/eco schedule if zone setpoints are absent."""
        def clock(sin_name, cos_name, period):
            sine = self._value(obs, self.fields.get(sin_name))
            cosine = self._value(obs, self.fields.get(cos_name))
            if not (np.isfinite(sine) and np.isfinite(cosine)):
                return None
            return float(np.arctan2(sine, cosine) % (2 * np.pi)) * period / (2 * np.pi)

        hour = clock("hod_sin_000", "hod_cos_000", 24.0)
        day = clock("dow_sin_000", "dow_cos_000", 7.0)
        weekday = day is not None and int(day) < 5
        occupied = (weekday and hour is not None
                    and self.morning <= hour < self.evening)
        return self.comfort if occupied else self.eco

    def _read_zone(self, obs, zone, fallback):
        """Decode one zone (Kelvin); return None for an invalid temperature.

        The temperature observation is standardized. Setpoint observations
        are already in Kelvin and take precedence over schedule fallback.
        """
        raw = self._value(obs, zone["temperature"])
        temperature = raw * self.zone_std + self.zone_mean
        if not np.isfinite(temperature) or not 240.0 <= temperature <= 340.0:
            return None
        low = self._value(obs, zone["low"])
        high = self._value(obs, zone["high"])
        if not (np.isfinite(low) and np.isfinite(high)
                and 245.0 <= low < high <= 335.0 and high - low <= 35.0):
            low, high = fallback
        return {
            "actions": zone,
            "temperature_k": temperature,
            "cooling_error_k": max(0.0, temperature - high),
            "heating_error_k": max(0.0, low - temperature),
        }

    def _make_idle_actions(self):
        """A zero action is half-open, so explicitly set idle commands."""
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for index in self.supply_indices:
            continuous[index] = 1.0  # Warmest: cooling coil effectively idle.
        for index in self.recirc_indices:
            continuous[index] = 1.0  # Max return air, physically capped at 70%.
        return continuous, discrete


    def _outdoor_temperature(self, obs, index):
        """Read outdoor Kelvin: the gateway normally standardizes this field."""
        raw = self._value(obs, index)
        if not np.isfinite(raw):
            return float("nan")
        if (np.isfinite(self.outside_mean) and np.isfinite(self.outside_std)
                and self.outside_std > 0):
            kelvin = raw * self.outside_std + self.outside_mean
        else:
            kelvin = raw
        return float(kelvin) if 210.0 <= kelvin <= 330.0 else float("nan")

    def _mixed_supply(self, coil_setpoint_k, temps, outdoor_k):
        """Model AHU common supply: recirculation, mixing, cooling-only coil.

        Return (recirculation fraction, mixed air K, delivered air K). The
        economizer is used only when it can eliminate coil cooling entirely;
        its extra exhaust-fan work is penalized in the planner.
        """
        return_k = float(np.mean(temps))
        outside_k = outdoor_k if np.isfinite(outdoor_k) else return_k
        recirc = self.MAX_RETURN_FRACTION
        if (self.MIN_ECONOMIZER_OUTDOOR_K <= outside_k < return_k - 1.5
                and coil_setpoint_k < return_k):
            min_mix = self.MIN_ECONOMIZER_RECIRC * return_k + (
                1.0 - self.MIN_ECONOMIZER_RECIRC) * outside_k
            if min_mix <= coil_setpoint_k:
                recirc = self._clamp(
                    (coil_setpoint_k - outside_k) / (return_k - outside_k),
                    self.MIN_ECONOMIZER_RECIRC, self.MAX_RETURN_FRACTION)
        mixed_k = recirc * return_k + (1.0 - recirc) * outside_k
        return recirc, mixed_k, min(mixed_k, coil_setpoint_k)

    def _zone_demand_model(self, states):
        """Prepare desired zone corrections and priority once per AHU.

        Positive delta-T means heating; negative means cooling. The model
        never requests reheat when the building has no usable boiler.
        """
        temperature_k = np.array([s["temperature_k"] for s in states])
        cooling_error_k = np.array([s["cooling_error_k"] for s in states])
        heating_error_k = np.array([s["heating_error_k"] for s in states])
        has_damper = np.array([
            s["actions"]["damper"] is not None for s in states])
        has_reheat = np.array([
            s["actions"]["valve"] is not None for s in states])
        can_heat = has_damper & has_reheat & (self.water_run is not None)

        needs_cooling = (cooling_error_k >= self.ACTIVE_THRESHOLD_K) & has_damper
        needs_heating = (heating_error_k >= self.ACTIVE_THRESHOLD_K) & can_heat
        if not np.any(needs_cooling | needs_heating):
            return None

        desired_delta_k = np.where(
            needs_cooling,
            -np.minimum(1.8, self.COMFORT_RESPONSE * cooling_error_k),
            np.where(
                needs_heating,
                np.minimum(1.8, self.COMFORT_RESPONSE * heating_error_k),
                0.0,
            ),
        )
        worst_error_k = np.maximum(cooling_error_k, heating_error_k)
        priority = (
            1.0 + 2.2 * np.minimum(worst_error_k, 5.0)
            + 2.0 * np.maximum(worst_error_k - 5.0, 0.0) ** 2
        )
        return {
            "temperature_k": temperature_k,
            "desired_delta_k": desired_delta_k,
            "needs_cooling": needs_cooling,
            "needs_heating": needs_heating,
            "can_heat": can_heat,
            "priority": priority,
        }

    def _evaluate_supply_candidate(self, model, coil_k, outdoor_k):
        """Estimate all zone effects under *one common AHU supply setting*.

        Airflow allocation is joint: increasing one VAV consumes a fraction
        of the shared fan capacity. The supply-temperature choice is joint:
        every zone sees the same delivered air, including neutral zones.
        """
        room_k = model["temperature_k"]
        desired_delta_k = model["desired_delta_k"]
        recirc, mixed_k, supply_k = self._mixed_supply(
            coil_k, room_k, outdoor_k)

        # Cooling demand is supplied by cold air; heating demand by VAV
        # reheat. These are desired damper fractions before shared limits.
        cooling_gain = self.AIR_GAIN * np.maximum(room_k - supply_k, 0.0)
        cooling_damper = np.where(
            model["needs_cooling"] & (cooling_gain > 1e-6),
            np.clip(
                -desired_delta_k / np.maximum(cooling_gain, 1e-6),
                self.MIN_VAV_FRACTION,
                0.98,
            ),
            self.MIN_VAV_FRACTION,
        )
        reheat_gain = self.REHEAT_GAIN + self.AIR_GAIN * (supply_k - room_k)
        heating_damper = np.where(
            model["needs_heating"],
            np.clip(
                desired_delta_k / np.maximum(reheat_gain, 0.15),
                0.24,
                0.88,
            ),
            self.MIN_VAV_FRACTION,
        )
        desired_damper = np.maximum(cooling_damper, heating_damper)
        air_budget = self.AIR_CAPACITY_FIRST + (
            len(room_k) - 1) * self.AIR_CAPACITY_ADDITIONAL
        extra_air = project_shared_capacity(
            desired_damper - self.MIN_VAV_FRACTION,
            model["priority"],
            air_budget,
        )
        damper = self.MIN_VAV_FRACTION + extra_air

        # Two inputs contribute to the same zone's thermal response:
        # cold/supply air and hot-water reheat.
        air_delta_k = self.AIR_GAIN * damper * (supply_k - room_k)
        reheat_valve = np.where(
            model["can_heat"] & (desired_delta_k > 0.0),
            np.clip(
                (desired_delta_k - air_delta_k) / (self.REHEAT_GAIN * damper),
                0.0,
                1.0,
            ),
            0.0,
        )
        reheat_load = damper * reheat_valve
        predicted_delta_k = air_delta_k + self.REHEAT_GAIN * reheat_load

        # Include spillover to neutral zones instead of optimizing only the
        # most overheated or underheated VAV.
        comfort_cost = float(np.sum(
            model["priority"] * (desired_delta_k - predicted_delta_k) ** 2))
        coil_proxy = max(0.0, mixed_k - supply_k) * float(np.sum(damper))
        fan_proxy = float(np.sum(extra_air)) ** 1.5
        water_proxy = float(np.sum(reheat_load))
        exhaust_proxy = (
            self.MAX_RETURN_FRACTION - recirc) * float(np.sum(damper))
        objective = (
            comfort_cost
            + self.COIL_COST * coil_proxy
            + self.FAN_COST * fan_proxy
            + self.REHEAT_COST * water_proxy
            + self.ECONOMIZER_COST * exhaust_proxy
            + self.WARM_SUPPLY_TIE_BREAK * (self.MAX_SUPPLY_K - coil_k)
        )
        return {
            "coil_k": coil_k,
            "recirc": recirc,
            "damper": damper,
            "valve": reheat_valve,
            "objective": objective,
            "water_load": water_proxy,
            "air_budget": air_budget,
            "predicted_change": predicted_delta_k,
            "requested_change": desired_delta_k,
        }

    def _ahu_candidates(self, states, outdoor_k):
        """Compute bounded SAT alternatives once; pricing does not re-simulate."""
        if not states:
            return []
        model = self._zone_demand_model(states)
        if model is None:
            return []
        return [
            self._evaluate_supply_candidate(model, coil_k, outdoor_k)
            for coil_k in self.SUPPLY_CANDIDATES_K
        ]


    def _coordinate_shared_water(self, candidate_sets):
        """Select AHU operating points using one building-wide water price.

        Without scarcity, each AHU keeps its independent best plan.
        Otherwise the boiler's shared capacity imposes a marginal price on
        the predicted reheat load. This can select a warmer common SAT and
        avoid promising all zones more hot water than the plant can deliver.

        The final valve projection remains necessary: finite candidate SATs
        and the surrogate model do not guarantee physical water feasibility.
        Pricing changes *upstream choices* while the projection enforces the
        bounded *command proxy* downstream.
        """
        def select_at_price(price):
            return [
                min(options, key=lambda p: p["objective"] + price * p["water_load"])
                if options else None
                for options in candidate_sets
            ]

        def load(plans):
            return sum(p["water_load"] for p in plans if p is not None)

        selected = select_at_price(0.0)
        capacity = self._water_capacity()
        if load(selected) <= capacity:
            return selected

        # Each candidate's score is affine in price. The selected aggregate
        # reheat demand is therefore non-increasing as price increases.
        low_price, high_price = 0.0, 1.0
        for _ in range(12):
            if load(select_at_price(high_price)) <= capacity:
                break
            high_price *= 2.0

        for _ in range(24):
            mid_price = 0.5 * (low_price + high_price)
            if load(select_at_price(mid_price)) > capacity:
                low_price = mid_price
            else:
                high_price = mid_price

        selected = select_at_price(high_price)
        if load(selected) > capacity:
            # Capacity may be infeasible even at the least-water setting.
            # Keep the least-water alternatives; the valve projection
            # provides the final safety bound.
            selected = [
                min(options, key=lambda p: (p["water_load"], p["objective"]))
                if options else None
                for options in candidate_sets
            ]
        return selected

    def _dispatch_ahu(self, ahu, states, plan, continuous, discrete):
        """Write the jointly optimized AHU/VAV commands; defer boiler control."""
        if plan is None:
            return []
        discrete[ahu["run"]] = 1
        continuous[ahu["supply"]] = self._temperature_action(plan["coil_k"])
        if ahu["recirc"] is not None:
            continuous[ahu["recirc"]] = self._fraction_action(plan["recirc"])

        dampers = plan["damper"]
        if ahu["pressure"] is not None:
            # Fan pressure responds to aggregate load AND a single highly
            # open branch; all VAVs share the same fan/static pressure.
            load_proxy = max(float(np.mean(dampers)),
                             0.50 * float(np.max(dampers)))
            pressure_pa = self.MIN_FAN_PRESSURE_PA + 1250.0 * np.sqrt(
                self._clamp(
                    (load_proxy - self.MIN_VAV_FRACTION) / 0.65, 0.0, 1.0))
            continuous[ahu["pressure"]] = self._clamp(
                pressure_pa / 1000.0 - 1.0, -1.0, 1.0)

        water_requests = []
        for state, damper, valve in zip(states, dampers, plan["valve"]):
            zone = state["actions"]
            if zone["damper"] is not None:
                continuous[zone["damper"]] = self._fraction_action(damper)
            if zone["valve"] is not None and valve > 1e-6:
                # All AHUs use the same hot-water plant. The actual valve
                # command is written after the building-wide allocation.
                water_requests.append((state, float(damper), float(valve)))
        return water_requests

    def _water_capacity(self):
        """Fixed building-wide reheat proxy, based on installed zone count."""
        return self.WATER_CAPACITY_FIRST + (
            max(0, self.zone_count - 1) * self.WATER_CAPACITY_ADDITIONAL)

    def _dispatch_water(self, requests, outdoors, continuous, discrete):
        """Project requests against one shared boiler capacity across AHUs."""
        if not requests or self.water_run is None:
            return
        demand = np.array([damper * valve for _, damper, valve in requests])
        priority = np.array([
            1.0 + 2.2 * min(state["heating_error_k"], 5.0)
            + 2.0 * max(state["heating_error_k"] - 5.0, 0.0)**2
            for state, _, _ in requests])
        budget = self._water_capacity()
        allocated = project_shared_capacity(demand, priority, budget)
        if not np.any(allocated > 1e-6):
            return
        discrete[self.water_run] = 1
        for (state, damper, _), load in zip(requests, allocated):
            continuous[state["actions"]["valve"]] = self._fraction_action(load / damper)

        coldest_error = max(
            state["heating_error_k"] for state, _, _ in requests)
        outside_k = float(np.mean(outdoors)) if outdoors else 294.0
        water_k = self._clamp(
            318.0 + 0.35 * max(0.0, 294.0 - outside_k)
            + 5.0 * coldest_error, 320.0, 349.0)
        if self.water_supply is not None:
            continuous[self.water_supply] = self._fraction_action(
                (water_k - 310.0) / 40.0)
        if self.water_pressure is not None:
            load_fraction = float(np.sum(allocated)) / max(budget, 1e-6)
            pressure_fraction = self._clamp(
                0.30 + 0.63 * load_fraction, 0.35, 0.98)
            continuous[self.water_pressure] = self._fraction_action(
                pressure_fraction)

    def get_action(self, obs):
        """Hierarchical decision: zone states -> shared AHUs -> shared boiler."""
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        continuous, discrete = self._make_idle_actions()
        fallback = self._schedule_fallback(obs)
        # Phase 1: collect candidate operating points without issuing commands.
        # The central coordinator must see every AHU's predicted water demand.
        ahu_states, candidate_sets, outdoors = [], [], []
        for ahu in self.ahus:
            states = [self._read_zone(obs, zone, fallback)
                      for zone in ahu["zones"]]
            states = [state for state in states if state is not None]
            outside_k = self._outdoor_temperature(obs, ahu["outdoor"])
            if np.isfinite(outside_k):
                outdoors.append(outside_k)
            ahu_states.append(states)
            candidate_sets.append(self._ahu_candidates(states, outside_k))

        # Phase 2: price the shared boiler before committing AHU SAT choices.
        plans = self._coordinate_shared_water(candidate_sets)

        # Phase 3: write zone/AHU commands and enforce the shared water cap.
        all_water = []
        for ahu, states, plan in zip(self.ahus, ahu_states, plans):
            all_water.extend(self._dispatch_ahu(
                ahu, states, plan, continuous, discrete))
        self._dispatch_water(all_water, outdoors, continuous, discrete)
        np.nan_to_num(continuous, copy=False, nan=-1.0, posinf=1.0, neginf=-1.0)
        np.clip(continuous, -1.0, 1.0, out=continuous)
        return {"continuous_action": continuous, "discrete_action": discrete}


@dataclass(frozen=True)
class AdaptiveSAT:
    base: float = 2.0
    high: float = 5.0
    margin: float = 0.0
    mode: str = "demand"

    def __post_init__(self):
        if not (0 <= self.base <= self.high <= 6 and 0 <= self.margin <= 1):
            raise ValueError("Invalid SAT offset or internal target margin")
        if self.mode not in {"demand", "temperate", "warm", "constant"}:
            raise ValueError("Invalid SAT mode")

    def _plan(self, baseline, obs, command):
        if not self.margin:
            return command
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (now > 0.5 or soon > 0.5 or baseline._schedule_fallback(obs) == baseline.comfort):
            return command
        original_read = baseline._read_zone

        def read(raw, zone, defaults):
            state = original_read(raw, zone, defaults)
            if state is None or state["heating_error_k"] > 0:
                return state
            low, high = (baseline._value(raw, zone[key]) for key in ("low", "high"))
            if not (245 <= low < high <= 335 and high - low <= 35):
                low, high = defaults
            target = max(low + 0.6, high - self.margin)
            return {**state, "cooling_error_k": max(0.0, state["temperature_k"] - target)}

        # Modify only the V23 planner's private target for this call. The
        # physical zone observations, schedule and reward are never changed.
        had_override = "_read_zone" in vars(baseline)
        baseline._read_zone = read
        try:
            return baseline.get_action(obs)
        finally:
            if had_override:
                baseline._read_zone = original_read
            else:
                del baseline._read_zone

    def apply(self, baseline, obs, command):
        command = self._plan(baseline, obs, command)
        continuous = command["continuous_action"].copy()
        discrete = command["discrete_action"]
        fallback = baseline._schedule_fallback(obs)
        for unit in baseline.ahus:
            index = unit["supply"]
            if index is None or not discrete[unit["run"]]:
                continue
            zones = [baseline._read_zone(obs, z, fallback) for z in unit["zones"]]
            if (not zones or any(z is None for z in zones)
                    or max(z["heating_error_k"] for z in zones) > 0.5):
                continue
            cool = max(z["cooling_error_k"] for z in zones)
            if self.mode == "demand":
                gain = min(1.0, cool / 2.0)
            elif self.mode == "temperate":
                outdoor = baseline._outdoor_temperature(obs, unit["outdoor"])
                weather = max(0.0, min(1.0, (300.0 - outdoor) / 10.0)) if math.isfinite(outdoor) else 0.0
                gain = weather * min(1.0, cool / 1.2)
            elif self.mode == "warm":
                gain = min(1.0, max(0.0, (cool - 0.3) / 1.7))
            else:
                gain = 0.0
            offset = self.base + (self.high - self.base) * gain
            continuous[index] = np.clip(float(continuous[index]) - offset / 10.0, -1.0, 1.0)
        return {"continuous_action": continuous, "discrete_action": discrete}


ANCHOR = AdaptiveSAT(2, 4, 0.45, "temperate")
FEATURES = ("bias", "outdoor", "cooling", "heating", "occupied", "preoccupancy")
SIZE = 2 * len(FEATURES)


def context(baseline, obs):
    fallback = baseline._schedule_fallback(obs)
    outdoor, cooling, heating = [], [], []
    for unit in baseline.ahus:
        temperature = baseline._outdoor_temperature(obs, unit["outdoor"])
        if math.isfinite(temperature):
            outdoor.append(temperature)
        for zone in unit["zones"]:
            state = baseline._read_zone(obs, zone, fallback)
            if state is not None:
                cooling.append(state["cooling_error_k"])
                heating.append(state["heating_error_k"])
    now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
    soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
    occupied = now > .5 if math.isfinite(now) else fallback == baseline.comfort
    return np.array([1., np.clip((np.mean(outdoor) - 293.) / 15., -1., 1.) if outdoor else 0.,
                     min(max(cooling, default=0.) / 3., 1.), min(max(heating, default=0.) / 3., 1.),
                     float(occupied), float(not occupied and soon > .5)])


@dataclass(frozen=True)
class ResidualActor:
    weights: tuple[float, ...] = (0.,) * SIZE

    def __post_init__(self):
        if np.shape(self.weights) != (SIZE,) or not np.isfinite(self.weights).all():
            raise ValueError(f"Expected {SIZE} finite policy weights")

    def settings(self, features):
        margin_head, supply_head = np.tanh(np.reshape(self.weights, (2, -1)) @ features)
        margin = ANCHOR.margin + 0.45 * margin_head
        offset = 2. * supply_head
        return AdaptiveSAT(ANCHOR.base + offset, ANCHOR.high + offset, margin, ANCHOR.mode)

    def apply(self, baseline, obs, command):
        if not any(self.weights):
            return ANCHOR.apply(baseline, obs, command)
        settings = self.settings(context(baseline, obs))
        return settings.apply(baseline, obs, command)


@dataclass(frozen=True)
class ResponseActor:
    residual: ResidualActor
    response: float

    def __post_init__(self):
        if not math.isfinite(self.response) or not 0 < self.response <= 3:
            raise ValueError("Invalid zone comfort response")

    def apply(self, baseline, obs, nominal):
        # The P5 planner calls V23 again only inside its comfort window.
        # Outside that window use the original nominal P5 command.
        previous = baseline.COMFORT_RESPONSE
        baseline.COMFORT_RESPONSE = self.response
        try:
            return self.residual.apply(baseline, obs, nominal)
        finally:
            baseline.COMFORT_RESPONSE = previous


WEIGHTS = (0.14034938609140862, 0.10396501859336574, 0.03845891569768707, -0.058945217763563866, 0.25833775882898785, -0.021192328556970865, -0.02512666759579909, -0.013821950696694271, 0.004956231212302946, -0.05322087062065279, 0.1265452718431061, 0.038934935830858705)
RESPONSE = 0.38



class P6Policy(smart_buildings_inference_server.Policy):
    """Dispatch the frozen P6 policy on every five-minute gateway observation."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.baseline = Version23Policy(building_meta_data, action_spec)
        self.actor = ResponseActor(ResidualActor(WEIGHTS), RESPONSE)

    def get_action(self, obs):
        # V23 is observation-only. The adaptive path never consumes its
        # nominal command unless it enters the validated fallback path.
        nominal = (None if V75_MPC_SPEED_ENABLED and type(self.actor) is AdaptiveBuildingActor
                   else self.baseline.get_action(obs))
        return self.actor.apply(self.baseline, obs, nominal)


@dataclass(frozen=True)
class ZoneActor:
    """Map zone temperature errors to flow at the 200 Pa reference pressure.

    The heating screen couples a damper cap with higher water temperature
    and pressure. This limits cold intake air while increasing reheat.
    """

    cooling_gain: float = 0.22
    heating_gain: float = 0.25
    margin: float = 0.9

    heat_flow_cap: float | None = None
    night_setback: float | None = None

    def __post_init__(self):
        if not (
            0 < self.cooling_gain <= 2
            and 0 < self.heating_gain <= 2
            and 0 <= self.margin <= 2
            and (self.heat_flow_cap is None or 0 < self.heat_flow_cap <= 4)
            and (self.night_setback is None or 0 <= self.night_setback <= 15)
        ):
            raise ValueError("Invalid zone policy coefficients")

    def apply(self, baseline, obs, nominal):
        action = self.zone_action(baseline, obs)
        return nominal if action is None else action

    def zone_action(self, baseline, obs):
        """Return None to request the V23 fallback for incomplete observations."""
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return None
        continuous, discrete = baseline._make_idle_actions()
        result = {"continuous_action": continuous, "discrete_action": discrete}
        low, high = baseline.comfort
        margin = min(self.margin, (high - low) / 2)
        if max(now, soon) < 0.5:
            if self.night_setback is None:
                return result
            low -= self.night_setback
            high, margin = math.inf, 0.0
        for unit in baseline.ahus:
            zones = unit["zones"]
            if (
                not zones
                or unit["pressure"] is None
                or unit["supply"] is None
                or any(z["damper"] is None for z in zones)
            ):
                return None
            cooling, heating = [], []
            for zone in zones:
                state = baseline._read_zone(obs, zone, baseline.comfort)
                if state is None:
                    return None
                temp = state["temperature_k"]
                cooling.append(self.cooling_gain * max(0.0, temp - high + margin))
                can_heat = zone["valve"] is not None and baseline.water_run is not None
                heat = self.heating_gain * max(0.0, low + margin - temp) if can_heat else 0.0
                heating.append(
                    heat if self.heat_flow_cap is None else min(heat, self.heat_flow_cap)
                )
            demand = max(max(cooling), max(heating))
            if demand <= 0:
                continue
            discrete[unit["run"]] = 1
            # At 200 Pa a fully open damper delivers one unit of requested flow.
            # Raise pressure only once a branch saturates, then rescale all dampers.
            pressure = min(2000.0, 200.0 * max(1.0, demand) ** 2)
            scale = math.sqrt(200.0 / pressure)
            continuous[unit["pressure"]] = pressure / 1000.0 - 1.0
            continuous[unit["supply"]] = -1.0 if max(cooling) > 0 else 1.0
            for zone, cool, heat in zip(zones, cooling, heating):
                continuous[zone["damper"]] = 2.0 * min(1.0, scale * max(cool, heat)) - 1.0
                if heat > 0:
                    continuous[zone["valve"]] = 1.0
                    discrete[baseline.water_run] = 1
        if baseline.water_run is not None and discrete[baseline.water_run]:
            continuous[baseline.water_supply] = (
                0.0 if self.heat_flow_cap is None else 1.0
            )  # 330 or 350 K
            if baseline.water_pressure is not None:
                continuous[baseline.water_pressure] = (
                    -0.5 if self.heat_flow_cap is None else 1.0
                )  # 5 or 20 bar
        return result


@dataclass(frozen=True)
class WeatherActor:
    parent: object
    cold: ZoneActor
    cold_below: float
    warm_above: float
    warm_gain: float

    def __post_init__(self):
        if not (240 <= self.cold_below < self.warm_above <= 320 and 0 < self.warm_gain <= 1):
            raise ValueError("Invalid weather policy coefficients")

    def apply(self, baseline, obs, nominal):
        # The public gateway can expose this field directly in Kelvin even
        # when normalization statistics are present in the scenario metadata.
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit["outdoor"])
            outside = (
                raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit["outdoor"])
            )
            if math.isfinite(outside):
                break
        else:
            return self.parent.apply(baseline, obs, nominal)
        if outside < self.cold_below:
            return self.cold.apply(baseline, obs, nominal)
        result = self.parent.apply(baseline, obs, nominal)
        if outside < self.warm_above:
            return result
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return result
        if max(now, soon) < 0.5:
            idle, off = baseline._make_idle_actions()
            return {"continuous_action": idle, "discrete_action": off}
        continuous = result["continuous_action"].copy()
        discrete = result["discrete_action"].copy()
        low, high = baseline.comfort
        target = high - min(1.25, (high - low) / 2)
        fallback = baseline._schedule_fallback(obs)
        for unit in baseline.ahus:
            zones = unit["zones"]
            if (
                not zones
                or unit["pressure"] is None
                or unit["supply"] is None
                or any(z["damper"] is None for z in zones)
            ):
                continue
            states = [baseline._read_zone(obs, z, fallback) for z in zones]
            if any(s is None or s["heating_error_k"] > 0 for s in states):
                continue
            loads = [max(0.0, s["temperature_k"] - target) for s in states]
            if max(loads) <= 0:
                continue
            discrete[unit["run"]] = 1
            continuous[unit["pressure"]] = -0.8
            continuous[unit["supply"]] = -1.0
            for zone, load in zip(zones, loads):
                continuous[zone["damper"]] = 2 * min(1.0, self.warm_gain * load) - 1.0
                if zone["valve"] is not None:
                    continuous[zone["valve"]] = -1.0
        return {"continuous_action": continuous, "discrete_action": discrete}



class P7Policy(P6Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = WeatherActor(self.actor, ZoneActor(**{'cooling_gain': 0.2853653176083414, 'heating_gain': 0.1959046565578215, 'margin': 0.9211022835603858, 'heat_flow_cap': 0.55, 'night_setback': 5.0}), **{'cold_below': 275.0, 'warm_above': 290.0, 'warm_gain': 0.22})


@dataclass(frozen=True)
class Settings:
    cold_below: float = 280.0
    warm_above: float = 290.0
    heating_gain: float = 0.34
    cooling_gain: float = 0.30
    heating_cap: float = 1.65
    cooling_cap: float = 2.0
    margin: float = 0.55
    night_setback: float = 4.0
    cold_feedforward: float = 0.012
    water_min_k: float = 325.0
    water_min_bar: float = 5.0
    water_error_gain: float = 4.0
    water_pressure_gain: float = 4.0
    cooling_sat_reset: float = 3.0
    warm_margin: float = 1.25
    warm_gain: float = 0.30
    warm_escalation_only: bool = True

    def __post_init__(self):
        bounds = {
            "cold_below": (250, 289), "warm_above": (289, 315),
            "heating_gain": (0.05, 1.5), "cooling_gain": (0.05, 1.5),
            "heating_cap": (0.55, 3.16), "cooling_cap": (1, 3.16),
            "margin": (0, 1.5), "night_setback": (0, 10),
            "cold_feedforward": (0, 0.05), "water_min_k": (310, 350),
            "water_min_bar": (0.5, 20), "water_error_gain": (0, 20),
            "water_pressure_gain": (0, 20), "cooling_sat_reset": (0, 10),
            "warm_margin": (0, 1.5), "warm_gain": (0.05, 1.5),
        }
        for name, (lo, hi) in bounds.items():
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"Invalid P8 coefficient: {name}")
        if type(self.warm_escalation_only) is not bool:
            raise ValueError("Invalid warm escalation flag")
        if self.cold_below >= self.warm_above:
            raise ValueError("Overlapping P8 weather gates")


@dataclass(frozen=True)
class LoadActor:
    parent: object
    settings: Settings = Settings()
    cold_enabled: bool = True
    warm_enabled: bool = True

    def apply(self, baseline, obs, nominal):
        s = self.settings
        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            return self.parent.apply(baseline, obs, nominal)
        occupied = max(now, soon) >= 0.5
        low, high = baseline.comfort
        margin = min(s.margin, (high - low) / 2)
        # Per-AHU routing rather than assuming the first sensor describes every AHU.
        # All observations are validated before applying any partial override.
        plans = []
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit.get("outdoor"))
            outside = raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit.get("outdoor"))
            zones = unit["zones"]
            if not math.isfinite(outside):
                return self.parent.apply(baseline, obs, nominal)
            cold = self.cold_enabled and outside < s.cold_below
            warm = self.warm_enabled and outside >= s.warm_above
            if not (cold or warm):
                continue
            if (not zones or unit["pressure"] is None or unit["supply"] is None
                    or any(z["damper"] is None for z in zones)):
                return self.parent.apply(baseline, obs, nominal)
            states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
            if any(state is None for state in states):
                return self.parent.apply(baseline, obs, nominal)
            if warm and any(state["heating_error_k"] > 0 for state in states):
                continue  # Don't erase P7 reheat in mixed warm-weather loads.
            target_low = low + margin if occupied else low - s.night_setback
            cool_margin = min(s.warm_margin, (high - low) / 2) if warm else margin
            target_high = high - cool_margin if occupied else math.inf
            heat_errors, cool_errors = [], []
            for zone, state in zip(zones, states):
                temp = state["temperature_k"]
                can_heat = cold and zone["valve"] is not None and baseline.water_run is not None and baseline.water_supply is not None
                heat_errors.append(max(0.0, target_low - temp) if can_heat else 0.0)
                cool_errors.append(max(0.0, temp - target_high))
            # Supply-air cooling is not heating. Keep it warm on mixed loads to
            # avoid mechanically cooling air that is immediately reheated.
            worst_heat = max(heat_errors)
            worst_cool = max(cool_errors)
            mixed = worst_heat > 0
            supply_k = (305.0 if mixed or worst_cool == 0 else
                        285.0 + s.cooling_sat_reset * max(0.0, 1.0 - worst_cool / 2.0))
            cool_gain = (s.warm_gain if warm else s.cooling_gain) * (1.0 if not mixed else 0.8)
            heating = [min(s.heating_cap, s.heating_gain * e +
                           (s.cold_feedforward * max(0.0, 275.0 - outside) * min(e, 1.0)))
                       for e in heat_errors]
            cooling = [min(s.cooling_cap, cool_gain * e) for e in cool_errors]
            # Normalized flow at 200 Pa: pressure escalates only when the
            # largest demand cannot be supplied at full damper opening.
            demand = max(max(heating), max(cooling))
            if warm and s.warm_escalation_only and s.warm_gain * worst_cool <= 1.:
                continue
            pressure = min(2000., 200. * max(1., demand) ** 2)
            scale = math.sqrt(200. / pressure)
            plans.append((unit, heating, cooling, worst_heat, pressure, scale, supply_k, demand))
        if not plans:
            return self.parent.apply(baseline, obs, nominal)
        # Preserve P7 on untouched AHUs. If every AHU is overridden, avoid
        # unnecessarily running the expensive parent and start with idle actions.
        if len(plans) == len(baseline.ahus):
            continuous, discrete = baseline._make_idle_actions()
        else:
            result = self.parent.apply(baseline, obs, nominal)
            continuous = result["continuous_action"].copy()
            discrete = result["discrete_action"].copy()
        for unit, heating, cooling, worst_heat, pressure, scale, supply_k, demand in plans:
            discrete[unit["run"]] = int(demand > 0)
            continuous[unit["pressure"]] = pressure / 1000. - 1. if demand > 0 else -1.
            continuous[unit["supply"]] = (supply_k - 295.) / 10.
            if unit.get("recirc") is not None:
                continuous[unit["recirc"]] = 1.  # Equipment caps at 70%.
            for zone, heat, cool in zip(unit["zones"], heating, cooling):
                continuous[zone["damper"]] = 2. * min(1., scale * max(heat, cool)) - 1.
                if zone["valve"] is not None:
                    continuous[zone["valve"]] = 1. if heat > 0 else -1.
        if baseline.water_run is not None:
            # Coordinate the shared water plant over all overridden and untouched
            # AHUs. Untouched active heat keeps P7's boiler settings as a floor.
            untouched_heat = bool(discrete[baseline.water_run]) and any(
                zone["valve"] is not None and continuous[zone["valve"]] > -1.
                and discrete[unit["run"]]
                for unit in baseline.ahus if not any(unit is p[0] for p in plans)
                for zone in unit["zones"]
            )
            worst = max(p[3] for p in plans)
            discrete[baseline.water_run] = int(worst > 0 or untouched_heat)
            if worst > 0:
                water_k = min(350., s.water_min_k + s.water_error_gain * worst)
                bar = min(20., s.water_min_bar + s.water_pressure_gain * worst)
                if baseline.water_supply is not None:
                    v = (water_k - 330.) / 20.
                    continuous[baseline.water_supply] = max(v, continuous[baseline.water_supply]) if untouched_heat else v
                if baseline.water_pressure is not None:
                    v = bar / 10. - 1.
                    continuous[baseline.water_pressure] = max(v, continuous[baseline.water_pressure]) if untouched_heat else v
            elif not untouched_heat:
                for idx in (baseline.water_supply, baseline.water_pressure):
                    if idx is not None:
                        continuous[idx] = -1.
        return {"continuous_action": continuous, "discrete_action": discrete}



class P8Policy(P7Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = LoadActor(self.actor, Settings(**{'cold_below': 275.0, 'warm_above': 290.0, 'heating_gain': 0.25, 'cooling_gain': 0.285, 'heating_cap': 0.55, 'cooling_cap': 2.0, 'margin': 0.9, 'night_setback': 3.0, 'cold_feedforward': 0.0, 'water_min_k': 350.0, 'water_min_bar': 20.0, 'water_error_gain': 4.0, 'water_pressure_gain': 4.0, 'cooling_sat_reset': 0.0, 'warm_margin': 1.25, 'warm_escalation_only': False, 'warm_gain': 0.3}),
                               True, True)


from collections import deque
from dataclasses import replace

class HeatingTimingActor:
    """Use the coldest served zone to set a building-wide heating target."""

    def __init__(self, parent, weights):
        self.parent = parent
        self.weights = tuple(float(weight) for weight in weights)
        if len(self.weights) not in (8, 12, 16) or not all(math.isfinite(w) for w in self.weights):
            raise ValueError("P9 requires eight timing weights and optional four-weight equipment controls")
        self.active = any(self.weights)
        self.learn_cooling = any(self.weights[12:])
        self.history = deque(maxlen=4)
        self.baseline = None

    def apply(self, baseline, obs, nominal):
        if not self.active:
            return self.parent.apply(baseline, obs, nominal)
        if baseline is not self.baseline:
            self.baseline = baseline
            self.history.clear()

        now = baseline._value(obs, baseline.fields.get("comfort_mode_now"))
        soon = baseline._value(obs, baseline.fields.get("comfort_mode_soon"))
        if not (math.isfinite(now) and math.isfinite(soon)):
            self.history.clear()
            return self.parent.apply(baseline, obs, nominal)

        if self.learn_cooling and self.parent.warm_enabled and max(now, soon) >= 0.5:
            cooling_reset = self.warm_supply_reset(baseline, obs)
            if cooling_reset > 0.0:
                self.history.clear()
                settings = replace(self.parent.settings, cooling_sat_reset=cooling_reset)
                return replace(self.parent, settings=settings).apply(baseline, obs, nominal)
        observation = self.cold_zones(baseline, obs) if self.parent.cold_enabled else None
        if observation is None:
            self.history.clear()
            return self.parent.apply(baseline, obs, nominal)
        temperatures, outdoor = observation
        self.history.append(temperatures)
        coldest = min(temperatures, key=temperatures.get)
        if now >= 0.5 or len(self.history) < 4 or coldest not in self.history[0]:
            return self.parent.apply(baseline, obs, nominal)

        low, high = baseline.comfort
        temperature = temperatures[coldest]
        cooling_trend = self.history[0][coldest] - temperature
        features = (1.0, self.bounded((275.0 - outdoor) / 20.0),
                    self.bounded((low - temperature) / 5.0), self.bounded(cooling_trend))
        settings = self.parent.settings
        if soon < 0.5:
            adjustment = sum(w * x for w, x in zip(self.weights[:4], features))
            settings = replace(settings, night_setback=min(5.0, max(2.0, settings.night_setback + adjustment)))
            if len(self.weights) >= 12 and low - settings.night_setback - temperature < 1.5:
                # Trim the water temperature during light eco heating. P8's
                # shared-plant coordination still handles every active AHU.
                adjustment = 6.0 * sum(w * x for w, x in zip(self.weights[8:12], features))
                water_floor = max(310.0, settings.water_min_k - min(15.0, max(0.0, adjustment)))
                settings = replace(settings, water_min_k=water_floor)
        else:
            adjustment = sum(w * x for w, x in zip(self.weights[4:8], features))
            margin = min(1.5, max(0.0, settings.margin + adjustment))
            effective_margin = min(max(margin, settings.margin), (high - low) / 2.0)
            # P8 shares this setting with cold-side cooling. In a mixed load,
            # preserve both its heating and cooling targets.
            if max(temperatures.values()) <= high - effective_margin:
                settings = replace(settings, margin=margin)
        if settings == self.parent.settings:
            return self.parent.apply(baseline, obs, nominal)
        return replace(self.parent, settings=settings).apply(baseline, obs, nominal)

    def cold_zones(self, baseline, obs):
        temperatures = {}
        outdoor = math.inf
        for index, unit in enumerate(baseline.ahus):
            outside = self.outdoor_temperature(baseline, obs, unit.get("outdoor"))
            if not math.isfinite(outside):
                return None
            if outside >= self.parent.settings.cold_below:
                continue
            outdoor = min(outdoor, outside)
            for zone_index, zone in enumerate(unit["zones"]):
                state = baseline._read_zone(obs, zone, baseline.comfort)
                if state is None or not math.isfinite(state["temperature_k"]):
                    return None
                temperatures[(index, zone_index)] = state["temperature_k"]
        return (temperatures, outdoor) if temperatures else None

    def warm_supply_reset(self, baseline, obs):
        temperatures = []
        outdoor = -math.inf
        for unit in baseline.ahus:
            outside = self.outdoor_temperature(baseline, obs, unit.get("outdoor"))
            if not math.isfinite(outside) or outside < self.parent.settings.warm_above:
                return 0.0
            outdoor = max(outdoor, outside)
            for zone in unit["zones"]:
                state = baseline._read_zone(obs, zone, baseline.comfort)
                if state is None or not math.isfinite(state["temperature_k"]):
                    return 0.0
                temperatures.append(state["temperature_k"])
        if not temperatures:
            return 0.0
        hottest = max(temperatures)
        features = (1.0, self.bounded((outdoor - 290.0) / 20.0),
                    self.bounded((hottest - baseline.comfort[1]) / 3.0),
                    self.bounded((hottest - min(temperatures)) / 5.0))
        return min(6.0, max(0.0, 4.0 * sum(w * x for w, x in zip(self.weights[12:], features))))

    @staticmethod
    def outdoor_temperature(baseline, obs, index):
        raw = baseline._value(obs, index)
        return raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, index)

    @staticmethod
    def bounded(value):
        return min(1.0, max(-1.0, value))



class P9Policy(P8Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = HeatingTimingActor(self.actor, (-0.5155296088526344, 0.15637133429987868, -1.2326121272393926, 0.9072516115706513, 0.41489158160333994, -0.18983086539258626, -0.20276706332361424, 0.19749298905622806, 0.0, 0.0, 0.0, 0.0, 1.7347812531774052, -2.1723152766170544, 0.355384019716912, -0.48260416520874033))


"""Learn zone responses from delayed measurements and dispatch physical loads."""




class ZoneResponse:
    """One bounded online estimate of K/kW per zone.

    The simulator samples the zone sensor *before* applying the step's heat.
    At decision t, the measurement reflects command t-2. Keep the two most
    recent commands as (intercept, conductance) pairs, so their net thermal
    power in kW can be evaluated at the actual end temperature.
    """

    MEMORY = 0.53

    def __init__(self, temperature, gain):
        self.gain = gain
        self.last = temperature
        zero = np.zeros_like(temperature)
        self.last_delta = self.last_power = zero
        self.observed = self.pending = (zero, zero)

    def predict(self, temperature):
        # Difference consecutive steps to remove slowly changing wall loads.
        # dT[t] ~ memory * dT[t-1] + gain * (power[t] - power[t-1]).
        intercept, conductance = self.observed
        power = intercept - conductance * temperature
        change = power - self.last_power
        delta = temperature - self.last
        response = delta - self.MEMORY * self.last_delta

        self.innovation = response / self.gain - change
        self.stable = (np.abs(change) < 0.06) & (np.abs(delta) < 0.15)

        # Small changes give unreliable gain estimates, particularly around
        # arrivals and changes in the building's scheduled internal gains.
        sample = np.divide(response, change, out=self.gain.copy(), where=np.abs(change) > 0.05)
        weight = 0.6 * np.minimum(1.0, (change / 1.1) ** 2)
        self.gain += weight * (np.clip(sample, 0.07, 1.3) - self.gain)

        # Solve the implicit air exchange balance for the pending command.
        intercept, conductance = self.pending
        trend = self.MEMORY * delta + self.gain * (intercept - conductance * temperature - power)
        current = temperature + trend / (1.0 + self.gain * conductance)
        pending_power = intercept - conductance * current
        idle = current + self.MEMORY * (current - temperature) - self.gain * pending_power
        self.last, self.last_delta, self.last_power = temperature, delta, power
        self.observed = self.pending
        return current, idle


class Departures:
    """Infer a vacancy only after two locally detected and counted departures.

    In the shipped occupancy model two people are assigned to each room.
    When one leaves, the sensible heat gain drops by about 0.07 kW. The
    aggregate count sees this a step before the delayed thermal measurement.
    Wait one more sample to check the local change against both neighbours.
    """

    def __init__(self, size):
        self.counts = np.zeros(size, dtype=int)
        self.people = None
        self.drops = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)

    def update(self, people, innovation, stable):
        if not math.isfinite(people) or not 0 <= people <= 2 * len(self.counts):
            self.__init__(len(self.counts))
            return self.counts == 2
        if self.people is None or people > self.people:
            self.counts.fill(0)
            self.drops = (0, 0)
        if self.drops[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse + 0.07)
            possible = self.stable & (error < 0.024) & (self.counts < 2)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.drops[0]]]
            self.counts[best] += 1
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        drop = 0 if self.people is None else int(max(0, self.people - people))
        self.people = people
        self.drops = self.drops[1], drop
        return self.counts == 2


class PredictiveActor:
    """Use only the episode metadata, current observation and past commands."""

    # kW/K at full damper and 200 Pa, and full valve and 20 bar, respectively.
    AIR = 1.2 * 1.006 * 2.0 * math.sqrt(200.0 / 2000.0)
    WATER = 1000.0 * 4.18 * 0.108 * math.sqrt(20.0) / 3600.0
    DISCHARGE = 308.15

    def __init__(self, parent):
        self.parent = parent
        self.reset()

    def reset(self):
        self.baseline = None
        self.response = None
        self.pre_steps = self.day_steps = 0
        self.arrived = False
        self.departures = None

    @staticmethod
    def initial_gain(baseline, zones):
        """Use gateway zone areas as a prior when each VAV serves one room."""
        fallback = np.full(len(zones), 0.39)
        grid = getattr(baseline, "building_meta_data", {}).get("zone_map")
        if grid is None or np.ndim(grid) != 2 or not np.size(grid):
            return fallback
        import cv2

        count, _, stats, _ = cv2.connectedComponentsWithStats(
            (np.asarray(grid) == 0).astype(np.uint8), connectivity=4
        )
        if count != len(zones) + 1:
            return fallback
        # Resolve by sensor ID even if the AHU assignments are out of order.
        rooms = {baseline.fields.get(f"VAV_{i}_zone_air_temperature_sensor"): i
                 for i in range(1, count)}
        indices = [rooms.get(z["temperature"]) for z in zones]
        if None in indices or len(set(indices)) != len(zones):
            return fallback
        area = stats[indices, cv2.CC_STAT_AREA] * 0.20 ** 2
        return np.clip(46.0 / (area + 8.0), 0.12, 1.3)

    def targets(self, baseline, now, soon, people):
        low, high = baseline.comfort
        self.day_steps = self.day_steps + 1 if now else 0
        self.pre_steps = self.pre_steps + 1 if soon and not now else 0
        self.arrived = now and (self.arrived or people > 0)
        # An office may stay empty on a scheduled workday. Keep the morning
        # window open for late arrivals. Missing counts cannot suppress service.
        empty = people == 0 and ((self.day_steps > 6 and not self.arrived)
                                 or self.day_steps > 84)
        if now and self.day_steps >= 84:
            if self.departures is None:
                self.departures = Departures(len(self.response.gain))
            vacant = self.departures.update(people, self.response.innovation, self.response.stable)
        else:
            self.departures = None
            vacant = np.zeros_like(self.response.gain, dtype=bool)
        if (now and not empty) or self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2)
            return np.where(vacant, low - 4.0, low + margin), np.where(vacant, high + 4.0, high - margin)
        return np.full_like(vacant, low - 18.0, dtype=float), np.full_like(vacant, high + 20.0, dtype=float)

    def apply(self, baseline, obs, nominal):
        if self.baseline is not baseline:
            self.reset()
            self.baseline = baseline
        readings = [baseline._value(obs, baseline.fields.get(key))
                    for key in ("comfort_mode_now", "comfort_mode_soon", "num_occupants")]
        outdoor = []
        zones = []
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit.get("outdoor"))
            outside = raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit.get("outdoor"))
            if (not math.isfinite(outside) or not unit["zones"]
                    or any(unit.get(k) is None for k in ("pressure", "supply", "run", "recirc"))):
                break
            outdoor.append(outside)
            zones.extend(unit["zones"])
        states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
        if (not zones or len(outdoor) != len(baseline.ahus)
                or None in (baseline.water_run, baseline.water_supply, baseline.water_pressure)
                or any(z.get("damper") is None or z.get("valve") is None for z in zones)
                or not all(math.isfinite(v) for v in readings[:2])
                or any(s is None or not math.isfinite(s["temperature_k"]) for s in states)):
            self.reset()
            return self.parent.apply(baseline, obs, nominal)

        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        if self.response is None:
            self.response = ZoneResponse(temperature, self.initial_gain(baseline, zones))
        current, idle = self.response.predict(temperature)
        low, high = self.targets(baseline, readings[0] >= 0.5, readings[1] >= 0.5, readings[2])
        lower = (low - idle) / self.response.gain
        upper = (high - idle) / self.response.gain
        demand = np.clip(np.zeros_like(idle), lower, upper)

        continuous, discrete = baseline._make_idle_actions()
        air = np.zeros_like(temperature)
        intercept = np.zeros_like(temperature)
        valves = np.zeros_like(temperature)
        start = 0
        for unit, outside in zip(baseline.ahus, outdoor):
            stop = start + len(unit["zones"])
            group = slice(start, stop)
            start = stop
            if np.max(np.abs(demand[group])) < 0.06:
                continue
            air[group], intercept[group], valves[group] = self.dispatch(
                unit, outside, current[group], demand[group], lower[group], low[group], high[group],
                continuous, discrete,
            )

        # Keep the tank ready in heating weather. A cold start takes several
        # steps. Keep the pump off until at least one valve requests water.
        peak = valves.max()
        if peak > 0 or min(outdoor) < 293.0 or temperature.min() < baseline.comfort[0]:
            continuous[baseline.water_supply] = 1.0
        if peak > 0:
            # Water flow is proportional to valve opening times sqrt(pressure).
            # Scale the shared pump once, preserving each coil's requested flow.
            scale = max(0.10, peak)
            discrete[baseline.water_run] = 1
            continuous[baseline.water_pressure] = 2.0 * scale ** 2 - 1.0
            for zone, opening in zip(zones, valves / scale):
                continuous[zone["valve"]] = 2.0 * opening - 1.0
        self.response.pending = (intercept, air)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        """Turn signed kW requests into shared fan pressure and local air/water flows."""
        returning = current.mean()
        recirc, setpoint = 0.70, 305.0
        if demand.min() < -0.04 and demand.max() < 0.15:
            setpoint = 285.0
            if outside < returning - 1.0:
                recirc = np.clip((setpoint - outside) / (returning - outside), 0.0, 0.70)
        supply = min(setpoint, recirc * returning + (1.0 - recirc) * outside)

        heating = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
        cooling = np.maximum(0.0, -demand) / np.maximum(1.0, np.minimum(current, high) - supply)
        flow = np.minimum(1.60, np.maximum(heating, cooling) / self.AIR)
        peak = max(1.0, flow.max())
        # The running fan enforces a 10% damper minimum even in satisfied rooms.
        damper = np.maximum(0.10, flow / peak)
        air = self.AIR * peak * damper
        reheat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        capacity = self.WATER * (350.0 - supply)
        valve = np.minimum(1.0, reheat / capacity)

        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = 0.2 * peak ** 2 - 1.0
        continuous[unit["supply"]] = (setpoint - 295.0) / 10.0
        continuous[unit["recirc"]] = 2.0 * recirc - 1.0
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = 2.0 * opening - 1.0
        return air, air * supply + valve * capacity, valve





class WallExchange:
    """Learn geometry-dependent residuals on top of V67's material forecast."""

    def __init__(self, exterior, shared):
        self.exterior = exterior
        self.shared = shared
        self.total = shared.sum(axis=1)
        # Effective residual coefficients per step, in grid units. These are
        # learned for each room, not physical wall conductivity estimates.
        self.rates = np.full((2, len(exterior)), 0.04)
        self.weights = np.full((4, len(exterior)), 0.25)
        self.regret = np.zeros_like(self.weights)
        self.last = None

    def features(self, temperature, outdoor):
        outside = self.exterior * (outdoor - temperature)
        adjacent = self.shared @ temperature - self.total * temperature
        return np.stack((outside, adjacent))

    def predict(self, base, temperature, outdoor, scale, skip_adapt):
        # Only score predictions stored before this reading. Keep the unmodified
        # material model as an expert to avoid counting its losses twice.
        if self.last is not None and not skip_adapt:
            features, forecasts = self.last
            errors = temperature - forecasts
            advantage = np.abs(errors) - np.abs(errors[:1])
            self.regret = 0.90 * self.regret + np.clip(advantage, -0.05, 0.05)
            # Normalized LMS on the combined prediction. Bound large innovations
            # (e.g. unexpected arrivals) and keep conductances nonnegative.
            residual = np.clip(errors[3], -0.10, 0.10)
            step = 0.10 * residual / (0.04 + np.sum(features ** 2, axis=0))
            self.rates = np.clip(self.rates + features * step, 0.0, 0.20)

        features = self.features(temperature, outdoor) / scale
        ext, adj = self.rates * features
        corrections = np.clip(np.stack((np.zeros_like(ext), ext, adj, ext + adj)), -0.25, 0.25)
        self.last = features, base + corrections
        weights = np.exp((self.regret.min(axis=0) - self.regret) / 0.025)
        self.weights = weights / weights.sum(axis=0)
        return base + np.sum(self.weights * corrections, axis=0)

    def drift(self, temperature, outdoor, sl=slice(None), reference=None):
        # In an AHU rollout only its own rooms move. Hold rooms on other
        # units at their latest estimate, including across shared walls.
        shared = self.shared[sl]
        if reference is None:
            neighbors = shared @ temperature
        else:
            neighbors = shared @ reference + (temperature - reference[sl]) @ shared[:, sl].T
        ext = self.rates[0, sl] * self.exterior[sl] * (outdoor - temperature)
        adj = self.rates[1, sl] * (neighbors - self.total[sl] * temperature)
        _, we, wa, wb = self.weights[:, sl]
        return (we * np.clip(ext, -0.25, 0.25) + wa * np.clip(adj, -0.25, 0.25)
                + wb * np.clip(ext + adj, -0.25, 0.25))


    def _v76_bind_rollout_drift(self, outdoor, sl, reference):
        """Freeze only the geometry terms invariant within this one rollout."""
        shared = self.shared[sl]
        reference_neighbors = shared @ reference
        reference_rooms = reference[sl]
        shared_t = shared[:, sl].T
        exterior = self.rates[0, sl] * self.exterior[sl]
        adjacent = self.rates[1, sl]
        total = self.total[sl]
        _, we, wa, wb = self.weights[:, sl]
        def drift(temperature):
            neighbors = reference_neighbors + (temperature - reference_rooms) @ shared_t
            ext = exterior * (outdoor - temperature)
            adj = adjacent * (neighbors - total * temperature)
            return (we * np.clip(ext, -0.25, 0.25) + wa * np.clip(adj, -0.25, 0.25)
                    + wb * np.clip(ext + adj, -0.25, 0.25))
        return drift


class AdaptiveMaterialZoneResponse(ZoneResponse):
    """Per-zone online 2-node air + thermal-slab + outdoor-UA thermal response estimator.

    Closes the material-property adaptation gap (training buildings vary 3x in exterior facade
    conductivity and 3.1x in interior thermal-slab density; hidden buildings may vary even more)
    using online identification:
    - gain (K/kW), thermal memory (AR lag), and disturbance-reactive 1-step error sigma.
    - Latent per-zone thermal slab node `slab_temp` (updated every step, including overnight)
      with online-adapted coupling `slab_coupling` (K/step per K of `slab_temp - T_air`).
    - Online per-zone envelope UA conductance `ua_env` (K/step per K of `T_out - T_air`)
      estimated via bounded normalized LMS on calm steps when `|T_out - T_air| > 3 K`.
    When `adaptive_materials=False`, reproduces P21 BalancedTailSafeZoneResponse bit-for-bit.
    """

    MEM_MIN = 0.30
    MEM_MAX = 0.78
    MEM_LR = 0.12
    SIGMA_INIT = 0.025
    SIGMA_ALPHA = 0.15
    SLAB_ALPHA = 0.022       # ~45-step (~3.75 h) slab thermal time constant
    SLAB_K_INIT = 0.035      # initial K/step coupling per K of (T_slab - T_air)
    SLAB_K_MAX = 0.14
    SLAB_K_LR = 0.035
    UA_INIT = 0.0015         # initial K/step per K of (T_out - T_air)
    UA_MAX = 0.020
    UA_LR = 0.025
    MAX_CORR_K = 0.65        # bound per-step residual correction for stability

    def __init__(self, temperature, gain, *, adapt_memory=True, tail_safe=True, adaptive_materials=True):
        super().__init__(temperature, gain)
        self.adapt_memory = adapt_memory
        self.tail_safe = tail_safe
        self.adaptive_materials = adaptive_materials
        self.memory = np.full_like(temperature, self.MEMORY, dtype=float)
        self.sigma = np.full_like(temperature, self.SIGMA_INIT, dtype=float)
        self.walls = None
        self.geometry_control = False
        self.wall_forecast = self.material_forecast = None
        self.slab_temp = np.asarray(temperature, dtype=float).copy()
        self.slab_coupling = np.full_like(temperature, self.SLAB_K_INIT, dtype=float)
        self.ua_env = np.full_like(temperature, self.UA_INIT, dtype=float)
        self.slab_gap = np.zeros_like(temperature, dtype=float)
        self.prev_current = None
        self.last_outdoor = None
        self.steps = 0
        # Four per-zone hypotheses: AR only, slab only, envelope only, both.
        self.forecasts = None
        self.regret = np.zeros((4, len(temperature)), dtype=float)

    def _material_weights(self, temperature, skip_adapt):
        """Compare forecasts made before this sensor reading, in kelvin."""
        if self.forecasts is not None and not skip_adapt:
            error = np.abs(self.forecasts - temperature)
            # Discount old evidence and bound the influence of a single
            # unusual transition (e.g. occupants arriving or a door opening).
            self.regret *= 0.90
            self.regret += np.clip(error - error[:1], -0.05, 0.05)
        # One initial sigma of accumulated advantage gives odds of e:1.
        weights = np.exp((self.regret.min(axis=0) - self.regret) / self.SIGMA_INIT)
        weights /= weights.sum(axis=0)
        return weights[1] + weights[3], weights[2] + weights[3]

    def predict(self, temperature, *, outdoor=None, skip_adapt=False):
        if self.prev_current is not None and not skip_adapt:
            err = np.abs(temperature - self.prev_current)
            clipped_err = np.minimum(0.40, err)
            if self.tail_safe:
                alpha = np.where(err > 1.0, 0.65, self.SIGMA_ALPHA)
                self.sigma += alpha * (clipped_err - self.sigma)
            else:
                self.sigma += self.SIGMA_ALPHA * (clipped_err - self.sigma)

        intercept, conductance = self.observed
        power = intercept - conductance * temperature
        change = power - self.last_power
        delta = temperature - self.last

        if self.adapt_memory and self.steps >= 2 and not skip_adapt:
            mem_mask = (np.abs(self.last_delta) > 0.04) & (np.abs(change) < 0.08)
            mem_num = delta - self.gain * change
            mem_sample = np.divide(mem_num, self.last_delta, out=self.memory.copy(), where=mem_mask)
            mem_weight = np.where(
                mem_mask, self.MEM_LR * np.minimum(1.0, (self.last_delta / 0.15) ** 2), 0.0
            )
            self.memory += mem_weight * (np.clip(mem_sample, self.MEM_MIN, self.MEM_MAX) - self.memory)

        response = delta - self.memory * self.last_delta
        self.innovation = response / self.gain - change
        self.stable = (np.abs(change) < 0.06) & (np.abs(delta) < 0.15)

        if not skip_adapt:
            sample = np.divide(response, change, out=self.gain.copy(), where=np.abs(change) > 0.05)
            weight = 0.6 * np.minimum(1.0, (change / 1.1) ** 2)
            self.gain += weight * (np.clip(sample, 0.07, 1.3) - self.gain)

        # Online 2-node thermal slab + outdoor envelope UA identification.
        env_corr = 0.0
        slab_corr = 0.0
        if self.adaptive_materials:
            slab_gap_now = self.slab_temp - temperature
            out_arr = None
            if outdoor is not None and len(outdoor) == len(temperature):
                out_arr = np.asarray(outdoor, dtype=float)
            elif self.last_outdoor is not None:
                out_arr = self.last_outdoor

            if self.steps >= 2 and not skip_adapt:
                calm = (np.abs(change) < 0.08) & (np.abs(delta) < 1.2)
                if np.any(calm):
                    base_pred = self.memory * self.last_delta + self.gain * change
                    residual = delta - base_pred
                    # Attribute residual smoothly to (T_slab - T_air) and (T_out - T_air).
                    if out_arr is not None:
                        d_out = out_arr - temperature
                        env_mask = calm & (np.abs(d_out) > 3.0)
                        if np.any(env_mask):
                            pred_env = self.ua_env * d_out + self.slab_coupling * slab_gap_now
                            grad_ua = (residual - pred_env) * d_out / (d_out * d_out + 25.0)
                            self.ua_env = np.where(
                                env_mask,
                                np.clip(self.ua_env + self.UA_LR * grad_ua, 0.0, self.UA_MAX),
                                self.ua_env,
                            )
                    slab_mask = calm & (np.abs(slab_gap_now) > 0.35)
                    if np.any(slab_mask):
                        pred_slab = self.slab_coupling * slab_gap_now + (
                            self.ua_env * (out_arr - temperature) if out_arr is not None else 0.0
                        )
                        grad_sk = (residual - pred_slab) * slab_gap_now / (slab_gap_now * slab_gap_now + 1.0)
                        self.slab_coupling = np.where(
                            slab_mask,
                            np.clip(self.slab_coupling + self.SLAB_K_LR * grad_sk, 0.0, self.SLAB_K_MAX),
                            self.slab_coupling,
                        )

            # Advance latent slab node toward measured zone air temperature.
            self.slab_temp += self.SLAB_ALPHA * (temperature - self.slab_temp)
            self.slab_gap = self.slab_temp - temperature
            if out_arr is not None:
                self.last_outdoor = out_arr.copy()
                # Only apply incremental UA + slab correction beyond the AR memory term on large gaps
                # (calm overnight/steady-state drift is already partly reflected in `delta`).
                env_pull = self.ua_env * (out_arr - temperature)
            else:
                env_pull = 0.0
            slab_pull = self.slab_coupling * self.slab_gap
            # Blend in strongly when air temperature jumps rapidly away from slab (morning recovery)
            # or when extreme outdoor delta pushes envelope loss.
            jump_scale = np.minimum(1.0, np.abs(delta) / 0.80)
            slab_corr = np.clip(slab_pull * (0.25 + 0.75 * jump_scale), -self.MAX_CORR_K, self.MAX_CORR_K)
            env_corr = np.clip(env_pull * 0.25, -0.25, 0.25)

        intercept, conductance = self.pending
        trend = self.memory * delta + self.gain * (intercept - conductance * temperature - power)
        if self.adaptive_materials:
            slab_w, env_w = self._material_weights(temperature, skip_adapt)
            scale = 1.0 + self.gain * conductance
            base = temperature + trend / scale
            self.forecasts = np.stack((
                base, base + slab_corr / scale, base + env_corr / scale,
                base + (slab_corr + env_corr) / scale,
            ))
            trend = trend + slab_w * slab_corr + env_w * env_corr
        current = temperature + trend / (1.0 + self.gain * conductance)

        def unforced(estimate):
            # One further step after the pending command, with the HVAC off.
            pending_power = intercept - conductance * estimate
            idle = estimate + self.memory * (estimate - temperature) - self.gain * pending_power
            if self.adaptive_materials:
                gap = self.slab_temp + self.SLAB_ALPHA * (estimate - self.slab_temp) - estimate
                env_next = self.ua_env * (self.last_outdoor - estimate) if self.last_outdoor is not None else 0.0
                idle = idle + np.clip(
                    0.5 * slab_w * self.slab_coupling * gap + 0.25 * env_w * env_next,
                    -self.MAX_CORR_K,
                    self.MAX_CORR_K,
                )
            return idle

        idle = unforced(current)
        self.material_forecast = (current, idle)
        # Learn and expose both predictions on identical inputs. Only the
        # selected model drives the tracking error, control targets and MPC.
        self.wall_forecast = None
        if self.walls is not None and self.adaptive_materials and out_arr is not None:
            wall_current = self.walls.predict(current, temperature, out_arr, scale, skip_adapt)
            wall_idle = unforced(wall_current) + self.walls.drift(wall_current, out_arr)
            self.wall_forecast = (wall_current, wall_idle)
            if self.geometry_control:
                current, idle = self.wall_forecast
        self.last, self.last_delta, self.last_power = temperature, delta, power
        self.observed = self.pending
        self.prev_current = current.copy()
        self.steps += 1
        return current, idle


class HvacSystemId:
    """Online HVAC plant & duct parameter auto-identifier with safe physical defaults.

    Closes the HVAC-system adaptation gap on unseen buildings by identifying:
    - Boiler vs. Air-Source Heat Pump (ASHP) heat source (adjusts energy/carbon weights using
      temperature-dependent COP_ashp(T_out) when ASHP is detected from metadata/observations).
    - Actual boiler/tank heating & cooling slew rates (K/step) from measured tank transitions.
    - Per-AHU airflow ceiling (m³/s) when `supply_air_flowrate_sensor` is exposed.
    - Equipment running floors (`min_damper`, `min_pressure_pa`, `max_recirc`) from metadata if set.
    """

    DEFAULT_MAX_FLOW_M3_S = 18.5
    DEFAULT_EMERGENCY_MAX_FLOW_M3_S = 19.5
    DEFAULT_HEAT_RATE_K = 0.50
    DEFAULT_COOL_RATE_K = 0.10
    DEFAULT_ASHP_COP_REF = 3.2  # at 280 K (~7 C) outdoor temperature

    def __init__(self, metadata=None, field_names=None, num_ahus=1):
        meta = metadata if isinstance(metadata, dict) else {}

        def bounded(key, default, lo, hi):
            try:
                value = float(meta.get(key, default))
            except (TypeError, ValueError, OverflowError):
                return default
            return min(hi, max(lo, value)) if math.isfinite(value) else default

        def mentions_pump(value):
            name = str(value).lower().replace("-", "_").replace(" ", "_")
            return any(token in name for token in ("ashp", "heat_pump", "heatpump"))

        names = () if field_names is None else field_names
        self.is_ashp = any(mentions_pump(n) for n in names) or any(
            (mentions_pump(key) and str(value).strip().lower() in {"true", "1", "yes", "on"})
            or (isinstance(value, str) and mentions_pump(value))
            for key, value in meta.items()
        )
        self.min_damper = bounded("min_damper_setting", 0.10, 0.0, 1.0)
        self.min_pressure_pa = bounded("min_static_pressure", 200.0, 50.0, 2000.0)
        self.max_recirc = bounded("max_recirculation", 0.70, 0.0, 1.0)
        self.min_peak = math.sqrt(self.min_pressure_pa / 200.0)
        self.custom_limits = (self.min_damper, self.min_peak, self.max_recirc) != (0.10, 1.0, 0.70)
        self.boiler_heat_rate = bounded("boiler_heating_rate", self.DEFAULT_HEAT_RATE_K, 0.05, 10.0)
        self.boiler_cool_rate = bounded("boiler_cooling_rate", self.DEFAULT_COOL_RATE_K, 0.02, 10.0)
        self.rate_obs_count = 0

        self.max_flow_m3_s = np.full(max(1, int(num_ahus)), self.DEFAULT_MAX_FLOW_M3_S, dtype=float)
        self.flow_obs_count = np.zeros(max(1, int(num_ahus)), dtype=int)

    def ashp_cop(self, outdoor_k):
        """Outdoor-temperature-dependent COP estimate for Air-Source Heat Pumps."""
        # Realistic commercial ASHP curve: ~3.2 at 280 K, drops toward 1.5 at 250 K, rises toward 4.2 at 295 K.
        if outdoor_k is None or not math.isfinite(float(outdoor_k)):
            return self.DEFAULT_ASHP_COP_REF
        return float(np.clip(self.DEFAULT_ASHP_COP_REF + 0.055 * (float(outdoor_k) - 280.0), 1.35, 4.5))

    def update_tank_rates(self, prev_tank, measured_tank, cmd_tank, instant_boiler):
        if instant_boiler is True:
            return
        if not (
            cmd_tank is not None
            and math.isfinite(prev_tank)
            and math.isfinite(measured_tank)
            and 310.0 <= prev_tank <= 350.0
            and 310.0 <= measured_tank <= 350.0
        ):
            return
        delta = measured_tank - prev_tank
        alpha = 0.20 if self.rate_obs_count < 10 else 0.08
        if cmd_tank >= prev_tank + 2.0 and delta > 0.05:
            # Observed heating step (cap at 5.0 K/step to ignore sensor glitches)
            self.boiler_heat_rate = float(np.clip((1.0 - alpha) * self.boiler_heat_rate + alpha * delta, 0.05, 5.0))
            self.rate_obs_count += 1
        elif cmd_tank <= prev_tank - 2.0 and delta < -0.02:
            self.boiler_cool_rate = float(np.clip((1.0 - alpha) * self.boiler_cool_rate + alpha * (-delta), 0.02, 5.0))
            self.rate_obs_count += 1

    def estimate_next_tank(self, measured_tank, instant_boiler):
        if instant_boiler is True:
            return 350.0
        if math.isfinite(measured_tank) and 310.0 <= measured_tank <= 350.0:
            # Estimate tank temperature after 1 heating step toward 350 K
            return float(min(350.0, measured_tank + self.boiler_heat_rate))
        return 350.0

    def update_ahu_flow_cap(self, ahu_idx, measured_flow_m3_s, commanded_flow_m3_s):
        if ahu_idx < 0 or ahu_idx >= len(self.max_flow_m3_s):
            return
        if not (math.isfinite(measured_flow_m3_s) and measured_flow_m3_s > 0.5):
            return
        # When commanded flow clearly exceeds measured flow, the AHU is hitting its real volumetric ceiling.
        if commanded_flow_m3_s > measured_flow_m3_s * 1.05:
            cap = float(np.clip(measured_flow_m3_s * 0.96, 4.0, 60.0))
            alpha = 0.25 if self.flow_obs_count[ahu_idx] < 5 else 0.10
            self.max_flow_m3_s[ahu_idx] = (1.0 - alpha) * self.max_flow_m3_s[ahu_idx] + alpha * cap
            self.flow_obs_count[ahu_idx] += 1
        elif measured_flow_m3_s > self.max_flow_m3_s[ahu_idx]:
            self.max_flow_m3_s[ahu_idx] = float(np.clip(measured_flow_m3_s * 1.02, 4.0, 60.0))
            self.flow_obs_count[ahu_idx] += 1

    def get_ahu_max_flow(self, ahu_idx, emergency=False):
        if 0 <= ahu_idx < len(self.max_flow_m3_s):
            base = float(self.max_flow_m3_s[ahu_idx])
            return base * 1.05 if emergency else base
        return self.DEFAULT_EMERGENCY_MAX_FLOW_M3_S if emergency else self.DEFAULT_MAX_FLOW_M3_S


# V72 per-room occupancy is learned (see occupancy_overlay.py), not AdaptiveSafeOccupancy.

class AdaptiveBuildingActor(PredictiveActor):
    """P23: Building-agnostic online-adaptive controller (zero offline overfitting).

    Extends P21 BalancedTailSafeActor by closing the two main hidden-building adaptation gaps:
    1. Material properties (`AdaptiveMaterialZoneResponse`): online 2-node air + latent thermal-slab
       node + outdoor envelope UA conductance (handles 3x+ variation in facade conductivity and
       thermal-slab density across buildings).
    2. HVAC systems (`HvacSystemId`): online boiler/tank slew-rate learning, per-AHU volumetric
       airflow ceiling auto-identification (via `supply_air_flowrate_sensor` when exposed),
       metadata-driven equipment running floors, and ASHP/heat-pump COP-aware economic weights.
    Setting `adaptive_materials=False, adaptive_hvac=False` reproduces P21 bit-for-bit.
    """

    WEEKDAY_PRICE = np.array([
        16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
        20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
        16.0, 16.0, 16.0, 16.0, 16.0,
    ], dtype=float)
    WEEKEND_PRICE = np.full(24, 16.0, dtype=float)
    GRID_CARBON = np.array([
        88.1967, 87.7919, 87.8761, 87.8305, 88.0028, 88.1965,
        89.7066, 93.9795, 98.8587, 100.7854, 101.3867, 101.7796,
        102.5919, 103.4404, 104.1380, 104.7359, 102.0714, 97.0423,
        93.5790, 92.4636, 91.7291, 90.6921, 89.7655, 88.9995,
    ], dtype=float)

    GAS_PRICE_USD_KWH = 7.50 / 293.07107
    GAS_CARBON_KG_KWH = 53.12 / 293.07107

    AIR_RHO_CP = 1.2 * 1.006
    COOL_COP = 3.5
    FAN_EFF = 0.9
    MAX_FLOW_M3_S = 18.5
    EMERGENCY_MAX_FLOW_M3_S = 19.5
    MAX_EMERGENCY_FLOW = math.sqrt(10.0)  # 3.16227766 -> exact 2,000 Pa max static pressure
    SAT_CANDIDATES = (287.0, 289.0, 291.0, 293.0, 296.0, 305.0)
    SYNC_HEAT_STEPS = (3.0, 6.5)
    COOL_PULSES = (0.45, 0.90)

    def __init__(
        self,
        parent,
        *,
        horizon=10,
        tail_safe=True,
        adaptive_materials=True,
        adaptive_hvac=True,
        adapt_memory=True,
        adaptive_recovery=True,
        econ_flush=True,
        mpc_enabled=True,
        coast_enabled=True,
        sat_search=True,
        pulse_enabled=True,
        tou_enabled=True,
        smart_boiler=True,
        adaptive_occ=True,
        heat_feedback=True,
        base_margin=0.018,
        sigma_mult=0.95,
        terminal_discount=0.97,
        comfort_risk_mult=1.00,
        max_step0_dev=0.12,
        min_gain_frac=0.002,
        vacant_widen_k=None,
        empty_day_widen_k=4.2,
        tail_barrier_k=2.5,
        tail_barrier_weight=4.0,
    ):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = horizon
        self.tail_safe = tail_safe
        self.adaptive_materials = adaptive_materials
        self.adaptive_hvac = adaptive_hvac
        self.adapt_memory = adapt_memory
        self.adaptive_recovery = adaptive_recovery
        self.econ_flush = econ_flush
        self.mpc_enabled = mpc_enabled
        self.coast_enabled = coast_enabled
        self.sat_search = sat_search
        self.pulse_enabled = pulse_enabled
        self.tou_enabled = tou_enabled
        self.smart_boiler = smart_boiler
        self.adaptive_occ = adaptive_occ
        self.heat_feedback = heat_feedback
        self.base_margin = float(base_margin)
        self.sigma_mult = float(sigma_mult)
        self.terminal_discount = float(terminal_discount)
        self.comfort_risk_mult = float(comfort_risk_mult)
        self.max_step0_dev = float(max_step0_dev)
        self.min_gain_frac = float(min_gain_frac)
        # Use P20's vacancy allowance only with the adaptive response.
        # Preserve the tighter P21 behavior for the existing ablation.
        if vacant_widen_k is None:
            vacant_widen_k = 3.5 if adaptive_materials else 1.8
        self.vacant_widen_k = float(vacant_widen_k)
        self.vacant_fence = 3.5 if adaptive_materials else 2.0
        self.vacant_limit = 4.2 if adaptive_materials else 2.5
        self.empty_day_widen_k = float(empty_day_widen_k)
        self.tail_barrier_k = float(tail_barrier_k)
        self.tail_barrier_weight = float(tail_barrier_weight)
        super().__init__(parent)

    def reset(self):
        super().reset()
        self.slices = {}
        self.areas = {}
        self.total_zones = 1
        self.num_ahus = 1
        self.prev_now = None
        self.prev_schedule_flip = False
        self.delayed_flip = False
        self.saw_soon_today = False
        self.end_steps = 0
        self.peak_people = 0.0
        self.observed_full_morning = False
        self.ctx_now = False
        self.ctx_soon = False
        self.ctx_empty = False
        self.ctx_eod_off = False
        self.ctx_people = math.nan
        self.ctx_hod = math.nan
        self.ctx_weekday = True
        self.wall_exposure = None
        self.shared_walls = None
        self.weekday_recovery_hours = None
        self.hours_until_next_occupancy = None
        self.holiday_probability = 0.0
        self.holiday_mode = False
        self._last_empty = None
        self._holiday_day = None
        self._unscheduled_arrival = False
        self.deep_weekend_setback = False
        self.ctx_tank = math.nan
        self.ctx_outdoor = None
        self.previous_valves = None
        self.previous_tank = math.nan
        self.last_tank_cmd = None
        self.instant_boiler = None
        self.boiler_armed = False
        self.heated_steps_ago = 10**6
        self.hvac_id = None
        self.ahu_flow_sensors = []
        self.prev_ahu_cmd_flow = None
        self._cur_ahu_idx = None
        self.decisions = {}

    @staticmethod
    def _wall_geometry(plan, grid, labels, indices, areas):
        """Compute exterior and shared wall faces per floor cell in AHU order."""
        if plan is None:
            return None
        try:
            floor = np.asarray(plan)
        except (TypeError, ValueError):
            return None
        if (floor.shape != labels.shape or floor.dtype.kind not in "iuf"
                or not np.isin(floor, (0, 1, 2)).all()
                or not np.array_equal(floor == 2, np.asarray(grid) == 2)
                or np.any((labels > 0) & (floor != 0))):
            return None

        def neighbors(mask, outside=False):
            padded = np.pad(mask.astype(np.uint8), 1, constant_values=outside)
            return (padded[:-2, 1:-1] + padded[2:, 1:-1]
                    + padded[1:-1, :-2] + padded[1:-1, 2:])

        # Mirror the simulator's four-neighbor exterior shell. A doorway
        # separating components on the zone map need not be a physical wall.
        shell = (floor == 1) & (neighbors(floor == 2, outside=True) > 0)
        edges = np.bincount(labels.ravel(), weights=neighbors(shell).ravel())
        exposure = edges[indices] / areas
        # A shared wall is a physical wall cell with different room labels
        # on opposite sides. Count each contact in both directions. Exclude
        # doorways (floor == 0) and exterior shell cells.
        interior = (floor == 1) & ~shell
        counts = np.zeros((len(indices) + 1, len(indices) + 1), dtype=float)
        for rooms, walls in ((labels, interior), (labels.T, interior.T)):
            a, b = rooms[:-2], rooms[2:]
            mask = walls[1:-1] & (a > 0) & (b > 0) & (a != b)
            np.add.at(counts, (a[mask], b[mask]), 1.0)
        shared = (counts + counts.T)[np.ix_(indices, indices)] / areas[:, None]
        return (exposure, shared) if np.any(exposure) or np.any(shared) else None

    def _room_areas(self, baseline, zones):
        self.wall_exposure = None
        self.shared_walls = None
        grid = getattr(baseline, "building_meta_data", {}).get("zone_map")
        if grid is None or np.ndim(grid) != 2 or not np.size(grid):
            return None
        try:
            import cv2
        except ImportError:
            return None
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (np.asarray(grid) == 0).astype(np.uint8), connectivity=4
        )
        if count != len(zones) + 1:
            return None
        rooms = {
            baseline.fields.get(f"VAV_{i}_zone_air_temperature_sensor"): i
            for i in range(1, count)
        }
        indices = [rooms.get(z.get("temperature")) for z in zones]
        if None in indices or len(set(indices)) != len(zones):
            return None
        areas = stats[indices, cv2.CC_STAT_AREA].astype(float)
        if not np.all(areas > 0):
            return None
        plan = baseline.building_meta_data.get("floor_plan")
        geometry = self._wall_geometry(plan, grid, labels, indices, areas)
        if geometry is not None:
            self.wall_exposure, self.shared_walls = geometry
        return areas

    def initial_gain(self, baseline, zones):
        self.slices = {}
        self.areas = {}
        areas = self._room_areas(baseline, zones)
        start = 0
        for unit in baseline.ahus:
            stop = start + len(unit["zones"])
            sl = slice(start, stop)
            self.slices[id(unit)] = sl
            if areas is not None:
                w = areas[sl]
                self.areas[id(unit)] = w / w.sum()
            else:
                self.areas[id(unit)] = np.full(stop - start, 1.0 / max(1, stop - start))
            start = stop
        self.total_zones = max(1, len(zones))
        self.num_ahus = max(1, len(baseline.ahus))
        self.hvac_id = HvacSystemId(
            metadata=getattr(baseline, "building_meta_data", {}),
            field_names=getattr(baseline, "fields", {}).keys(),
            num_ahus=self.num_ahus,
        )
        self.ahu_flow_sensors = []
        fields = getattr(baseline, "fields", {})
        for i in range(1, self.num_ahus + 1):
            self.ahu_flow_sensors.append(fields.get(f"ahs_ahu_{i}_supply_air_flowrate_sensor"))
        self.prev_ahu_cmd_flow = None
        if areas is not None:
            return np.clip(46.0 / (0.04 * areas + 8.0), 0.12, 1.3)
        return np.full(len(zones), 0.39)

    @staticmethod
    def _decode_time(baseline, obs):
        fields = baseline.fields
        hc = baseline._value(obs, fields.get("hod_cos_000"))
        hs = baseline._value(obs, fields.get("hod_sin_000"))
        hod = math.nan
        if math.isfinite(hc) and math.isfinite(hs) and (hc * hc + hs * hs) > 0.25:
            hod = (math.atan2(hs, hc) % (2.0 * math.pi)) * (24.0 / (2.0 * math.pi))
        dc = baseline._value(obs, fields.get("dow_cos_000"))
        ds = baseline._value(obs, fields.get("dow_sin_000"))
        dow = None
        if math.isfinite(dc) and math.isfinite(ds) and (dc * dc + ds * ds) > 0.25:
            dow = int(round((math.atan2(ds, dc) % (2.0 * math.pi)) * (7.0 / (2.0 * math.pi)))) % 7
        return hod, dow

    # Approximate weekday prior and the simulator's per-person arrival
    # probability per five minutes in a six-hour arrival window.
    HOLIDAY_PRIOR = 0.04
    # Optional A/B trial. Early perimeter heating regressed on some cold holidays.
    floor_plan_recovery = False
    # Always learn from valid maps. Switching control on also propagates
    # exchange through the MPC. Independent of the earlier recovery trial.
    geometry_control = False
    # Disable for a paired comparison against the earlier V67 policy.
    prevent_emergencies = True
    # Experiment D can use wall forecasts independently of geometry_control.
    dynamic_setback = True
    HOLIDAY_THRESHOLD = 0.99
    ARRIVAL_CHANCE = 1.0 / 36.0

    def _closure_hours(self, baseline, dow, hod, now, soon, people, rooms):
        """Infer empty weekdays from consecutive observations starting at opening."""
        # Outside of service, only override for arrivals during a closure.
        # Ordinary closing time may still report the last occupied interval.
        self._unscheduled_arrival = (
            not now and math.isfinite(people) and people > 0
            and (self.holiday_mode or dow in (5, 6) or self._unscheduled_arrival)
        )
        self.holiday_probability = 0.0
        self.holiday_mode = False
        if (people != 0 or dow is None or not math.isfinite(hod)
                or not 0 <= baseline.morning < baseline.evening <= 24):
            self._last_empty = self._holiday_day = None
            return None

        # Round the cyclic clock to the simulator grid. At opening no
        # complete arrival interval has been observed yet.
        tick = round(hod * 12) % 288
        hour = tick / 12
        elapsed = tick - round(baseline.morning * 12)
        if self._holiday_day is not None and dow != self._holiday_day:
            # Retain the recovery deadline across midnight until opening.
            if dow != (self._holiday_day + 1) % 7 or elapsed >= 0:
                self._holiday_day = None

        consecutive = elapsed == 0 or self._last_empty == (dow, elapsed - 1)
        if dow < 5 and now and 0 <= elapsed <= 6 * 12 and consecutive:
            self._last_empty = (dow, elapsed)
            # The observed peak is a lower bound on capacity. Before
            # learning it, assume just one potential arrival per room.
            capacity = max(rooms, self.peak_people)
            no_arrivals = (1.0 - self.ARRIVAL_CHANCE) ** (capacity * elapsed)
            prior = self.HOLIDAY_PRIOR
            self.holiday_probability = prior / (prior + (1 - prior) * no_arrivals)
            if self.holiday_probability >= self.HOLIDAY_THRESHOLD:
                self._holiday_day = dow
        else:
            self._last_empty = None

        if self._holiday_day == dow:
            self.holiday_mode = True
            self.holiday_probability = max(self.holiday_probability, self.HOLIDAY_THRESHOLD)
            return (72 if dow == 4 else 24) + baseline.morning - hour

        if now:
            return None
        if dow == 4 and hour >= baseline.evening:
            days = 3
        elif dow in (5, 6):
            days = 7 - dow
        elif (dow == 0 or self._holiday_day is not None) and hour < baseline.morning:
            days = 0
        else:
            return None
        hours = days * 24 + baseline.morning - hour
        # Never force preconditioning over the live one-hour schedule.
        return hours if (hours <= 1.0) == soon else None

    def _inferred_room_cap(self):
        if not self.adaptive_occ or self.total_zones <= 0:
            return 2
        if self.tail_safe and not self.observed_full_morning:
            # Wait for at least one full morning before ever trusting room_cap=1.
            if self.total_zones + 0.5 < self.peak_people <= 2.0 * self.total_zones + 0.5:
                return 2
            if 2.0 * self.total_zones + 0.5 < self.peak_people <= 3.0 * self.total_zones + 0.5:
                return 3
            return 2
        if 0.65 * self.total_zones <= self.peak_people <= self.total_zones + 0.5:
            return 1
        if self.total_zones + 0.5 < self.peak_people <= 2.0 * self.total_zones + 0.5:
            return 2
        if 2.0 * self.total_zones + 0.5 < self.peak_people <= 3.0 * self.total_zones + 0.5:
            return 3
        return 2

    def _ahu_index(self, unit):
        for i, u in enumerate(self.baseline.ahus):
            if u is unit:
                return i
        return 0

    def _effective_occ_rooms(self):
        n_z = float(self.total_zones)
        cap = float(self._inferred_room_cap())
        if not self.ctx_now:
            return min(n_z, max(4.0, 0.5 * n_z))
        if math.isfinite(self.ctx_people) and self.ctx_people > 0.0:
            return float(np.clip(self.ctx_people / max(1.0, 0.9 * cap), 1.0, n_z))
        return max(1.0, 0.5 * n_z)

    def _update_boiler_mode(self, measured_tank):
        if (
            self.last_tank_cmd is not None
            and math.isfinite(self.previous_tank)
            and math.isfinite(measured_tank)
            and 310.0 <= self.previous_tank <= 350.0
            and 310.0 <= measured_tank <= 350.0
        ):
            cmd = self.last_tank_cmd
            if cmd <= self.previous_tank - 3.0:
                drop = self.previous_tank - measured_tank
                if measured_tank <= cmd + 0.5 and drop >= 2.0:
                    self.instant_boiler = True
                elif drop <= 1.0:
                    self.instant_boiler = False
            elif cmd >= self.previous_tank + 5.0:
                rise = measured_tank - self.previous_tank
                if measured_tank >= cmd - 0.5 and rise >= 4.0:
                    self.instant_boiler = True
                elif rise <= 3.2:
                    self.instant_boiler = False

    @staticmethod
    def _normalized_flow(continuous, valve_indices, pressure_index):
        scale = np.sqrt(np.clip((float(continuous[pressure_index]) + 1.0) / 2.0, 0.0, 1.0))
        return scale * np.clip((np.asarray(continuous[valve_indices], dtype=float) + 1.0) / 2.0, 0.0, 1.0)

    def reconcile_pending_heat(self, baseline, measured):
        if not self.heat_feedback or self.baseline is not baseline or self.response is None:
            return
        valves = self.previous_valves
        self.previous_valves = None
        if valves is None or not np.any(valves):
            return
        if not (310.0 <= self.previous_tank < 349.5 and 310.0 <= measured < 349.5):
            return
        intercept, air = self.response.pending
        reduction = np.minimum(0.65, self.WATER * valves * (350.0 - self.previous_tank))
        self.response.pending = (intercept - reduction, air)

    def _elec_gas_weights(self, hours_int, weekday):
        if self.tou_enabled and hours_int is not None:
            prices = (self.WEEKDAY_PRICE if weekday else self.WEEKEND_PRICE)[hours_int] / 100.0
            carbon = self.GRID_CARBON[hours_int] / 1000.0
        else:
            n = len(hours_int) if hours_int is not None else 1
            prices = np.full(n, 0.18, dtype=float)
            carbon = np.full(n, 0.096, dtype=float)
        pg = self.GAS_PRICE_USD_KWH
        cg = self.GAS_CARBON_KG_KWH
        k = float(self.num_ahus)
        d_cost = k * (80.0 * prices + 205.0 * pg)
        d_carb = k * (80.0 * carbon + 205.0 * cg)
        w_elec = 0.2 * prices / d_cost + 0.2 * carbon / d_carb
        w_gas = 0.2 * pg / d_cost + 0.2 * cg / d_carb
        if self.adaptive_hvac and self.hvac_id is not None and self.hvac_id.is_ashp:
            out_min = float(min(self.ctx_outdoor)) if self.ctx_outdoor else 280.0
            w_gas = w_elec / self.hvac_id.ashp_cop(out_min)
        return w_elec, w_gas

    def _step_weights(self, horizon, now, soon):
        h_idx = np.arange(horizon + 1, dtype=float)
        if self.tou_enabled and math.isfinite(self.ctx_hod):
            hours = ((self.ctx_hod + h_idx / 12.0) % 24.0).astype(int)
            w_elec, w_gas = self._elec_gas_weights(hours, self.ctx_weekday)
            fwd_hours = ((self.ctx_hod + np.array([1.0, 1.5, 2.0])) % 24.0).astype(int)
            fw_e, fw_g = self._elec_gas_weights(fwd_hours, self.ctx_weekday)
            term_elec = float(0.5 * w_elec[horizon] + 0.5 * fw_e.mean())
            term_gas = float(0.5 * w_gas[horizon] + 0.5 * fw_g.mean())
        else:
            w_elec, w_gas = self._elec_gas_weights(None, True)
            w_elec = np.full(horizon + 1, float(w_elec[0]), dtype=float)
            w_gas = np.full(horizon + 1, float(w_gas[0]), dtype=float)
            term_elec = float(w_elec[horizon])
            term_gas = float(w_gas[horizon])

        occ = np.ones(horizon + 1, dtype=bool)
        term_scale = 1.0
        if not now:
            if soon:
                rem_pre = max(0, 12 - self.pre_steps - 1)
                if rem_pre > 0:
                    occ[:min(rem_pre, horizon + 1)] = False
            else:
                occ[:] = False
                term_scale = 0.0
        elif not soon:
            rem_occ = max(0, 12 - self.end_steps)
            if math.isfinite(self.ctx_hod):
                eve = float(getattr(self.baseline, "building_meta_data", {}).get("evening_start_hour", 19.0))
                rem_hod = int(round((eve - self.ctx_hod) * 12.0))
                if 0 <= rem_hod <= 14:
                    rem_occ = rem_hod
            active_steps = max(0, rem_occ - 1)
            if active_steps <= horizon:
                occ[active_steps:] = False
                term_scale = 0.0
            else:
                term_scale = min(1.0, (active_steps - horizon) / 6.0)
        return w_elec, w_gas, occ, term_elec, term_gas, term_scale

    def _recovery_limits(self, baseline, low, high, hours):
        """Estimate feasible room deviations in K before the opening deadline."""
        response = self.response
        forecast = response.wall_forecast
        if forecast is None:
            forecast = response.material_forecast
        current, idle = forecast
        # The pending command is already in current. Allow a step for the
        # pre-opening action that can incur discomfort in the simulator.
        steps = max(1, round(hours * 12) - 1)
        tank = self.hvac_id.estimate_next_tank(self.ctx_tank, self.instant_boiler)
        recirc = min(0.70, self.hvac_id.max_recirc)
        cold = np.empty_like(current, dtype=float)
        warm = np.empty_like(current, dtype=float)
        for index, unit in enumerate(baseline.ahus):
            sl = self.slices[id(unit)]
            temp = current[sl]
            gain = response.gain[sl]
            # Share normal flow across all rooms on this unit. Increasing flow
            # beyond coil saturation can reduce net heat in cold weather.
            share = self.hvac_id.get_ahu_max_flow(index) * self.AIR_RHO_CP / len(temp)
            air = min(self.AIR * 1.5, share)
            outside = self.ctx_outdoor[index]
            mixed = recirc * float(temp @ self.areas[id(unit)]) + (1.0 - recirc) * outside
            supply = min(305.0, mixed)
            coil = self.WATER * max(0.0, tank - supply)
            heating_air = min(air, coil / max(1.0, self.DISCHARGE - supply))
            drift = idle[sl] - temp
            # Evaluate the available power at the comfort boundary, where
            # the supply-to-room temperature difference has narrowed.
            heat_gap = self.DISCHARGE - np.maximum(temp, low)
            cool_gap = np.minimum(temp, high) - min(285.0, mixed)
            heat_rate = (gain * heating_air * heat_gap + drift) / (1.0 + gain * heating_air)
            cool_rate = (gain * air * cool_gap - drift) / (1.0 + gain * air)
            cold[sl] = np.maximum(0., 0.80 * steps * heat_rate)
            warm[sl] = np.maximum(0., 0.80 * steps * cool_rate)
        # Before the regular recovery hour, pace each correction at the
        # average rate needed to reach the comfort boundary by opening.
        fraction = 1.0 - 1.0 / steps
        cold = np.maximum(cold, (low - current) * fraction)
        warm = np.maximum(warm, (current - high) * fraction)
        return cold, warm

    def _night_setback_band(self, baseline, low, high):
        """Apply legacy outer limits and an optional per-room recovery bound."""
        n_z = len(self.response.gain)
        if not self.tail_safe:
            return np.full(n_z, low - 18.0, dtype=float), np.full(n_z, high + 20.0, dtype=float)
        gain = self.response.gain
        air_rec = self.AIR * 1.50
        min_out = float(min(self.ctx_outdoor)) if self.ctx_outdoor else 285.0
        mixed = 0.70 * low + 0.30 * min_out
        tank_est = 350.0 if self.instant_boiler is True else (
            self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 345.0
        )
        q_heat = np.minimum(
            air_rec * max(1.0, self.DISCHARGE - low),
            self.WATER * max(5.0, tank_est - mixed),
        )
        rate_heat = 0.80 * gain * q_heat / (1.0 + gain * air_rec)
        max_cold_drop = np.clip(11.0 * rate_heat, 14.0, 18.0)

        q_cool = air_rec * max(1.0, high - 285.0)
        rate_cool = 0.80 * gain * q_cool / (1.0 + gain * air_rec)
        max_warm_rise = np.clip(11.0 * rate_cool, 14.0, 20.0)
        hours = self.hours_until_next_occupancy
        if hours is not None and hours > 1.0:
            # Keep V53's outer limits and the same final recovery target.
            # Optionally start tightening the cold limit up to one hour earlier
            # for rooms with above-average exterior wall per unit floor area.
            slack = min(1.0, (hours - 1.0) / 2.0)
            heat_slack = slack
            if (self.floor_plan_recovery and self.wall_exposure is not None
                    and self.wall_exposure.any() and hours < 4.0):
                exposure = self.wall_exposure / self.wall_exposure.mean()
                lead = np.clip(exposure - 1.0, 0.0, 1.0)
                heat_slack = np.minimum(1.0, (hours - 1.0) / (2.0 + lead))
            max_cold_drop = np.minimum(max_cold_drop, 14.0 + 4.0 * heat_slack)
            max_warm_rise = np.minimum(max_warm_rise, 14.0 + 6.0 * slack)
        if hours is None:
            hours = self.weekday_recovery_hours
        if (self.dynamic_setback and not self.ctx_now and not self.ctx_soon
                and self.ctx_people == 0 and hours is not None and 1.0 < hours <= 3.0):
            cold, warm = self._recovery_limits(baseline, low, high, hours)
            # A missing estimate leaves that room's previous limit intact.
            max_cold_drop = np.fmin(max_cold_drop, cold)
            max_warm_rise = np.fmin(max_warm_rise, warm)
        return low - max_cold_drop, high + max_warm_rise

    def targets(self, baseline, now, soon, people):
        if not self.adaptive_occ:
            bands = super().targets(baseline, now, soon, people)
            self.end_steps = self.end_steps + 1 if (now and not soon) else 0
            self.ctx_now = bool(now)
            self.ctx_soon = bool(soon)
            self.ctx_empty = bool(
                people == 0 and ((self.day_steps > 6 and not self.arrived) or self.day_steps > 84)
            )
            self.ctx_eod_off = False
            self.ctx_people = float(people) if math.isfinite(people) else math.nan
            return bands

        low, high = baseline.comfort
        n_z = len(self.response.gain)
        self.day_steps = self.day_steps + 1 if now else 0
        self.pre_steps = self.pre_steps + 1 if soon and not now else 0
        self.arrived = now and (self.arrived or (math.isfinite(people) and people > 0))
        if now and soon:
            self.saw_soon_today = True
        elif not now:
            self.saw_soon_today = False
        self.end_steps = self.end_steps + 1 if (now and not soon and self.saw_soon_today) else 0
        if now and math.isfinite(people) and people > self.peak_people:
            self.peak_people = float(people)
        if now and self.day_steps >= 72 and self.arrived:
            self.observed_full_morning = True

        n_ref = max(float(n_z), self.peak_people)
        min_cut = 4 if self.tail_safe else 3
        cutoff = int(np.clip(math.ceil(math.log(0.002) / (n_ref * math.log(35.0 / 36.0))), min_cut, 8))
        empty = (
            math.isfinite(people)
            and people == 0
            and ((self.day_steps > cutoff and not self.arrived) or self.day_steps > 84)
        )

        # Clock-verified EOD shutoff: protects against non-standard `soon` lookahead windows.
        eve = float(getattr(baseline, "building_meta_data", {}).get("evening_start_hour", 19.0))
        near_eve = (not self.tail_safe) or (not math.isfinite(self.ctx_hod)) or (0.0 <= (eve - self.ctx_hod) <= 0.12)
        # V75: isolate legacy EOD behavior for matched experiments. Keep the
        # positive/unknown-headcount veto by default until the tradeoff is
        # actually evaluated; the old rule can switch off an occupied building.
        eod_off = v75_eod_off(self.end_steps, near_eve, people)

        # V72: direct calibrated learned prediction at the actual room-vacancy call
        # site. No native departure count, fixed daily 84-tick gate or native mask.
        vacant = self._v72_predict_vacant(baseline, now, soon, people, empty, eod_off, n_z)

        self.ctx_now = bool(now)
        self.ctx_soon = bool(soon)
        self.ctx_empty = bool(empty)
        self.ctx_eod_off = eod_off
        self.ctx_people = float(people) if math.isfinite(people) else math.nan

        if now and not empty and not eod_off:
            margin = min(0.10, (high - low) / 2.0)
            if self.adaptive_materials:
                margin = np.minimum(margin, self.base_margin + self.sigma_mult * self.response.sigma)
            if self.holiday_probability > 0.5 and not self.arrived:
                # Gradually relax towards V53's bounded late-arrival standby.
                weight = (self.holiday_probability - 0.5) / (self.HOLIDAY_THRESHOLD - 0.5)
                margin = (1.0 - weight) * margin - weight * self.empty_day_widen_k
            widen = self.vacant_widen_k if self.tail_safe else 4.0
            return np.where(vacant, low - widen, low + margin), np.where(vacant, high + widen, high - margin)
        if now and empty and self.tail_safe and not eod_off and (not self.arrived) and self.day_steps <= 18:
            # Bounded standby during the 06:00-07:30 arrival window on empty workdays: keeps any
            # delayed arrival strictly inside the 5 K cliff without wasting gas on US holidays.
            ew = self.empty_day_widen_k
            return np.full(n_z, low - ew, dtype=float), np.full(n_z, high + ew, dtype=float)
        if (not self.adaptive_recovery) and self.pre_steps >= 9:
            margin = min(0.10, (high - low) / 2.0)
            return np.full(n_z, low + margin, dtype=float), np.full(n_z, high - margin, dtype=float)
        return self._night_setback_band(baseline, low, high)

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        """Per-AHU glide-path recovery using learned gain+memory + zero-chiller morning flush."""
        real_low, real_high = baseline.comfort
        half = (real_high - real_low) / 2.0
        sig = self.response.sigma[sl]
        margin = np.clip(self.base_margin + self.sigma_mult * sig, min(0.02, half), min(0.10, half))
        goal_low = real_low + margin
        goal_high = real_high - margin
        steps_left = max(1, 13 - self.pre_steps)
        if self.deep_weekend_setback and self.hours_until_next_occupancy is not None:
            # The action immediately before opening can already be scored as occupied.
            steps_left = max(1, round(12 * self.hours_until_next_occupancy) - 1)
        gain = self.response.gain[sl]
        mem = self.response.memory[sl]
        drift = idle - current

        # Morning zero-chiller free-economizer thermal-mass flush (COP ~25-30)
        # Skip when tail_safe and any zone is already >1.5 K overheated (needs active chiller).
        if (
            self.econ_flush
            and 6 <= self.pre_steps <= 11
            and outside < float(current.mean()) - 2.0
            and outside < real_high - 2.5
            and float(current.min()) > real_low + 0.9
            and float(current.max()) > real_low + 1.6
            and (not self.tail_safe or float(current.max()) <= real_high + 1.5)
        ):
            return np.full_like(current, real_low + 0.5), np.full_like(current, real_low + 0.9), True

        proj_steps = max(0, steps_left - 1)
        decay_sum = np.where(
            mem < 0.99,
            (1.0 - np.power(mem, proj_steps)) / np.maximum(0.05, 1.0 - mem),
            float(proj_steps),
        )
        proj_idle = idle + drift * decay_sum * 0.5
        deficit = np.maximum(0.0, goal_low - np.minimum(idle, proj_idle))
        excess = np.maximum(0.0, np.maximum(idle, proj_idle) - goal_high)
        if float(deficit.max()) <= 0.0 and float(excess.max()) <= 0.0:
            return None

        air_ref = self.AIR * 1.10
        mixed = 0.70 * float(current.mean()) + 0.30 * outside
        if self.adaptive_hvac and self.hvac_id is not None:
            tank_est = self.hvac_id.estimate_next_tank(self.ctx_tank, self.instant_boiler)
        else:
            tank_est = 350.0 if self.instant_boiler is True else (
                self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 350.0
            )
        # Account for actual VAV reheat coil ceiling: net heat = min(air*(DISCHARGE-T), WATER*(tank-mix)+air*(mix-T)).
        opt_air = self.WATER * max(5.0, tank_est - mixed) / max(1.0, self.DISCHARGE - mixed)
        eff_air = min(air_ref, max(self.AIR * 0.70, opt_air))
        q_heat = np.minimum(
            eff_air * np.maximum(1.0, self.DISCHARGE - current),
            self.WATER * max(5.0, tank_est - mixed) + eff_air * (mixed - current),
        )
        rate_heat = 0.55 * gain * np.maximum(0.5, q_heat) / (1.0 + gain * eff_air)
        net_heat = np.maximum(0.25, rate_heat - np.maximum(0.0, -drift))

        q_cool = air_ref * np.maximum(1.0, current - 285.0)
        rate_cool = 0.55 * gain * q_cool / (1.0 + gain * air_ref)
        net_cool = np.maximum(0.25, rate_cool - np.maximum(0.0, drift))

        steps_needed = int(max(float(np.ceil(deficit / net_heat).max()), float(np.ceil(excess / net_cool).max())))
        # A cold start can be scored one step before scheduled opening.
        # Also apply the one-step lead for moderate cold risk, without
        # double-counting the existing deep-setback adjustment.
        if (self.prevent_emergencies and self.hours_until_next_occupancy is not None
                and not self.deep_weekend_setback and outside < real_low and deficit.max() > 2.0):
            steps_left = max(1, steps_left - 1)
        if steps_needed <= 0:
            return None
        extra_buf = 2 if (self.tail_safe and steps_needed >= 4) else (1 if steps_needed >= 2 else 0)
        trigger = steps_needed + extra_buf
        if steps_left > trigger:
            return None

        if steps_left <= 1:
            return goal_low, goal_high, False

        frac = 1.0 / float(steps_left)
        step_low = np.where(idle >= goal_low, goal_low, np.minimum(goal_low, current + np.maximum(0.0, goal_low - current) * frac))
        step_high = np.where(idle <= goal_high, goal_high, np.maximum(goal_high, current - np.maximum(0.0, current - goal_high) * frac))
        return step_low, step_high, False

    def _emergency_risk(self, current, idle, active, low, high, in_service):
        """Keep current violations separate from forecasts conditional on HVAC off."""
        vacant = ~active
        current_risk = (
            high - low <= 0.4
            or np.any(current[active] < low - 2.0)
            or np.any(current[active] > high + (1.5 if in_service else 2.0))
            or (in_service and (np.any(current[vacant] < low - self.vacant_limit)
                                or np.any(current[vacant] > high + self.vacant_limit)))
        )
        forecast_risk = in_service and (
            np.any(idle[active] > high + 1.8)
            or np.any(idle[vacant] < low - self.vacant_limit)
            or np.any(idle[vacant] > high + self.vacant_limit)
        )
        return bool(current_risk), bool(forecast_risk)

    def _dispatch_emergency(
        self, unit, outside, current, idle, demand, lower, low, high, active, returning, continuous, discrete
    ):
        """Thermodynamically optimal tail-safe emergency dispatch.

        Crucial VAV coil physics:
        - In COOLING (supply < zone, chiller at AHU), cooling power grows monotonically with airflow,
          so escalating fan pressure up to 2,000 Pa (flow=3.162, bounded by AHU volumetric cap)
          delivers up to 2x stronger emergency cooling.
        - In HEATING (cold supply < zone, reheat coil at VAV), water heat is capped at
          Q_w_max = WATER * (T_tank - T_supply). Increasing airflow PAST C_a* = Q_w_max / (DISCHARGE - T_supply)
          saturates the reheat coil and actively COOLS the zone with cold supply air!
          Therefore heating flow MUST be capped at C_a* / AIR (and <= 1.60), NEVER escalated to 2,000 Pa.
        """
        real_low, real_high = self.baseline.comfort
        if np.any(active):
            c_act = current[active]
            i_act = idle[active]
            worst_cold = float(np.maximum(0.0, np.maximum(real_low - c_act, real_low - i_act)).max())
            worst_hot = float(np.maximum(0.0, np.maximum(c_act - real_high, i_act - real_high)).max())
        else:
            worst_cold = float(np.maximum(0.0, low - idle).max())
            worst_hot = float(np.maximum(0.0, idle - high).max())

        recirc, setpoint = 0.70, 305.0
        has_cool = bool(demand.min() < -0.04 or worst_hot > 0.5)
        has_heat = bool(demand.max() >= 0.15 or worst_cold > 0.5)
        if has_cool:
            if not has_heat:
                setpoint = 285.0
                if outside < returning - 1.0:
                    recirc = float(np.clip((setpoint - outside) / (returning - outside), 0.0, 0.70))
            else:
                # Mixed load with overheating zone: NEVER blow warm 305 K air into an overheating room!
                mixed_70 = 0.70 * returning + 0.30 * outside
                if worst_hot > 0.5 or mixed_70 >= real_high - 0.5:
                    setpoint = 285.0 if worst_hot > 1.5 else 289.0
                    if outside < returning - 1.0:
                        recirc = float(np.clip((setpoint - outside) / (returning - outside), 0.0, 0.70))

        limits = self._running_limits()
        if limits is not None:
            recirc = min(recirc, limits.max_recirc)
        supply = min(setpoint, recirc * returning + (1.0 - recirc) * outside)
        # Coil-saturation-safe heating flow cap using actual boiler water temp (if lagged).
        tank_eff = 350.0 if self.instant_boiler is True else (
            self.ctx_tank if (310.0 <= self.ctx_tank <= 350.0) else 350.0
        )
        c_a_opt = self.WATER * max(1.0, tank_eff - supply) / max(1.0, self.DISCHARGE - supply)
        heat_flow_cap = float(np.clip(c_a_opt / self.AIR, 0.75, 1.60))
        # Cooling-only airflow escalation up to 2,000 Pa (3.162) when overheating > 1.5 K.
        cool_flow_cap = float(np.clip(1.60 + 0.781 * max(0.0, worst_hot - 1.5), 1.60, self.MAX_EMERGENCY_FLOW))

        heating = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
        cool_denom = np.minimum(current, high) - supply
        cooling = np.where(
            (demand < 0.0) & (cool_denom > 0.5),
            np.maximum(0.0, -demand) / np.maximum(0.5, cool_denom),
            0.0,
        )
        heat_flow = np.minimum(heat_flow_cap, heating / self.AIR)
        cool_flow = np.minimum(cool_flow_cap, cooling / self.AIR)
        flow = np.maximum(heat_flow, cool_flow)
        peak = max(limits.min_peak if limits else 1.0, float(flow.max()))
        damper = np.clip(flow / peak, limits.min_damper if limits else 0.10, 1.0)
        air = self.AIR * peak * damper

        # Account for AHU volumetric ceiling in predicted air conductance (auto-identified online).
        vol_flow = float(np.sum(air)) / self.AIR_RHO_CP
        em_cap = self.EMERGENCY_MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None:
            em_cap = self.hvac_id.get_ahu_max_flow(self._ahu_index(unit), emergency=True)
        air_eff = air * (em_cap / vol_flow) if vol_flow > em_cap else air

        reheat = np.clip(lower - air_eff * (supply - low), 0.0, air_eff * np.maximum(0.0, self.DISCHARGE - supply))
        cap = self.WATER * max(1.0, 350.0 - supply)
        valve = np.minimum(1.0, reheat / cap)

        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
        continuous[unit["supply"]] = float(np.clip((setpoint - 295.0) / 10.0, -1.0, 1.0))
        continuous[unit["recirc"]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        self.decisions["emergency_tail_safe"] = self.decisions.get("emergency_tail_safe", 0) + 1
        return air_eff, air_eff * supply + valve * cap, valve

    @staticmethod
    def _advance(x, free, gain, mem, air, intercept):
        temp = (free + gain * intercept) / (1.0 + gain * air)
        return temp, free + mem * (temp - x)

    def _economizer_candidates(self, outside, returning, demand, lower, low, high):
        """Match supply temperature to the cooling bottleneck at minimum fan pressure."""
        equipment = self.hvac_id
        floor = equipment.min_damper if equipment is not None else 0.10
        pressure = equipment.min_pressure_pa if equipment is not None else 200.0
        rec_limit = equipment.max_recirc if equipment is not None else 0.70
        peak = math.sqrt(pressure / 200.0)
        air_max = self.AIR * peak

        # Invert _advance at T_next = high. The warmest common supply that
        # can satisfy every cooling zone is set by the most constrained zone.
        cooling = demand < 0.0
        limit = float(np.min(high[cooling] + demand[cooling] / air_max))
        if outside < returning - 0.5:
            recirc = float(np.clip((limit - outside) / (returning - outside), 0.0, rec_limit))
        else:
            recirc = rec_limit
        mixed = recirc * returning + (1.0 - recirc) * outside
        # Leave the chiller off whenever outdoor air alone suffices.
        sat = 305.0 if mixed <= limit + 1e-8 else float(np.clip(limit, 285.0, 305.0))
        supply = min(mixed, sat)
        if supply >= float(np.min(high[cooling])):
            return

        # Minimum air for each room. Heating and neutral rooms may need
        # reheat even at the damper floor when the common supply is cold.
        cold_air = np.maximum(0.0, -demand) / np.maximum(1e-6, high - supply)
        warm_air = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - low)
        damper = np.clip(np.maximum(cold_air, warm_air) / air_max, floor, 1.0)
        air = air_max * damper
        reheat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        valve = np.minimum(1.0, reheat / (self.WATER * (350.0 - supply)))
        yield sat, recirc, peak, damper, air, valve

    def _build_candidates(
        self, outside, returning, current, idle, gain, low, high, real_low, real_high, demand, lower, vacant
    ):
        n_z = len(current)
        active = ~vacant
        p10_runs = float(np.max(np.abs(demand))) >= 0.06

        # Candidate 0: Exact P10 baseline action
        recirc0, sat0 = 0.70, 305.0
        if demand.min() < -0.04 and demand.max() < 0.15:
            sat0 = 285.0
            if outside < returning - 1.0:
                recirc0 = float(np.clip((sat0 - outside) / (returning - outside), 0.0, 0.70))
        if p10_runs:
            sup0 = min(sat0, recirc0 * returning + (1.0 - recirc0) * outside)
            heat0 = np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low))
            cool0 = np.maximum(0.0, -demand) / np.maximum(1.0, np.minimum(current, high) - sup0)
            flow0 = np.minimum(1.60, np.maximum(heat0, cool0) / self.AIR)
            peak0 = max(1.0, float(flow0.max()))
            damp0 = np.maximum(0.10, flow0 / peak0)
            air0 = self.AIR * peak0 * damp0
            reh0 = np.clip(lower - air0 * (sup0 - low), 0.0, air0 * (self.DISCHARGE - sup0))
            valve0 = np.minimum(1.0, reh0 / (self.WATER * (350.0 - sup0)))
        else:
            peak0 = 1.0
            damp0 = np.full(n_z, 0.10, dtype=float)
            air0 = np.zeros(n_z, dtype=float)
            valve0 = np.zeros(n_z, dtype=float)

        runs = [p10_runs]
        sats = [sat0]
        recircs = [recirc0]
        peaks = [peak0]
        dampers = [damp0]
        airs = [air0]
        valves = [valve0]
        labels = ["p10"]

        # Candidate 1: AHU OFF (Coast)
        if self.coast_enabled and p10_runs:
            zero = np.zeros(n_z, dtype=float)
            runs.append(False)
            sats.append(305.0)
            recircs.append(0.70)
            peaks.append(1.0)
            dampers.append(np.full(n_z, 0.10, dtype=float))
            airs.append(zero)
            valves.append(zero)
            labels.append("coast_off")

        has_cool = bool(demand.min() < -0.02)
        has_heat = bool(demand.max() > 0.02)

        # Candidate 2 (+ peak=1 trim): Edge-of-band trim
        if p10_runs:
            e_lo = np.where(vacant, low, real_low + 0.02)
            e_hi = np.where(vacant, high, real_high - 0.02)
            e_low = (e_lo - idle) / gain
            e_upp = (e_hi - idle) / gain
            e_dem = np.clip(0.0, e_low, e_upp)
            if float(np.max(np.abs(e_dem))) >= 0.02:
                sup_e = min(sat0, recirc0 * returning + (1.0 - recirc0) * outside)
                hf = np.maximum(0.0, e_dem) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, e_lo))
                cf = np.where(
                    (e_dem < 0.0) & (e_hi - sup_e > 0.5),
                    np.maximum(0.0, idle - e_hi) / np.maximum(1e-6, gain * np.maximum(0.5, e_hi - sup_e)),
                    0.0,
                )
                fl = np.minimum(1.60, np.maximum(hf, cf) / self.AIR)
                pk = max(1.0, float(fl.max()))
                for cap_pk, lbl in ((pk, "edge_trim"), *(([(1.0, "edge_peak1")] if pk > 1.03 else []))):
                    dm = np.clip(fl / cap_pk, 0.10, 1.0)
                    ar = self.AIR * cap_pk * dm
                    rh = np.clip(e_low - ar * (sup_e - e_lo), 0.0, ar * (self.DISCHARGE - sup_e))
                    vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_e)))
                    runs.append(True)
                    sats.append(sat0)
                    recircs.append(recirc0)
                    peaks.append(cap_pk)
                    dampers.append(dm)
                    airs.append(ar)
                    valves.append(vl)
                    labels.append(lbl)

        # Candidate 3: Zero-chiller free economizer (SAT=305 K, recirc < 0.70)
        if self.sat_search and has_cool and (not has_heat) and outside < returning - 0.65 and outside < real_high - 1.5:
            r_mid = float(np.clip((289.0 - outside) / max(0.5, returning - outside), 0.0, 0.70))
            for rec_f in (0.0, r_mid):
                sup_f = min(305.0, rec_f * returning + (1.0 - rec_f) * outside)
                tgt_hi = np.where(vacant, high, real_high - 0.04)
                cool_denom = tgt_hi - sup_f
                cf = np.where(
                    (demand < 0.0) & (cool_denom > 0.5),
                    np.maximum(0.0, idle - tgt_hi) / np.maximum(1e-6, gain * np.maximum(0.5, cool_denom)),
                    0.0,
                )
                fl = np.minimum(1.60, cf / self.AIR)
                pk = max(1.0, float(fl.max()))
                dm = np.maximum(0.10, fl / pk)
                ar = self.AIR * pk * dm
                rh = np.clip(lower - ar * (sup_f - low), 0.0, ar * (self.DISCHARGE - sup_f))
                vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_f)))
                runs.append(True)
                sats.append(305.0)
                recircs.append(rec_f)
                peaks.append(pk)
                dampers.append(dm)
                airs.append(ar)
                valves.append(vl)
                labels.append(f"free_econ_{rec_f:.2f}")

        # Candidates 4..k: Warmer cooling & mixed-load SAT search
        if self.sat_search and has_cool:
            raw_sats = self.SAT_CANDIDATES if not has_heat else (285.0, *self.SAT_CANDIDATES)
            sat_arr = np.array([s for s in raw_sats if not (p10_runs and abs(s - sat0) < 0.2)], dtype=float)
            if len(sat_arr):
                if (not has_heat) and outside < returning - 0.5:
                    rec_arr = np.where(
                        sat_arr <= 304.0,
                        np.clip((sat_arr - outside) / max(0.5, returning - outside), 0.0, 0.70),
                        0.70,
                    )
                else:
                    rec_arr = np.full_like(sat_arr, 0.70)
                mix_arr = rec_arr * returning + (1.0 - rec_arr) * outside
                sup_arr = np.minimum(sat_arr, mix_arr)[:, None]
                tgt_hi = np.where(vacant, high, real_high - 0.05)
                heat_f = (np.maximum(0.0, demand) / np.maximum(1.0, self.DISCHARGE - np.maximum(current, low)))[None, :]
                cool_denom = tgt_hi[None, :] - sup_arr
                cool_f = np.where(
                    (demand[None, :] < 0.0) & (cool_denom > 0.5),
                    np.maximum(0.0, idle[None, :] - tgt_hi[None, :]) / np.maximum(1e-6, gain[None, :] * np.maximum(0.5, cool_denom)),
                    0.0,
                )
                flow_arr = np.minimum(1.60, np.maximum(heat_f, cool_f) / self.AIR)
                pk_arr = np.maximum(1.0, flow_arr.max(axis=1))
                dmp_arr = np.maximum(0.10, flow_arr / pk_arr[:, None])
                air_arr = self.AIR * pk_arr[:, None] * dmp_arr
                reh_arr = np.clip(lower[None, :] - air_arr * (sup_arr - low[None, :]), 0.0, air_arr * (self.DISCHARGE - sup_arr))
                vlv_arr = np.minimum(1.0, reh_arr / (self.WATER * np.maximum(1.0, 350.0 - sup_arr)))
                for i, s in enumerate(sat_arr):
                    runs.append(True)
                    sats.append(float(s))
                    recircs.append(float(rec_arr[i]))
                    peaks.append(float(pk_arr[i]))
                    dampers.append(dmp_arr[i])
                    airs.append(air_arr[i])
                    valves.append(vlv_arr[i])
                    labels.append(f"sat_{int(s)}")

        # Candidates k+1..m: Drift-synchronized batch heating & hot-weather TOU pre-cooling
        if self.pulse_enabled and self.ctx_now and not self.ctx_empty and not self.ctx_eod_off and np.any(active):
            if has_heat and outside < real_low + 2.0 and self.end_steps < 8:
                sat_p, rec_p = 305.0, 0.70
                sup_p = min(sat_p, rec_p * returning + (1.0 - rec_p) * outside)
                drift = idle - current
                cool_rate = np.where(active & (current < real_low + 0.9), np.maximum(-drift, 0.05), np.maximum(0.0, -drift))
                max_depth = min(1.85, 0.06 * max(6.0, real_low - outside))
                for k_st in self.SYNC_HEAT_STEPS:
                    add_k = np.where(active, np.minimum(max_depth, k_st * cool_rate), 0.0)
                    target = np.where(active, np.minimum(real_high - 0.30, real_low + 0.05 + add_k), low)
                    target_lower = (target - idle) / gain
                    need_kw = np.maximum(0.0, target_lower)
                    dm = np.clip(need_kw / (self.AIR * np.maximum(1.0, self.DISCHARGE - target)), 0.10, 1.0)
                    ar = self.AIR * dm
                    safe_ceil = np.where(active, real_high - 0.30, high)
                    q_ceil = np.maximum(0.0, (safe_ceil - idle) / gain - ar * (sup_p - safe_ceil))
                    rh = np.clip(target_lower - ar * (sup_p - target), 0.0, np.minimum(ar * (self.DISCHARGE - sup_p), q_ceil))
                    vl = np.minimum(1.0, rh / (self.WATER * max(1.0, 350.0 - sup_p)))
                    runs.append(True)
                    sats.append(sat_p)
                    recircs.append(rec_p)
                    peaks.append(1.0)
                    dampers.append(dm)
                    airs.append(ar)
                    valves.append(vl)
                    labels.append(f"sync_heat_{k_st:.1f}")

            pre_noon_hot = (
                self.tou_enabled
                and math.isfinite(self.ctx_hod)
                and 10.75 <= self.ctx_hod < 12.0
                and outside >= 305.5
                and np.any(idle[active] > real_high - 0.55)
            )
            if has_cool or pre_noon_hot:
                depths = np.asarray(self.COOL_PULSES, dtype=float)[:, None]
                pulse_labels = [f"pulse_cool_{d:.2f}" for d in self.COOL_PULSES]
                if self.adaptive_hvac and has_cool:
                    # Do not cool a drifting-down room as deeply as a rapidly
                    # warming neighbor. Align the next cooling call across
                    # rooms, leaving the two uniform pulses in the search.
                    warming = np.maximum(0.0, idle - current)
                    adaptive_depth = np.minimum(1.50, 0.05 + 6.0 * warming)
                    depths = np.vstack((np.broadcast_to(depths, (len(depths), n_z)), adaptive_depth))
                    pulse_labels.append("sync_cool")
                sat_p = 285.0
                rec_p = (
                    float(np.clip((sat_p - outside) / max(0.5, returning - outside), 0.0, 0.70))
                    if (not has_heat and outside < returning - 0.5)
                    else 0.70
                )
                sup_p = min(sat_p, rec_p * returning + (1.0 - rec_p) * outside)
                raw_tgt = np.maximum(real_high - depths, real_low + 0.35)
                target = np.where(active[None, :], raw_tgt, high[None, :])
                cool_denom = np.maximum(0.5, target - sup_p)
                req_air = np.where(
                    idle[None, :] > target,
                    (idle[None, :] - target) / np.maximum(1e-6, gain[None, :] * cool_denom),
                    0.0,
                )
                dmp_arr = np.clip(req_air / self.AIR, 0.10, 1.0)
                air_arr = self.AIR * dmp_arr
                floor_t = np.where(active, real_low + 0.06, low)
                lower_floor = ((floor_t - idle) / gain)[None, :]
                reh_arr = np.clip(lower_floor - air_arr * (sup_p - floor_t[None, :]), 0.0, air_arr * (self.DISCHARGE - sup_p))
                vlv_arr = np.minimum(1.0, reh_arr / (self.WATER * max(1.0, 350.0 - sup_p)))
                for i, label in enumerate(pulse_labels):
                    runs.append(True)
                    sats.append(sat_p)
                    recircs.append(rec_p)
                    peaks.append(1.0)
                    dampers.append(dmp_arr[i])
                    airs.append(air_arr[i])
                    valves.append(vlv_arr[i])
                    labels.append(label)

        if self.adaptive_hvac and self.sat_search and has_cool and self.ctx_now:
            for sat, recirc, peak, damper, air, valve in self._economizer_candidates(
                outside, returning, demand, lower, low, high
            ):
                runs.append(True)
                sats.append(sat)
                recircs.append(recirc)
                peaks.append(peak)
                dampers.append(damper)
                airs.append(air)
                valves.append(valve)
                labels.append("demand_matched")

        return (
            np.array(runs, dtype=bool),
            np.array(sats, dtype=float),
            np.array(recircs, dtype=float),
            np.array(peaks, dtype=float),
            dampers,
            np.vstack(airs),
            np.vstack(valves),
            labels,
        )

    def _rollout_score(
        self,
        run0, sat0, recirc0, peak0, air0, valve0,
        outside,
        weights_area,
        current,
        idle,
        gain,
        mem,
        real_low,
        real_high,
        inner_low,
        inner_high,
        safe_margin,
        vacant,
        w_elec,
        w_gas,
        occ,
        term_elec,
        term_gas,
        term_scale,
        sl,
        forecast_risk,
        experience_delta=None,
    ):
        limits = self._running_limits()
        max_recirc = min(0.70, limits.max_recirc) if limits else 0.70
        min_peak = limits.min_peak if limits else 1.0
        min_damper = limits.min_damper if limits else 0.10
        n_cand = len(run0)
        n_z = len(current)
        n_rows = 2 * n_cand
        ret_off = np.tile(np.array([-0.25, 0.25]), n_cand)
        drift_off = np.tile(np.array([-0.02, 0.02]), n_cand)[:, None]

        run_s = np.repeat(run0, 2)
        sat_s = np.repeat(sat0, 2)
        recirc_s = np.repeat(recirc0, 2)
        peak_s = np.repeat(peak0, 2)
        air_s = np.repeat(air0, 2, axis=0)
        valve_s = np.repeat(valve0, 2, axis=0)

        x = np.broadcast_to(current, (n_rows, n_z)).copy()
        free = np.broadcast_to(idle, (n_rows, n_z)).copy()
        g = gain[None, :]
        m = mem[None, :]
        inv_g = 1.0 / g
        inv_air = 1.0 / self.AIR
        w_a = weights_area
        any_vacant = bool(np.any(vacant))
        occ_mask = (~vacant).astype(float)[None, :] if any_vacant else None

        widen = self.vacant_widen_k if self.tail_safe else 4.0
        safe_lo = np.where(vacant, real_low - widen, real_low + safe_margin)[None, :]
        safe_hi = np.where(vacant, real_high + widen, real_high - safe_margin)[None, :]
        score_lo = np.where(vacant, real_low - widen, real_low)[None, :]
        score_hi = np.where(vacant, real_high + widen, real_high)[None, :]
        in_lo = inner_low[None, :]
        in_hi = inner_high[None, :]

        n_occ_rooms = self._effective_occ_rooms()
        w_comf = self.comfort_risk_mult * 0.6 / (5.0 * n_occ_rooms)
        max_flow_cap = self.MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None and self._cur_ahu_idx is not None:
            max_flow_cap = self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx, emergency=False)
        max_air_kw_k = max_flow_cap * self.AIR_RHO_CP
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

        total_cost = np.zeros(n_rows, dtype=float)
        valid = np.ones(n_rows, dtype=bool)
        first_true_dev = np.zeros(n_rows, dtype=float)

        steps = self.horizon
        # After the final occupied step, when terminal scoring is absent,
        # only scratch temperatures change. Validity, paths and scores do not.
        if steps > 1 and not occ[steps - 1] and not (term_scale > 0. and occ[steps]):
            active_steps = np.flatnonzero(occ[:steps])
            steps = max(1, int(active_steps[-1]) + 1) if active_steps.size else 1
        wall_drift = None
        if steps > 1 and self.response.geometry_control and self.response.wall_forecast is not None:
            walls, ref = self.response.walls, self.response.prev_current
            if type(walls) is WallExchange and ref is not None and 'drift' not in vars(walls):
                wall_drift = walls._v76_bind_rollout_drift(outside, sl, ref)
            else:
                wall_drift = lambda x: walls.drift(x, outside, sl, ref)
        for h in range(steps):
            if h > 0:
                # The first step already includes wall exchange in idle.
                if wall_drift is not None:
                    free = free + wall_drift(x)
                if not occ[h]:
                    x_next = free
                    free_next = free + m * (x_next - x)
                    x, free = x_next, free_next
                    continue
                lower_h = (in_lo - free) * inv_g
                upper_h = (in_hi - free) * inv_g
                dem_h = np.clip(0.0, lower_h, upper_h)
                if self.coast_enabled:
                    can_coast = np.all(free >= safe_lo, axis=1) & np.all(free <= safe_hi, axis=1)
                    run_s = (~can_coast) & (np.max(np.abs(dem_h), axis=1) >= 0.06)
                else:
                    run_s = np.max(np.abs(dem_h), axis=1) >= 0.06

                if not np.any(run_s):
                    x_next = free
                    free_next = free + m * (x_next - x)
                    dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                    if any_vacant:
                        dev_occ = dev * occ_mask
                    else:
                        dev_occ = dev
                    shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                    if self.tail_safe:
                        barrier = self.tail_barrier_weight * (np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2)
                        shortfall = shortfall + barrier
                        if any_vacant:
                            vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                            vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                            shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                    total_cost += w_comf * shortfall.sum(axis=1)
                    x, free = x_next, free_next
                    continue

                ret_h = x @ w_a
                cool_mode = (dem_h.min(axis=1) < -0.04) & (dem_h.max(axis=1) < 0.15)
                sat_s = np.where(cool_mode, 285.0, 305.0)
                econ = cool_mode & (outside < ret_h - 1.0)
                recirc_s = np.where(
                    econ,
                    np.clip((285.0 - outside) / np.maximum(0.5, ret_h - outside), 0.0, max_recirc),
                    max_recirc,
                )
                mix_h = recirc_s * ret_h + (1.0 - recirc_s) * outside
                sup_h = np.minimum(sat_s, mix_h)[:, None]

                heat_f = np.maximum(0.0, dem_h) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, in_lo))
                cool_f = np.maximum(0.0, -dem_h) / np.maximum(1.0, np.minimum(x, in_hi) - sup_h)
                flow_h = np.minimum(1.60, np.maximum(heat_f, cool_f) * inv_air)
                peak_s = np.maximum(min_peak, flow_h.max(axis=1))
                air_s = (self.AIR * peak_s[:, None]) * np.maximum(min_damper, flow_h / peak_s[:, None])
                air_s[~run_s] = 0.0

                reh_h = np.clip(lower_h - air_s * (sup_h - in_lo), 0.0, air_s * (self.DISCHARGE - sup_h))
                valve_s = np.minimum(1.0, reh_h / (self.WATER * np.maximum(1.0, 350.0 - sup_h)))
                valve_s[~run_s] = 0.0

            total_air = air_s.sum(axis=1)
            valid &= total_air <= max_air_kw_k

            ret_actual = (ret_h if h else x @ w_a) + ret_off
            mixed = recirc_s * ret_actual + (1.0 - recirc_s) * outside
            supply = np.minimum(sat_s, mixed)
            supply_col = supply[:, None]

            any_valve = bool(np.any(valve_s > 1e-6))
            if any_valve:
                reheat_kw = np.minimum(
                    valve_s * (self.WATER * np.maximum(0.0, 350.0 - supply_col)),
                    air_s * np.maximum(0.0, self.DISCHARGE - supply_col),
                )
                reheat_kw[~run_s] = 0.0
                intercept = air_s * supply_col + reheat_kw
                gas_kw = reheat_kw.sum(axis=1)
                v_max = valve_s.max(axis=1)
                pump_kw = np.where(
                    v_max > 1e-6,
                    valve_s.sum(axis=1) * pump_coeff * (np.maximum(1e-3, v_max) ** 2),
                    0.0,
                )
            else:
                intercept = air_s * supply_col
                gas_kw = 0.0
                pump_kw = 0.0

            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)
            if h == 0 and experience_delta is not None:
                # The learned residual is a one-step outcome correction, not
                # a permanent heat source or a change to identified physics.
                correction = np.repeat(experience_delta, 2, axis=0)
                x_next = x_next + correction
                free_next = free_next + m * correction

            if h == 0 and forecast_risk:
                # A normal running action must clear the warning under both
                # return-air and drift perturbations, with a cold tank check.
                tank = 350.0 if self.instant_boiler is True else np.minimum(350.0, self.ctx_tank)
                safe_heat = np.minimum(valve_s * self.WATER * np.maximum(0., tank - supply_col),
                                       air_s * np.maximum(0., self.DISCHARGE - supply_col))
                cold = (free + drift_off + g * (air_s * supply_col + safe_heat)) / (1.0 + g * air_s)
                tolerance = np.where(vacant, self.vacant_limit - 0.2, 0.5)
                valid &= run_s & np.all(
                    (cold >= real_low - tolerance) & (x_next <= real_high + tolerance), axis=1
                )

            fan_kw = total_air * (fan_coeff * (peak_s ** 2) * (2.0 - recirc_s))
            chill_kw = total_air * (np.maximum(0.0, mixed - supply) / self.COOL_COP)
            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw

            if occ[h]:
                dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                if any_vacant:
                    dev_occ = dev * occ_mask
                else:
                    dev_occ = dev
                shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                if self.tail_safe:
                    # Sharp pre-cliff barrier past 2.5 K + steep quadratic fence on vacant rooms past 3.5 K.
                    shortfall = shortfall + self.tail_barrier_weight * (
                        np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2
                    )
                    if any_vacant:
                        vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                        vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                        shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                step_loss += w_comf * shortfall.sum(axis=1)
                if h == 0:
                    if self.tail_safe and any_vacant:
                        vac_excess = np.maximum(0.0, np.maximum(real_low - self.vacant_limit - x_next, x_next - (real_high + self.vacant_limit))) * (1.0 - occ_mask)
                        first_true_dev = np.maximum(dev_occ, vac_excess).max(axis=1)
                    else:
                        first_true_dev = dev_occ.max(axis=1)

            total_cost += step_loss
            x, free = x_next, free_next

        if term_scale > 0.0 and occ[self.horizon]:
            x_end = x.reshape(n_cand, 2, n_z)
            free_end = free.reshape(n_cand, 2, n_z)
            d_th = (x_end - x_end[0:1]) * inv_g[None, :, :]
            drift_end = free_end - x_end
            is_warm = (drift_end > 0.005) | ((outside > real_high - 1.5) & (drift_end >= -0.005))
            is_cold = (drift_end < -0.005) | ((outside < real_low - 1.5) & (drift_end <= 0.005))

            ret_nom = float(np.dot(weights_area, current))
            mix_nom = 0.70 * ret_nom + 0.30 * outside
            inv_eta_heat = max(1.0, (self.DISCHARGE - mix_nom) / max(1.0, self.DISCHARGE - real_low))
            inv_eta_cool = max(0.0, (mix_nom - 285.0) / max(1.0, real_high - 285.0))
            if outside < ret_nom - 1.0:
                mix_econ = min(mix_nom, max(285.0, outside))
                inv_eta_cool = max(0.0, (mix_econ - 285.0) / max(1.0, real_high - 285.0))

            c_cool = term_scale * (term_elec / self.COOL_COP) * inv_eta_cool
            c_heat = term_scale * term_gas * inv_eta_heat
            disc = self.terminal_discount
            cool_term = np.where(d_th >= 0.0, d_th * c_cool, d_th * (c_cool * disc))
            heat_term = np.where(d_th <= 0.0, (-d_th) * c_heat, (-d_th) * (c_heat * disc))
            term = np.where(is_warm, cool_term, np.where(is_cold, heat_term, 0.0))
            if any_vacant:
                term *= occ_mask[None, :, :]
            total_cost += term.sum(axis=2).reshape(n_rows)

        cost_mat = total_cost.reshape(n_cand, 2)
        valid_cand = valid.reshape(n_cand, 2).all(axis=1)
        worst_cost = np.max(cost_mat, axis=1)
        first_td = np.max(first_true_dev.reshape(n_cand, 2), axis=1)
        if self.tail_safe:
            # Tightens step-0 allowance linearly to 0.0 K once any zone is >= 1.0 K out of band.
            allow_extra = self.max_step0_dev * float(np.clip((1.0 - first_td[0]) / 0.75, 0.0, 1.0))
        else:
            allow_extra = self.max_step0_dev
        valid_cand &= first_td <= first_td[0] + allow_extra
        return np.where(valid_cand, worst_cost, np.inf)


    def _v76_project_rows(self, limits, recirc, peak, air, sat, returning, outside, lower, low):
        """The scalar _project_running equations, broadcast across running candidates only."""
        r = np.where(limits.max_recirc < recirc, limits.max_recirc, recirc)
        p = np.where(limits.min_peak > peak, limits.min_peak, peak)
        air_scale = (self.AIR * p)[:, None]
        damper = np.clip(air / air_scale, limits.min_damper, 1.0)
        air = air_scale * damper
        mixed = r * returning + (1.0 - r) * outside
        supply = np.where(mixed < sat, mixed, sat)[:, None]
        heat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        valve = np.minimum(1.0, heat / (self.WATER * (350.0 - supply)))
        return r, p, damper, air, valve

    def _running_limits(self):
        if self.adaptive_hvac and self.hvac_id is not None and self.hvac_id.custom_limits:
            return self.hvac_id
        return None

    def _project_running(self, limits, recirc, peak, air, sat, returning, outside, lower, low):
        # Preserve requested zone flow when a higher minimum pressure permits smaller openings.
        recirc = min(recirc, limits.max_recirc)
        peak = max(peak, limits.min_peak)
        damper = np.clip(air / (self.AIR * peak), limits.min_damper, 1.0)
        air = self.AIR * peak * damper
        supply = min(sat, recirc * returning + (1.0 - recirc) * outside)
        reheat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        valve = np.minimum(1.0, reheat / (self.WATER * (350.0 - supply)))
        return recirc, peak, damper, air, valve

    def _parent_dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete):
        air, intercept, valve = super().dispatch(
            unit, outside, current, demand, lower, low, high, continuous, discrete
        )
        limits = self._running_limits()
        if limits is None:
            return air, intercept, valve
        sat = 295.0 + 10.0 * continuous[unit["supply"]]
        recirc = (continuous[unit["recirc"]] + 1.0) / 2.0
        peak = math.sqrt(5.0 * (continuous[unit["pressure"]] + 1.0))
        ret = current.mean()
        recirc, peak, damper, air, valve = self._project_running(
            limits, recirc, peak, air, sat, ret, outside, lower, low
        )
        continuous[unit["pressure"]] = np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0)
        continuous[unit["recirc"]] = 2.0 * recirc - 1.0
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = 2.0 * opening - 1.0
        supply = min(sat, recirc * ret + (1.0 - recirc) * outside)
        return air, air * supply + valve * self.WATER * (350.0 - supply), valve

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        sl = self.slices.get(id(unit))
        if sl is None:
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)
        self._cur_ahu_idx = self._ahu_index(unit)

        gain = self.response.gain[sl]
        mem = self.response.memory[sl]
        idle = low - gain * lower
        w_area = self.areas[id(unit)]
        returning = float(np.dot(w_area, current))

        limits = self._running_limits()
        if flush_only:
            supply = min(305.0, outside)
            cool_gap = np.maximum(1.0, np.minimum(current, high) - supply)
            cool_req = np.maximum(0.0, (idle - high) / (gain * cool_gap))
            peak = limits.min_peak if limits else 1.0
            damper = np.clip(cool_req / (self.AIR * peak), limits.min_damper if limits else 0.10, 1.0)
            air = self.AIR * peak * damper
            discrete[unit["run"]] = 1
            continuous[unit["pressure"]] = np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0)
            continuous[unit["supply"]] = 1.0
            continuous[unit["recirc"]] = -1.0
            for zone, opening in zip(unit["zones"], damper):
                continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
            self.decisions["morning_flush"] = self.decisions.get("morning_flush", 0) + 1
            return air, air * supply, np.zeros_like(current)

        real_low, real_high = self.baseline.comfort
        vacant = (low < real_low - 0.5) & (high > real_high + 0.5)
        active = ~vacant

        # Current emergencies bypass MPC. A warning based solely on the
        # no-HVAC forecast can instead be cleared by a verified running action.
        if not self.mpc_enabled or not (self.ctx_now or self.ctx_soon) or self.ctx_empty or self.ctx_eod_off:
            _v80_primary_note(self,unit,'bypass_context')
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        forecast_risk = False
        if self.tail_safe:
            in_service = self.ctx_now and not self.ctx_empty and not self.ctx_eod_off
            current_risk, forecast_risk = self._emergency_risk(
                current, idle, active, real_low, real_high, in_service
            )
            if current_risk or (forecast_risk and not self.prevent_emergencies):
                _v80_primary_note(self,unit,'bypass_emergency',current_risk=bool(current_risk),forecast_risk=bool(forecast_risk))
                return self._dispatch_emergency(
                    unit, outside, current, idle, demand, lower, low, high, active, returning, continuous, discrete
                )
        elif real_high - real_low <= 0.4 or (
            np.any(active) and (np.any(current[active] < real_low - 2.0) or np.any(current[active] > real_high + 2.0))
        ):
            self.decisions["fallback_extreme"] = self.decisions.get("fallback_extreme", 0) + 1
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        sig = self.response.sigma[sl]
        safe_margin = np.clip(self.base_margin + self.sigma_mult * sig, 0.015, 0.095)

        run0, sat0, recirc0, peak0, dampers, air0, valve0, labels = self._build_candidates(
            outside, returning, current, idle, gain, low, high, real_low, real_high, demand, lower, vacant
        )
        if limits is not None:
            live = np.flatnonzero(run0)
            if live.size:
                r, p, d, a, v = self._v76_project_rows(
                    limits, recirc0[live], peak0[live], air0[live], sat0[live],
                    returning, outside, lower, low)
                recirc0[live], peak0[live], air0[live], valve0[live] = r, p, a, v
                for j, i in enumerate(live):
                    dampers[i] = d[j]
        if globals().get('V80_MINSERVICE_ENABLED',False) is True:
            _v80_rows,_v80_reason=minservice_rows(self,outside,returning,current,idle,gain,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run0,sat0,recirc0,peak0,dampers,air0,valve0,limits)
            _v80_cb=globals().get('V80_MINSERVICE_AUDIT')
            if callable(_v80_cb):_v80_cb('menu',{'reason':_v80_reason,'proposed':len(_v80_rows),'forecast_risk':bool(forecast_risk)})
            for _s,_r,_p,_d,_a,_v,_label in _v80_rows:
                run0=np.append(run0,True);sat0=np.append(sat0,_s);recirc0=np.append(recirc0,_r);peak0=np.append(peak0,_p)
                dampers.append(_d);air0=np.vstack((air0,_a));valve0=np.vstack((valve0,_v));labels.append(_label)
        if len(run0) == 1:
            _v80_primary_note(self,unit,'single_row',off_present=bool(not run0[0]),forecast_risk=bool(forecast_risk))
            if forecast_risk:
                return self._dispatch_emergency(
                    unit, outside, current, idle, demand, lower, low, high, active, returning, continuous, discrete
                )
            if not run0[0]:
                zero = np.zeros_like(current)
                return zero, zero, zero
            return self._parent_dispatch(unit, outside, current, demand, lower, low, high, continuous, discrete)

        w_elec, w_gas, occ, term_elec, term_gas, term_scale = self._step_weights(
            self.horizon, self.ctx_now, self.ctx_soon
        )
        if (not self.ctx_now) and self.ctx_soon:
            margin_occ = min(0.10, (real_high - real_low) / 2.0)
            roll_low = np.where(vacant, low, real_low + margin_occ)
            roll_high = np.where(vacant, high, real_high - margin_occ)
        else:
            roll_low, roll_high = low, high
        costs = self._rollout_score(
            run0, sat0, recirc0, peak0, air0, valve0,
            outside, w_area, current, idle, gain, mem,
            real_low, real_high, roll_low, roll_high, safe_margin, vacant,
            w_elec, w_gas, occ, term_elec, term_gas, term_scale, sl, forecast_risk,
        )

        _v82_teacher_ids=[i for i,lbl in enumerate(labels) if lbl.startswith('v82_teacher_')]
        if _v82_teacher_ids:
            _valid_teacher=[i for i in _v82_teacher_ids if np.isfinite(costs[i])]
            V82_COUNTER['teacher_distinct']+=len(_v82_teacher_ids)
            V82_COUNTER['teacher_native_valid']+=len(_valid_teacher)
            if _valid_teacher:
                V82_COUNTER['teacher_native_best_menu']+=int(int(np.argmin(costs)) in _valid_teacher)
        # Run the exact native score first. Only a trusted, same-state
        # interpolation may add a second rollout; native invalid rows stay invalid.
        try:
            _delta81 = _v81_rank_delta(self,current,idle,outside,sl,returning,run0,sat0,recirc0,air0,valve0,costs,forecast_risk)
            if _delta81 is not None:
                _local81 = self._rollout_score(
                    run0,sat0,recirc0,peak0,air0,valve0,
                    outside,w_area,current,idle,gain,mem,
                    real_low,real_high,roll_low,roll_high,safe_margin,vacant,
                    w_elec,w_gas,occ,term_elec,term_gas,term_scale,sl,forecast_risk,
                    experience_delta=_delta81)
                _local81 = np.where(np.isfinite(costs),_local81,np.inf)
                if np.isfinite(_local81[0]) and np.isfinite(_local81).any():
                    costs = _local81
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError):
            pass  # Optional learned model cannot take down native dispatch.
        best_idx = int(np.argmin(costs))
        ref_cost = costs[0]
        best_cost = costs[best_idx]
        if forecast_risk and not math.isfinite(best_cost):
            return self._dispatch_emergency(
                unit, outside, current, idle, demand, lower, low, high, active, returning, continuous, discrete
            )
        if best_idx != 0 and (not math.isfinite(best_cost) or best_cost >= ref_cost * (1.0 - self.min_gain_frac) - 1e-8):
            best_idx = 0

        if forecast_risk:
            key = "forecast_handled_by_mpc"
            self.decisions[key] = self.decisions.get(key, 0) + 1
        if (globals().get('V80_MORNING_ENABLED',False) is True or callable(globals().get('V80_MORNING_AUDIT'))):
            try:
                _mr=_morning_primary(self,unit,outside,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run0,sat0,recirc0,peak0,dampers,air0,valve0,best_idx,costs,forecast_risk)
                if _mr is not None and globals().get('V80_MORNING_ENABLED',False) is True:
                    _on,_s,_r,_p,_d,_a,_v,_lbl=_mr
                    run0=np.append(run0,_on);sat0=np.append(sat0,_s);recirc0=np.append(recirc0,_r);peak0=np.append(peak0,_p)
                    dampers.append(_d);air0=np.vstack((air0,_a));valve0=np.vstack((valve0,_v));labels.append(_lbl)
                    best_idx=len(labels)-1
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError) as _err:
                _morning_note('invalid',error=type(_err).__name__)
        if globals().get('V83_CONFIG',{}).get('enabled',False) or globals().get('V83_CONFIG',{}).get('release',False) or globals().get('V83_CONFIG',{}).get('rom_candidate',False):
            try:
                self._v83_native_state=(current.copy(),idle.copy(),gain.copy(),mem.copy())
                _fn=_v83_rom_candidate if globals().get('V83_CONFIG',{}).get('rom_candidate',False) else (_v83_release if globals().get('V83_CONFIG',{}).get('release',False) else _v83_plan)
                _new=_fn(self,unit,outside,returning,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run0,sat0,recirc0,peak0,dampers,air0,valve0,labels,costs,best_idx,forecast_risk)
                if _new is not None:
                    _on,_s,_r,_p,_d,_a,_v,_lbl=_new
                    run0=np.append(run0,_on);sat0=np.append(sat0,_s);recirc0=np.append(recirc0,_r);peak0=np.append(peak0,_p)
                    dampers.append(_d);air0=np.vstack((air0,_a));valve0=np.vstack((valve0,_v));labels.append(_lbl)
                    best_idx=len(labels)-1
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError) as _err:
                V82_COUNTER['v83_exception_'+type(_err).__name__]+=1
        label = labels[best_idx]
        if label.startswith('v82_'):V82_COUNTER['selected_'+label]+=1
        if globals().get('V80_MINSERVICE_ENABLED',False) is True and callable(globals().get('V80_MINSERVICE_AUDIT')):
            _ix=[i for i,lbl in enumerate(labels) if lbl.startswith('v80_minservice')]
            if _ix:
                _native=[float(costs[i]) for i in range(len(costs)) if i not in _ix and np.isfinite(costs[i])]
                _new=[float(costs[i]) for i in _ix if np.isfinite(costs[i])]
                V80_MINSERVICE_AUDIT('rank',{'proposed':len(_ix),'finite':len(_new),'native_best':min(_native) if _native else None,'new_best':min(_new) if _new else None,'selected':label,'forecast_risk':bool(forecast_risk)})
        if callable(globals().get('V80_PASSIVE_AUDIT')):
            off_idx=next((k for k,r in enumerate(run0) if not r),None)
            _v80_primary_note(self,unit,'choice',selected=label,selected_run=bool(run0[best_idx]),off_present=off_idx is not None,off_finite=bool(np.isfinite(costs[off_idx])) if off_idx is not None else False,off_cost=float(costs[off_idx]) if off_idx is not None and np.isfinite(costs[off_idx]) else None,best_before_gain=labels[int(np.argmin(costs))],forecast_risk=bool(forecast_risk))
        self.decisions[label] = self.decisions.get(label, 0) + 1
        if not run0[best_idx]:
            zero = np.zeros_like(current)
            return zero, zero, zero

        sat = float(sat0[best_idx])
        recirc = float(recirc0[best_idx])
        peak = float(peak0[best_idx])
        damper = dampers[best_idx]
        air = air0[best_idx]
        valve = valve0[best_idx]

        discrete[unit["run"]] = 1
        continuous[unit["pressure"]] = float(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
        continuous[unit["supply"]] = float(np.clip((sat - 295.0) / 10.0, -1.0, 1.0))
        continuous[unit["recirc"]] = float(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
        for zone, opening in zip(unit["zones"], damper):
            continuous[zone["damper"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        supply = min(sat, recirc * returning + (1.0 - recirc) * outside)
        cap = self.WATER * max(0.0, 350.0 - supply)
        reheat = np.minimum(valve * cap, air * np.maximum(0.0, self.DISCHARGE - supply))
        return air, air * supply + reheat, valve

    def _water_supply_command(self, baseline, peak, outdoor, temperature, tank, now, soon):
        if peak > 0.0:
            self.boiler_armed = True
            return 1.0
        if not self.smart_boiler:
            if min(outdoor) < 293.0 or float(temperature.min()) < baseline.comfort[0]:
                return 1.0
            return -1.0
        if self.instant_boiler is True:
            return -1.0

        min_out = float(min(outdoor))
        min_temp = float(temperature.min())
        real_low = baseline.comfort[0]
        service = (now and not self.ctx_empty and not self.ctx_eod_off) or soon
        if min_out < 278.0 or (service and min_temp < real_low + 0.25):
            self.boiler_armed = True
        elif min_out >= 292.0 and min_temp >= real_low + 1.0:
            self.boiler_armed = False
        if not self.boiler_armed:
            return -1.0
        if service and (self.heated_steps_ago <= 24 or min_temp < real_low + 0.35 or min_out < 276.0):
            return 1.0
        if math.isfinite(tank) and 310.0 <= tank <= 350.0:
            return float(np.clip((tank - 330.0) / 20.0, -1.0, 1.0))
        return 1.0

    def apply(self, baseline, obs, nominal):
        if self.baseline is not baseline:
            self.reset()
            self.baseline = baseline

        field = baseline.fields.get("hws_supply_water_temperature_sensor")
        tank = baseline._value(obs, field) if field is not None else math.nan
        self.ctx_tank = tank
        if self.adaptive_hvac and self.hvac_id is not None:
            self.hvac_id.update_tank_rates(self.previous_tank, tank, self.last_tank_cmd, self.instant_boiler)
        if self.smart_boiler:
            self._update_boiler_mode(tank)
        self.reconcile_pending_heat(baseline, tank)

        readings = [baseline._value(obs, baseline.fields.get(key))
                    for key in ("comfort_mode_now", "comfort_mode_soon", "num_occupants")]
        outdoor = []
        zones = []
        for unit in baseline.ahus:
            raw = baseline._value(obs, unit.get("outdoor"))
            outside = raw if 210 <= raw <= 330 else baseline._outdoor_temperature(obs, unit.get("outdoor"))
            if (not math.isfinite(outside) or not unit["zones"]
                    or any(unit.get(k) is None for k in ("pressure", "supply", "run", "recirc"))):
                break
            outdoor.append(outside)
            zones.extend(unit["zones"])
        states = [baseline._read_zone(obs, z, baseline.comfort) for z in zones]
        if (not zones or len(outdoor) != len(baseline.ahus)
                or None in (baseline.water_run, baseline.water_supply, baseline.water_pressure)
                or any(z.get("damper") is None or z.get("valve") is None for z in zones)
                or not all(math.isfinite(v) for v in readings[:2])
                or any(s is None or not math.isfinite(s["temperature_k"]) for s in states)):
            # Materialize the exact original V23 nominal before any lower
            # actor can change baseline settings or read the command.
            if nominal is None:
                nominal = baseline.get_action(obs)
            self.reset()
            return self.parent.apply(baseline, obs, nominal)

        self.ctx_outdoor = outdoor
        self.ctx_hod, dow = self._decode_time(baseline, obs)
        self.ctx_weekday = dow is None or dow < 5
        now, soon = readings[0] >= 0.5, readings[1] >= 0.5
        self.hours_until_next_occupancy = self._closure_hours(
            baseline, dow, self.ctx_hod, now, soon, readings[2], len(zones)
        )
        # Keep ordinary weekdays separate from the closure latch and the
        # special recovery lead used after a weekend or inferred holiday.
        self.weekday_recovery_hours = None
        if (self.dynamic_setback and dow is not None and dow < 5 and not now and not soon
                and readings[2] == 0 and math.isfinite(self.ctx_hod)
                and 0 <= baseline.morning < baseline.evening <= 24):
            self.weekday_recovery_hours = baseline.morning - (round(self.ctx_hod * 12) % 288) / 12
        temperature = np.array([s["temperature_k"] for s in states], dtype=float)
        # Latch deep drift for the recovery window so the deadline cannot
        # move back as soon as the first corrective action takes effect.
        hours = self.hours_until_next_occupancy
        if hours is None or hours > 3.0:
            self.deep_weekend_setback = False
        elif (temperature.min() <= baseline.comfort[0] - 14.0
              or temperature.max() >= baseline.comfort[1] + 14.0):
            self.deep_weekend_setback = True
        if self.response is None:
            self.response = AdaptiveMaterialZoneResponse(
                temperature,
                self.initial_gain(baseline, zones),
                adapt_memory=self.adapt_memory,
                tail_safe=self.tail_safe,
                adaptive_materials=self.adaptive_materials,
            )

            if self.adaptive_materials and self.wall_exposure is not None:
                self.response.walls = WallExchange(self.wall_exposure, self.shared_walls)
                self.response.geometry_control = self.geometry_control

        # Build per-zone outdoor temperature array for online envelope UA & slab estimation.
        zone_outdoor = None
        if self.adaptive_materials:
            zone_outdoor = np.empty_like(temperature)
            z_start = 0
            for unit, outside in zip(baseline.ahus, outdoor):
                z_stop = z_start + len(unit["zones"])
                zone_outdoor[z_start:z_stop] = outside
                z_start = z_stop

        # Online per-AHU airflow ceiling auto-identification if flow sensor is exposed.
        if self.adaptive_hvac and self.hvac_id is not None and self.prev_ahu_cmd_flow is not None:
            for a_idx, f_key in enumerate(self.ahu_flow_sensors):
                if f_key is not None:
                    meas_f = baseline._value(obs, f_key)
                    self.hvac_id.update_ahu_flow_cap(a_idx, meas_f, self.prev_ahu_cmd_flow[a_idx])

        # Keep the physical schedule for thermal gain identification.
        schedule_flip = self.prev_now is not None and now != self.prev_now
        # A schedule change switches internal gains during this solve. VAV
        # sensors sample before the solve, so its thermal effect arrives two
        # calls later. Exclude that sample from gain and forecast updates.
        # Keep the original one-call timing for the P21 ablation.
        transition = self.delayed_flip if self.adaptive_materials else self.prev_schedule_flip
        skip = transition and self.adapt_memory
        self.delayed_flip = self.prev_schedule_flip
        current, idle = self.response.predict(temperature, outdoor=zone_outdoor, skip_adapt=skip)
        self.prev_schedule_flip = schedule_flip
        self.prev_now = now

        # Only the control targets, dispatch and boiler use the inferred schedule.
        if self.holiday_mode:
            now = soon = False
            self.ctx_weekday = False
        elif self._unscheduled_arrival:
            now = soon = True
        low, high = self.targets(baseline, now, soon, readings[2])
        self._v77_history.begin(dow, self.ctx_hod, readings[2], temperature, zone_outdoor, baseline.morning)
        if globals().get('V83_CONFIG',{}).get('prior',False):
            try:_v83_apply_prior(self,baseline)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_prior_error']+=1
        if hasattr(self, "_v73_plan_targets"):
            low, high = self._v73_plan_targets(baseline, now, soon, readings[2], low, high, current, idle)

        continuous, discrete = baseline._make_idle_actions()
        air = np.zeros_like(temperature)
        intercept = np.zeros_like(temperature)
        valves = np.zeros_like(temperature)

        start = 0
        for unit, outside in zip(baseline.ahus, outdoor):
            stop = start + len(unit["zones"])
            group = slice(start, stop)
            start = stop
            u_low, u_high = low[group], high[group]
            _v83_control_idle=idle[group]
            _v83_correction=None
            if globals().get('V83_CONFIG',{}).get('prior_state',False):
                try:_v83_control_idle,_v83_correction=_v83_state_idle(self,unit,outside,current[group],idle[group],u_low,u_high,group)
                except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_state_error']+=1
            flush_only = False
            if self.adaptive_recovery and soon and not now:
                rec = self._pre_recovery_targets(outside, current[group], _v83_control_idle, group, baseline)
                if rec is None:
                    _v80_primary_note(self,unit,'dispatch_skipped_recovery')
                    if globals().get('V83_CONFIG',{}).get('open_direct',False):
                        try:air[group],intercept[group],valves[group]=_v83_open_apply(self,unit,outside,current[group],idle[group],air[group],intercept[group],valves[group],continuous,discrete,group)
                        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_open_error']+=1
                    continue
                u_low, u_high, flush_only = rec
            u_lower = (u_low - _v83_control_idle) / self.response.gain[group]
            u_upper = (u_high - _v83_control_idle) / self.response.gain[group]
            u_demand = np.clip(np.zeros_like(u_lower), u_lower, u_upper)
            pre_cool_check = (
                self.mpc_enabled and self.pulse_enabled and self.tou_enabled
                and now and soon and not self.ctx_empty
                and math.isfinite(self.ctx_hod)
                and 10.75 <= self.ctx_hod < 12.0
                and outside >= 305.5
                and np.any(idle[group] > baseline.comfort[1] - 0.55)
            )
            if (not flush_only) and float(np.max(np.abs(u_demand))) < 0.06 and not pre_cool_check:
                _v80_primary_note(self,unit,'dispatch_skipped_low_demand')
                if globals().get('V83_CONFIG',{}).get('open_direct',False):
                    try:air[group],intercept[group],valves[group]=_v83_open_apply(self,unit,outside,current[group],idle[group],air[group],intercept[group],valves[group],continuous,discrete,group)
                    except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_open_error']+=1
                continue
            _v83_prev_history=_v83_adjust_history(self,group,_v83_correction)if _v83_correction is not None else None
            try:
                air[group], intercept[group], valves[group] = self.dispatch(
                    unit, outside, current[group], u_demand, u_lower, u_low, u_high,
                    continuous, discrete, flush_only=flush_only,
                )
            finally:
                if _v83_prev_history is not None:self._v77_history.forecast=_v83_prev_history
            if globals().get('V83_CONFIG',{}).get('open_direct',False) and not flush_only:
                try:air[group],intercept[group],valves[group]=_v83_open_apply(self,unit,outside,current[group],idle[group],air[group],intercept[group],valves[group],continuous,discrete,group)
                except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_open_error']+=1

        peak = float(valves.max())
        if peak > 0.0:
            self.heated_steps_ago = 0
            scale = max(1e-3 if self.smart_boiler else 0.10, peak)
            discrete[baseline.water_run] = 1
            continuous[baseline.water_pressure] = float(np.clip(2.0 * scale ** 2 - 1.0, -1.0, 1.0))
            for zone, opening in zip(zones, valves / scale):
                continuous[zone["valve"]] = float(np.clip(2.0 * opening - 1.0, -1.0, 1.0))
        else:
            self.heated_steps_ago += 1

        ws_act = self._water_supply_command(baseline, peak, outdoor, temperature, tank, now, soon)
        continuous[baseline.water_supply] = ws_act
        self.last_tank_cmd = 330.0 + 20.0 * ws_act

        if callable(globals().get('V80_MORNING_AUDIT')) and not self.ctx_now and self.ctx_soon:
            _pred=(idle+self.response.gain*intercept)/(1.+self.response.gain*air)
            _morning_note('public_forecast',indices=[int(z['temperature']) for z in zones],predicted=_pred.tolist(),sigma=self.response.sigma.tolist(),air=air.tolist(),current=current.tolist(),idle=idle.tolist(),gain=self.response.gain.tolist(),slot=round(self.ctx_hod*12))
        self._v77_history.commit(idle, self.response.gain, air, intercept, valves, zone_outdoor)
        self.response.pending = (intercept, air)
        if self.adaptive_hvac and self.hvac_id is not None:
            cmd_flows = []
            z_s = 0
            for unit in baseline.ahus:
                z_e = z_s + len(unit["zones"])
                cmd_flows.append(float(np.sum(air[z_s:z_e])) / self.AIR_RHO_CP)
                z_s = z_e
            self.prev_ahu_cmd_flow = cmd_flows
        self.previous_valves = None
        self.previous_tank = tank
        if self.heat_feedback and discrete[baseline.water_run]:
            indices = [zone["valve"] for unit in baseline.ahus for zone in unit["zones"]]
            self.previous_valves = self._normalized_flow(continuous, indices, baseline.water_pressure)
        return {"continuous_action": continuous, "discrete_action": discrete}


class TransferPolicy(P9Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.actor = AdaptiveBuildingActor(self.actor)


# --- holiday68.py ---
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Treat delayed group arrival as an alternative to an empty weekday holiday."""

    def reset(self):
        super().reset()
        self.latest_first_arrival = 0
        self.hold_arrival_standby = False

    def _closure_hours(self, baseline, dow, hod, now, soon, people, rooms):
        previous_empty = self._last_empty
        was_latched = self._holiday_day == dow
        self.hold_arrival_standby = False
        hours = super()._closure_hours(baseline, dow, hod, now, soon, people, rooms)

        if (dow is None or dow >= 5 or not math.isfinite(hod)
                or not 0 <= baseline.morning < baseline.evening <= 24
                or not math.isfinite(people)):
            return hours
        clock = round(hod * 12) % 288
        elapsed = clock - round(baseline.morning * 12)
        if people > 0:
            # One person vetoes closure. Even a schedule-closed weekday may
            # have visitors during normal business hours. Avoid mistaking the
            # last occupied interval at normal evening closing for a new arrival.
            if not now and 0 <= elapsed and clock < round(baseline.evening * 12):
                self._unscheduled_arrival = True
            if now and 0 < elapsed <= 72 and previous_empty == (dow, elapsed - 1):
                # Learn only from a contiguous workday opening where original
                # V67 would *already* have classified closure before this person.
                # A normally timed arrival is not evidence for a shared delay.
                count = max(rooms, self.peak_people)
                if self._empty_weekday_score(elapsed - 1, count) >= self.HOLIDAY_THRESHOLD:
                    self.latest_first_arrival = max(self.latest_first_arrival, elapsed)
            return hours

        if (not self.latest_first_arrival or people != 0 or not now or was_latched
                or self._last_empty != (dow, elapsed)):
            return hours
        # A whole group can be late together. Only count independent arrival
        # opportunities AFTER that shared delay, not rooms x ticks from opening.
        elapsed_after_delay = max(0, elapsed - self.latest_first_arrival)
        old_score = self.holiday_probability
        self.holiday_probability = self._empty_weekday_score(
            elapsed_after_delay, max(rooms, self.peak_people)
        )
        if self.holiday_probability < self.HOLIDAY_THRESHOLD:
            self._holiday_day = None
            self.holiday_mode = False
            self.hold_arrival_standby = old_score >= self.HOLIDAY_THRESHOLD
            return None
        # The conservative score cannot exceed the original score, so V67 has
        # already latched the closure and computed its recovery deadline.
        return hours

    def _empty_weekday_score(self, intervals, count):
        prior = self.HOLIDAY_PRIOR
        no_arrivals = (1.0 - self.ARRIVAL_CHANCE) ** (intervals * count)
        return prior / (prior + (1.0 - prior) * no_arrivals)

    def targets(self, baseline, now, soon, people):
        low, high = super().targets(baseline, now, soon, people)
        if (self.hold_arrival_standby and now and people == 0
                and not self.arrived and not self.ctx_eod_off):
            # Suppressing the holiday latch alone is insufficient: generic V67
            # empty-day targets fall through to deep night setback after 90 min.
            lo, hi = baseline.comfort
            return (np.maximum(low, lo - self.empty_day_widen_k),
                    np.minimum(high, hi + self.empty_day_widen_k))
        return low, high

# --- v68.py ---
# V68: recovery lead for cold rooms with observed evidence of slow warm-up.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Keep normal recovery; optionally bring *one* weak room per AHU forward.

    The fastest recent observed warming under substantial repeated heating is
    an empirical reference, NOT a thermodynamic limit or an arrival guarantee.
    We intentionally abstain in new buildings until comparable evidence exists.
    """
    def reset(self):
        super().reset()
        self._v68_samples = []
        self._v68_previous_strong = None
        self._v68_command_fifo = [None, None]
        self._v68_last_tick = None
        self.v68_target_raises = 0

    def apply(self, baseline, obs, nominal):
        hod, dow = self._decode_time(baseline, obs)
        tick = (288 * dow + round(12 * hod) % 288
                if dow is not None and math.isfinite(hod) else None)
        if (tick is None or self._v68_last_tick is None
                or (tick - self._v68_last_tick) % (7 * 288) != 1):
            # A gap invalidates call-indexed command alignment and sample age.
            self._v68_samples.clear()
            self._v68_previous_strong = None
            self._v68_command_fifo = [None, None]
        result = super().apply(baseline, obs, nominal)
        r = self.response
        if r is None or self.baseline is not baseline:
            return result

        self._v68_last_tick = tick
        # The temperature difference observed at t reflects command t-2.
        # A warming sample needs consecutive strong net-valve commands and a
        # measured response. Nominal valve power alone is NOT delivered heat.
        supported = (tick is not None and not self.prev_now and self.ctx_people == 0
                     and self.ctx_outdoor is not None and 310 <= self.ctx_tank <= 350)
        lagged = self._v68_command_fifo.pop(0)
        if supported and lagged is not None:
            strong, weather, tank, temperature = lagged
            stable_weather = np.zeros_like(strong)
            for i, unit in enumerate(baseline.ahus):
                stable_weather[self.slices[id(unit)]] = abs(self.ctx_outdoor[i] - weather[i]) <= 4.
            mask = (strong & stable_weather & (abs(self.ctx_tank - tank) <= 6.)
                    & np.isfinite(r.last_delta) & (np.abs(r.last_delta) <= 1.5))
            if np.any(mask):
                self._v68_samples.append((
                    r.steps, weather, tank, temperature, np.where(mask, r.last_delta, np.nan),
                ))
                # At most 96 qualifying transitions, additionally age-limited in use.
                if len(self._v68_samples) > 96:
                    del self._v68_samples[0]
        valves = self.previous_valves if supported else None
        strong = None if valves is None else np.asarray(valves) >= 0.6
        previous = self._v68_previous_strong
        if strong is not None and previous is not None:
            self._v68_command_fifo.append((
                strong & previous, np.asarray(self.ctx_outdoor, dtype=float).copy(),
                float(self.ctx_tank), r.last.copy(),
            ))
        else:
            self._v68_command_fifo.append(None)
        self._v68_previous_strong = strong
        return result

    def _night_setback_band(self, baseline, low, high):
        original_low, original_high = super()._night_setback_band(baseline, low, high)
        hours = self.hours_until_next_occupancy
        if hours is None:
            hours = self.weekday_recovery_hours
        if (not self.dynamic_setback or self.ctx_now or self.ctx_soon or self.ctx_people != 0
                or hours is None or not 3.0 < hours <= 4.0 or len(self._v68_samples) < 3
                or self.ctx_outdoor is None or not 310 <= self.ctx_tank <= 350):
            return original_low, original_high
        r = self.response
        forecast = r.wall_forecast if r.wall_forecast is not None else r.material_forecast
        if forecast is None:
            return original_low, original_high
        current = forecast[0]
        steps = max(1, round(12 * hours) - 1)
        revised = original_low.copy()
        for idx, unit in enumerate(baseline.ahus):
            sl = self.slices[id(unit)]
            temp = current[sl]
            # Require similar outdoor, tank, and room temperatures. Use the
            # best observed five-minute gain to avoid extrapolating one sluggish tick.
            count = np.zeros(len(temp), dtype=int)
            best = np.full(len(temp), -np.inf)
            for tick, weather, tank, measured, delta in self._v68_samples:
                if (r.steps - tick > 7 * 288 or abs(self.ctx_tank - tank) > 6.
                        or not abs(self.ctx_outdoor[idx] - weather[idx]) <= 4.):
                    continue
                match = np.isfinite(delta[sl]) & (np.abs(measured[sl] - temp) <= 4.)
                count += match
                best = np.where(match, np.maximum(best, delta[sl]), best)
            gap = low - temp - steps * best
            eligible = ((count >= 3) & (best > 0.02) & (gap > 2.0)
                        & (r.last[sl] < low - 2.) & (np.abs(r.last[sl] - temp) <= 1.))
            # The proposed rise is capped by demonstrated warming and by
            # 0.25 K/step. Never loosen V67's band or change cooling.
            increment = np.minimum(np.minimum(best, 0.25), gap / steps)
            proposal = np.minimum(low, temp + increment)
            eligible &= proposal > original_low[sl]
            if np.any(eligible):
                j = int(np.argmax(np.where(eligible, gap, -np.inf)))
                revised[sl.start + j] = proposal[j]
                self.v68_target_raises += 1
        return revised, original_high


# V71: bounded-supply-risk, actively rejoining real standby storage.
# This is a conservative stock-physics research controller, not a proof of
# future occupancy or thermal safety on arbitrary plants. It avoids speculative
# long positive retained-water gaps. Any positive surplus must have a feasible
# nonexpansive native-target continuation and quantized same-interval coil compensation bound.
import copy as _v71_copy

# One stock-physics support domain for observation, admission and backup.
# Bounds include packed-sensor uncertainty: an estimate of 5 K itself
# cannot be certified if its upper uncertainty corner exceeds 5 K.
_V71_MAX_SLEW_K = 5.


def _v71_rate_bounds_valid(bounds, centers=None):
    """Finite positive ordered 2×2 support wholly inside the transaction domain."""
    try:
        if len(bounds)!=2 or (centers is not None and len(centers)!=2):return False
        for i,interval in enumerate(bounds):
            if len(interval)!=2:return False
            lo,hi=map(float,interval)
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.<lo<=hi<=_V71_MAX_SLEW_K):
                return False
            if centers is not None and not lo<=float(centers[i])<=hi:return False
        return True
    except (ValueError,TypeError,IndexError,OverflowError):
        return False


def _v71_slew(t, command, rise, fall):
    return min(command, t+rise) if command>=t else max(command,t-fall)


def _v71_native(value,lo,hi):
    # Mirror BoundedActionNormalizer.setpoint_value scalar arithmetic and
    # actual protobuf continuous_value (native float32) serialization.
    return float(np.float32(((np.float32(value)-(-1.0))/2.0)*(hi-lo)+lo))


def _v71_decode_flow(c, pressure, valves):
    scale=math.sqrt(float(np.clip(_v71_native(c[pressure],0.,20.)/20.,0.,1.)))
    return scale*np.asarray([np.clip(_v71_native(c[i],0.,1.),0.,1.) for i in valves],dtype=float)


def _v71_transaction(native, *, water, actual, ref, pressure, valves, running,
                     water_kw, risk_K, gain_bound, active, native_target,
                     rate_bounds, gap_limit, temp_eps, supply_lo=150., supply_hi=305.):
    """Preserve native water target; bound actual-vs-reference delivered service.

    Same-command slew is monotone and 1-Lipschitz in stored-water T for every
    nonnegative (rise,fall) pair. Under supported identical rates, a positive
    gap can only shrink. Avoid artificial lower active setpoint/metal billing.
    Running AHU supply is clamped <=305 K; its coil heat is min(water-side
    linear power, common air-discharge cap). For a non-running AHU, preserve
    its valve and use the same-flow Lipschitz bound in water temperature (even
    if entering air exceeds water temp and heat is signed).
    """
    if not (310.<=ref<=actual<=350. and 310.<=native_target<=350.
            and 0.<actual-ref<=gap_limit and risk_K>0. and gain_bound>0.
            and water_kw>0. and supply_lo<supply_hi<ref):
        return None
    c=np.asarray(native['continuous_action']); d=np.asarray(native['discrete_action'])
    running=np.asarray(running,dtype=bool)
    if c.dtype!=np.float32 or d.dtype!=np.int32 or not np.isfinite(c).all() or np.any(abs(c)>1.) or not np.all((d==0)|(d==1)):
        return None
    if len(set(valves))!=len(valves) or pressure in valves or water in valves or water==pressure or running.shape!=(len(valves),):
        return None
    if any(not isinstance(i,(int,np.integer)) or not 0<=i<len(c) for i in [water,pressure,*valves]):
        return None
    # Never clip the command to the theoretical reachable state. The actual
    # simulator bills water-side flow heating using the command, not the
    # sensed tank. Only the small true retention and valve change are allowed.
    issued=_v71_native(c[water],310.,350.)
    if issued!=native_target:return None
    if not _v71_rate_bounds_valid(rate_bounds):return None
    next_gaps=[]
    for rr in rate_bounds[0]:
        for ff in rate_bounds[1]:
            delta=_v71_slew(actual,issued,rr,ff)-_v71_slew(ref,native_target,rr,ff)
            if delta < -temp_eps or delta > min(gap_limit,actual-ref)+temp_eps:return None
            next_gaps.append(max(0.,delta))
    out={k:v.copy() for k,v in native.items()}
    new=out['continuous_action']
    bound=total_bound=0.
    if active:
        f0=_v71_decode_flow(c,pressure,valves)
        mid=(supply_lo+supply_hi)/2.
        ratio=(ref-mid)/(actual-mid)
        native_v=np.asarray(c[valves],dtype=float)
        new[valves]=np.float32(np.where(running,(native_v+1.)*ratio-1.,native_v))
        f1=_v71_decode_flow(new,pressure,valves)
        if np.any(f1>f0) or np.any(f1<0.) or np.any((f0==0.)&(f1>0.)):
            return None
        e0=water_kw*np.abs(f1*(actual-supply_lo)-f0*(ref-supply_lo))
        e1=water_kw*np.abs(f1*(actual-supply_hi)-f0*(ref-supply_hi))
        per_room=np.where(running,np.maximum(e0,e1),water_kw*f0*(actual-ref))
        bound=float(np.max(per_room)) if len(f0) else 0.;total_bound=float(np.sum(per_room))
        if not math.isfinite(bound) or not math.isfinite(total_bound) or gain_bound*bound>risk_K or gain_bound*total_bound>risk_K*max(1,int(np.count_nonzero(f0))):
            return None
    if not np.isfinite(new).all() or np.any(abs(new)>1.):
        return None
    return out,issued,bound,total_bound,max(next_gaps)


class V71TankSafety:
    """One scenario's physical history and sticky storage failure latch."""
    LOW,HIGH=310.,350.
    EPS=2.*float(np.spacing(np.float32(350.)))
    WEEK=2016
    S_LO,S_HI=150.,305.  # public stock solver floor & SAT control ceiling
    GAIN_BOUND=1.30       # published V68 online model's clipped gain ceiling
    WINDOW=8
    C=1.5*1000.*4180./3.6e6   # modeled sensible kWh/K
    UA=2.*math.pi*2./(math.log(.56/.5)/.067+1./5.6/.56)/1000. # kW/K

    def __init__(self):
        # Only construction of a new gateway Policy resets cumulative state.
        self.fault_latched=False
        self.invalid_observation_steps=0; self.clock_discontinuities=0
        self.invalid_room_steps=0; self.invalid_tank_steps=0
        self.unverified_steps=0; self.rejected_transactions=0
        self.post_quantization_rejections=0
        self.hold_steps=0; self.rejoin_steps=0; self.compensated_active_steps=0
        self.active_gap_steps=0; self.unprotected_active_gap_steps=0;self.propagated_gap_steps=0
        self.reference_mismatch_steps=0; self.unverified_active_steps=0; self.max_gap_K=0.
        self.outstanding_unverified=False
        self.max_certified_coil_bound_kw=0.;self.max_total_coil_bound_kw=0.; self.max_model_risk_K=0.
        self.max_retained_inventory_kwh=0.;self.prevented_step_cooling_kwh_proxy=0.
        self.hold_spells=0;self.held_inventory_once_kwh=0.
        self.spell_gap_ticks=0;self.max_gap_ticks=0;self.spell_model_bound_K=0.;self.max_spell_model_bound_K=0.
        self.max_spell_total_bound_K=0.;self.spell_total_bound_K=0.
        self.hold_disabled=False;self.cumulative_budget_exhaustions=0
        self.accepted_rise_samples=0; self.accepted_fall_samples=0
        self.rate_transition_contradictions=0
        self.rise=[];self.fall=[];self.days={};self.events=[]
        self.previous=None;self.tick=None;self.abs_tick=None
        self.reference=None;self.actual=None;self.rates=None;self.rate_bounds=None;self.valid=False

    @staticmethod
    def _value(obs,index):
        try:return float(obs[index]) if index is not None and 0<=index<len(obs) else math.nan
        except (ValueError,TypeError,IndexError,OverflowError):return math.nan

    def _clock(self,b,obs):
        vals=[]
        for key,period in [('hod',288),('dow',7)]:
            s=self._value(obs,b.fields.get(key+'_sin_000'));c=self._value(obs,b.fields.get(key+'_cos_000'))
            if not (math.isfinite(s) and math.isfinite(c) and s*s+c*c>.25):return None
            raw=(math.atan2(s,c)%(2.*math.pi))*period/(2.*math.pi);n=round(raw)
            if abs(raw-n)>1e-3:return None
            vals.append(int(n)%period)
        return vals[1]*288+vals[0]

    def _supported_interval(self,a):
        if len(a)<3 or not all(math.isfinite(x) and self.EPS<x<=_V71_MAX_SLEW_K for x in a):return None
        # Treat variation in measured FULL step slew as unsupported, not as
        # an excuse to extrapolate uncertain future reachability. Crucially
        # test the SAME uncertainty-expanded interval used for admission
        # and backup, rather than only testing the sample/median.
        lo,hi=min(a)-self.EPS,max(a)+self.EPS
        if max(a)-min(a)>4.*self.EPS or not 0.<lo<=hi<=_V71_MAX_SLEW_K:return None
        return float(np.median(a)),(lo,hi)


    def _transition_consistent(self,old,cmd,measured):
        """Check the previous issued command before learning today's sample.

        An unmodified physical step also tests the assumed slew model. A
        supported individual direction can be contradicted before the other
        direction is identified. With no directional evidence, reject only
        motion impossible for the stock bounded, monotone slew model.
        Sensor/serialization comparisons use the existing 4-EPS tolerance.
        """
        delta=cmd-old
        if delta>0.:
            direction=self._supported_interval(self.rise)
            lo,hi=direction[1] if direction is not None else (0.,_V71_MAX_SLEW_K)
            expected=(min(cmd,old+lo),min(cmd,old+hi))
        elif delta<0.:
            direction=self._supported_interval(self.fall)
            lo,hi=direction[1] if direction is not None else (0.,_V71_MAX_SLEW_K)
            expected=(max(cmd,old-hi),max(cmd,old-lo))
        else:
            expected=(old,old)
        return expected[0]-4.*self.EPS<=measured<=expected[1]+4.*self.EPS

    def _drop_support(self):
        self.previous=None;self.rise.clear();self.fall.clear();self.rates=None;self.rate_bounds=None;self.days.clear()

    def prepare(self,b,obs,actor):
        tick=self._clock(b,obs)
        t=self._value(obs,b.fields.get('hws_supply_water_temperature_sensor'))
        rs=[self._value(obs,z.get('temperature')) for u in b.ahus for z in u['zones']]
        room_ok=bool(rs) and all(math.isfinite(x) for x in rs)
        valid=tick is not None and math.isfinite(t) and self.LOW<=t<=self.HIGH and room_ok
        prev=self.previous;old_tick=self.tick
        adjacent=tick is not None and old_tick is not None and (tick-old_tick)%self.WEEK==1
        self.tick=tick; self.actual=t;self.reference=t;self.valid=valid
        self.abs_tick=(self.abs_tick+1 if adjacent and self.abs_tick is not None else tick)
        if not valid or (old_tick is not None and not adjacent):
            self.invalid_observation_steps+=int(not valid)
            self.invalid_room_steps+=int(not room_ok)
            self.invalid_tank_steps+=int(not math.isfinite(t) or not self.LOW<=t<=self.HIGH)
            self.clock_discontinuities+=int(tick is not None and old_tick is not None and not adjacent)
            # If retention had been possible, loss of reference is a sticky
            # scenario fault, not a reset of actual thermal inventory.
            if prev is not None and (prev['modified'] or prev['gap']>self.EPS):
                self.unverified_steps+=1;self.fault_latched=True;self.outstanding_unverified=True
            self._drop_support()
            return
        if prev is None or not adjacent:return
        old,cmd=prev['actual'],prev['issued'];delta=t-old;request=cmd-old
        # Validate against PRE-existing evidence before adding a sample.
        # Otherwise a stall/overshoot/reversal or partial step inconsistent
        # with prior non-saturated slew may silently keep stale rate support.
        # There is no physical surplus to reconcile after an untouched native
        # step: discard support and learn fresh contiguous evidence without a
        # permanent fault. Outstanding modified/retained states are different.
        if not self._transition_consistent(old,cmd,t):
            self.rate_transition_contradictions+=1
            if prev['modified'] or prev['gap']>self.EPS:
                self.fault_latched=True;self.reference_mismatch_steps+=1;self.outstanding_unverified=True
            self._drop_support()
            return
        if delta*request>0. and abs(delta)>self.EPS and abs(request)-abs(delta)>self.EPS and abs(delta)<=_V71_MAX_SLEW_K:
            a=self.rise if delta>0. else self.fall
            a.append(abs(delta));del a[:-self.WINDOW]
            if delta>0.:self.accepted_rise_samples+=1
            else:self.accepted_fall_samples+=1
        rise,fall=self._supported_interval(self.rise),self._supported_interval(self.fall)
        if rise is not None and fall is not None:
            self.rates=(rise[0],fall[0]);self.rate_bounds=(rise[1],fall[1])
        else:
            self.rates=None;self.rate_bounds=None
        # A previous real intervention must be reconciled against the actual
        # issued command and the independently maintained native setpoint.
        if prev['modified'] or prev['gap']>self.EPS:
            rate=prev['rates']
            if rate is None or self.rates is None:
                self.fault_latched=True;self.unverified_steps+=1;self.outstanding_unverified=True
                self._drop_support();return
            expected=_v71_slew(old,cmd,*rate)
            ref=_v71_slew(prev['reference'],prev['native'],*rate)
            if abs(expected-t)>4.*self.EPS or t<ref-4.*self.EPS:
                self.fault_latched=True;self.reference_mismatch_steps+=1;self.outstanding_unverified=True
                self._drop_support();return
            self.reference=t if abs(t-ref)<=self.EPS else ref
        else:self.reference=t
        if t-self.reference>self.EPS:
            self.spell_gap_ticks+=1
            self.max_gap_ticks=max(self.max_gap_ticks,self.spell_gap_ticks)
        else:
            self.spell_gap_ticks=0;self.spell_model_bound_K=0.;self.spell_total_bound_K=0.
        self.max_gap_K=max(self.max_gap_K,t-self.reference)
        self.max_retained_inventory_kwh=max(self.max_retained_inventory_kwh,self.C*max(0.,t-self.reference))

    def supports_stock(self,b,actor):
        if (not self.valid or self.rates is None or not _v71_rate_bounds_valid(self.rate_bounds,self.rates)
                or self.fault_latched or actor.hvac_id is None
                or actor.hvac_id.is_ashp or actor.instant_boiler is not False):
            return False
        # Published stock default header=0, VAV Kv=.108 and bounds 310..350,
        # 0..20 bar. An explicitly unsupported configuration is not optimized.
        meta=getattr(b,'building_meta_data',{})
        try:
            if float(meta.get('header_resistance',0.))!=0.:return False
        except (TypeError,ValueError,OverflowError):return False
        # Complete public action topology is required before a prospective
        # active backup can be admitted. Missing metadata is unsupported.
        try:
            expected=sum(len(zs) for zs in meta['ahu_zone_assignments'].values())
            zones=[z for u in b.ahus for z in u['zones']]
            ids=[b.water_supply,b.water_pressure,*[z['valve'] for z in zones],
                 *[z['damper'] for z in zones],*[u[k] for u in b.ahus for k in ('pressure','supply','recirc')]]
            runs=[b.water_run,*[u['run'] for u in b.ahus]]
            if (not zones or expected!=len(zones) or len(set(ids))!=len(ids)
                    or any(not isinstance(i,(int,np.integer)) or not 0<=i<b.n_continuous for i in ids)
                    or len(set(runs))!=len(runs)
                    or any(not isinstance(i,(int,np.integer)) or not 0<=i<b.n_discrete for i in runs)
                    or any(any(u.get(k) is None for k in ('pressure','supply','recirc','run','outdoor')) for u in b.ahus)
                    or len(ids)!=b.n_continuous or len(runs)!=b.n_discrete
                    or not math.isclose(float(actor.WATER),1000.*4.18*.108*math.sqrt(20.)/3600.,rel_tol=1e-12)):
                return False
            for key,expected_value in (('reheat_max_water_flow_factor',.108),('max_discharge_air_temperature',308.15)):
                if key in meta and float(meta[key])!=expected_value:return False
            norms=meta['action_normalization_metadata']
            for name,lo,hi in [('supply_water_temperature_setpoint',310.,350.),
                               ('differential_pressure_setpoint',0.,20.),
                               ('reheat_valve_percentage_command',0.,1.),
                               ('supply_air_damper_percentage_command',0.,1.)]:
                n=norms[name]
                if (float(n['min_native_value']),float(n['max_native_value']),
                    float(n['min_normalized_value']),float(n['max_normalized_value']))!=(lo,hi,-1.,1.):return False
            sat=[n for k,n in norms.items() if k.endswith('_supply_air_temperature_setpoint')]
            if len(sat)!=len(b.ahus) or any((float(n['min_native_value']),float(n['max_native_value']),
                    float(n['min_normalized_value']),float(n['max_normalized_value']))!=(285.,305.,-1.,1.) for n in sat):return False
        except (KeyError,AttributeError,TypeError,ValueError,OverflowError):return False
        return True

    def _cap(self,actor):
        # For running AHUs the same-pressure minimax water
        # error for any legal f<=1 across S=[150,305] is bounded by
        # W*g*(S_hi-S_lo)/(2*(Ta-mid)) with Ta>=310. An off AHU retains
        # the same valve and uses W*g. Reserve sensor ulps for packed error;
        # the actual transaction verifies every represented command.
        mid=(self.S_LO+self.S_HI)/2.
        alpha=actor.WATER*self.GAIN_BOUND*max(1.,(self.S_HI-self.S_LO)/(2.*(self.LOW-mid)))
        budget=float(actor.base_margin)
        if not math.isfinite(budget) or budget<=0. or alpha<=0.:return 0.
        # Reserve all-room absolute risk over a complete worst-rate
        # continuous 310..350 K heat-up (including saturation interval).
        # Interrupted demand can prolong a gap; monitor accumulated bound,
        # cease new holds if budget spent, but do not abandon active backup.
        h=math.ceil((self.HIGH-self.LOW)/self.rate_bounds[0][0])+1
        return max(0.,min(self.rate_bounds[0][0], self.rate_bounds[1][0],budget/(h*alpha))-6.*self.EPS)

    def _hours(self,b,actor):
        if not 0<=b.morning<b.evening<=24 or self.tick is None:return None
        wd=self.tick//288;hour=(self.tick%288)/12.
        ahead=0 if wd<5 and hour<b.morning else 1
        while (wd+ahead)%7>=5:ahead+=1
        h=b.morning+24.*ahead-hour
        if actor.hours_until_next_occupancy is not None and math.isfinite(actor.hours_until_next_occupancy):
            h=max(h,actor.hours_until_next_occupancy)
        return h if 0.<h<=7.*24. else None

    def _safe_standby(self,b,obs,actor,active):
        if active or self.hold_disabled or not self.supports_stock(b,actor):return None
        f=b.fields
        now,soon,people=(self._value(obs,f.get(k)) for k in ('comfort_mode_now','comfort_mode_soon','num_occupants'))
        if not all(map(math.isfinite,(now,soon,people))) or now!=0. or soon!=0. or people!=0.:return None
        if actor.response is None or actor.response.material_forecast is None:return None
        current,idle=map(np.asarray,actor.response.material_forecast)
        if not np.isfinite(current).all() or not np.isfinite(idle).all() or not np.isfinite(actor.response.sigma).all():return None
        # Outside the tightening window, native V68 night lower band is no
        # higher than comfort lower−14K. Require demonstrated thermal reserve
        # for at least one potential unexpected start; this is an empirical
        # headroom screen, not future-arrival knowledge. Backup bound above
        # protects even the next active request if the screen is surprised.
        lower=b.comfort[0]-14.
        if np.any(np.minimum(current,idle)-lower <= np.abs(idle-current)+actor.response.sigma+actor.base_margin):return None
        hours=self._hours(b,actor)
        if hours is None:return None
        if not any(z[1] for z in self.days.values()):return None
        positive=sum(int(z[1]) for z in self.days.values())
        negative=sum(int(z[0] and z[2] and not z[1]) for z in self.days.values())
        if positive<2:return None
        return hours,(1.+positive)/(2.+positive+negative)

    def _observe_day(self,b,obs,active):
        if self.abs_tick is None or not self.valid:return
        day=self.abs_tick//288
        for k in list(self.days):
            if k<day-6:del self.days[k]
        now,soon=(self._value(obs,b.fields.get(k)) for k in ('comfort_mode_now','comfort_mode_soon'))
        if now not in (0.,1.) or soon not in (0.,1.):return
        r=self.days.setdefault(day,[False,False,False])
        if soon and not now:r[0]=True
        if active and (now or soon):r[1]=True
        if r[0] and (self.tick%288)/12.>=b.evening and not now and not soon:r[2]=True

    def decide(self,b,obs,actor,native):
        c=native['continuous_action'];d=native['discrete_action']
        if b.water_supply is None or b.water_pressure is None or b.water_run is None:return native,None,False
        water=b.water_supply;pressure=b.water_pressure
        valves=[z['valve'] for u in b.ahus for z in u['zones']]
        native_target=_v71_native(c[water],310.,350.)
        if not valves or any(not isinstance(i,(int,np.integer)) or not 0<=i<len(c) for i in [*valves,pressure]):return native,native_target,False
        active=bool(d[b.water_run]) and bool(np.any(_v71_decode_flow(c,pressure,valves)>0.))
        # Observe requested native service history independent of interventions.
        self._observe_day(b,obs,active)
        if self.outstanding_unverified and active:self.unverified_active_steps+=1
        if not self.supports_stock(b,actor):return native,native_target,False
        t,ref=self.actual,self.reference;rise,fall=self.rates;gap=max(0.,t-ref)
        next_ref=_v71_slew(ref,native_target,rise,fall)
        budget=float(actor.base_margin)
        # Never lower the active/precharge target to manufacture an energy
        # credit. Propagate a bounded surplus under identical native commands
        # until natural convergence, compensating every positive-flow tick.
        # The same-target map is nonexpansive at every supported rate corner.
        if gap>self.EPS:
            if active:self.active_gap_steps+=1
            hold_context=self._safe_standby(b,obs,actor,active)
            if active or native_target>self.LOW or hold_context is None:
                running=[bool(d[u['run']]) for u in b.ahus for z in u['zones']]
                proposal=_v71_transaction(native,water=water,actual=t,ref=ref,pressure=pressure,valves=valves,
                    running=running,water_kw=actor.WATER,risk_K=budget,gain_bound=self.GAIN_BOUND,active=active,
                    temp_eps=4.*self.EPS,native_target=native_target,rate_bounds=self.rate_bounds,
                    gap_limit=self._cap(actor)+4.*self.EPS)
                if proposal is not None:
                    out,issued,bound,total_bound,max_next_gap=proposal
                    self.rejoin_steps+=int(max_next_gap<=self.EPS)
                    self.propagated_gap_steps+=int(max_next_gap>self.EPS)
                    self.max_certified_coil_bound_kw=max(self.max_certified_coil_bound_kw,bound)
                    self.max_total_coil_bound_kw=max(self.max_total_coil_bound_kw,total_bound)
                    self.max_model_risk_K=max(self.max_model_risk_K,bound*self.GAIN_BOUND)
                    self.compensated_active_steps+=int(active)
                    self.spell_model_bound_K+=bound*self.GAIN_BOUND
                    self.spell_total_bound_K+=total_bound*self.GAIN_BOUND
                    self.max_spell_model_bound_K=max(self.max_spell_model_bound_K,self.spell_model_bound_K)
                    self.max_spell_total_bound_K=max(self.max_spell_total_bound_K,self.spell_total_bound_K)
                    if self.spell_model_bound_K>budget and not self.hold_disabled:
                        self.hold_disabled=True;self.cumulative_budget_exhaustions+=1
                    self.events.append((self.abs_tick,'ACTIVE_BACKUP' if active else 'NATIVE_REJOIN',t,ref,issued,bound,total_bound,max_next_gap))
                    return out,native_target,True
                self.unprotected_active_gap_steps+=int(active);self.rejected_transactions+=1
                self.post_quantization_rejections+=1;self.fault_latched=True;self.outstanding_unverified=True
                return native,native_target,None # undo speculative virtual model

        context=self._safe_standby(b,obs,actor,active)
        # Critical invariant: native next reference must be the legal
        # minimum 310 K. Then every admissible next native target is >=ref;
        # max-rate cooling of the reference cannot accumulate an unrejoinable
        # gap. Restrict hold to cases that reach 310 at ALL rate corners.
        if (context is None or native_target!=self.LOW or native_target>=t-self.EPS
                or any(_v71_slew(ref,native_target,rr,ff)>self.LOW+self.EPS
                       for rr in self.rate_bounds[0] for ff in self.rate_bounds[1])):
            return native,native_target,False
        hours,prob=context;cap=self._cap(actor)
        if cap<=self.EPS:return native,native_target,False
        target=min(t,native_target+cap)
        act=np.float32((target-330.)/20.)
        # Never ask standby to heat or retain more than the certified cap.
        # Normalized f32 and native-temperature f32 are distinct. Step down
        # until the native serialized temperature is no higher than target.
        for _ in range(64):
            if _v71_native(act,310.,350.)<=target:break
            act=np.nextafter(act,np.float32(-np.inf))
        else:return native,native_target,False
        issued=_v71_native(act,310.,350.);actual_next=_v71_slew(t,issued,rise,fall)
        extra=actual_next-next_ref
        native_actual_next=_v71_slew(t,native_target,rise,fall)
        if (not -1.<=float(act)<=1. or issued>t or extra<=self.EPS or extra>cap+self.EPS
                or actual_next<=native_actual_next+self.EPS or issued<=native_target):
            return native,native_target,False
        # No meter-accounting-only change: the actual physical next state
        # retains more sensible heat than native cooling from current state.
        gaps=[];gains=[]
        for rr in self.rate_bounds[0]:
            for ff in self.rate_bounds[1]:
                new_next=_v71_slew(t,issued,rr,ff)
                gaps.append(new_next-_v71_slew(ref,native_target,rr,ff))
                gains.append(new_next-_v71_slew(t,native_target,rr,ff))
        if min(gaps)<-self.EPS or max(gaps)>cap+self.EPS or min(gains)<=self.EPS:
            return native,native_target,False
        if prob*self.C*min(gains)<=self.UA*max(gaps)*hours:return native,native_target,False
        if (c.dtype!=np.float32 or d.dtype!=np.int32 or not np.isfinite(c).all()
                or np.any(abs(c)>1.) or not np.all((d==0)|(d==1))):return native,native_target,False
        out={k:v.copy() for k,v in native.items()};out['continuous_action'][water]=act
        self.hold_steps+=1
        if gap<=self.EPS:
            self.hold_spells+=1;self.held_inventory_once_kwh+=self.C*extra
        self.prevented_step_cooling_kwh_proxy+=self.C*(actual_next-native_actual_next)
        self.events.append((self.abs_tick,'HOLD',t,ref,issued,extra))
        return out,native_target,True

    def reconcile_compensated(self,b,actor,result,native):
        """Use actually represented valves and measured tank in pending heat.
        The native actor's water-command/slew state remains the virtual V68
        planning reference; real measured/issued history is stored separately.
        """
        r=actor.response
        if r is None or r.pending is None or r.prev_current is None:return
        c=result['continuous_action'];old=native['continuous_action']
        ids=[z['valve'] for u in b.ahus for z in u['zones']]
        if not ids:return
        flow=_v71_decode_flow(c,b.water_pressure,ids)
        native_flow=_v71_decode_flow(old,b.water_pressure,ids)
        air=np.asarray(r.pending[1],dtype=float);supply=np.zeros_like(air)
        if len(air)!=len(ids) or not np.isfinite(air).all():return
        for i,u in enumerate(b.ahus):
            sl=actor.slices[id(u)];T=np.asarray(r.prev_current[sl],dtype=float)
            rr=min(actor.hvac_id.max_recirc,_v71_native(c[u['recirc']],0.,1.))
            sa=_v71_native(c[u['supply']],285.,305.)
            mix=rr*float(T@actor.areas[id(u)])+(1.-rr)*actor.ctx_outdoor[i]
            supply[sl]=min(sa,mix) if result['discrete_action'][u['run']] else mix
        if not np.isfinite(supply).all():return
        # Compare actual vs virtual heat under exactly the same estimated
        # supply/air. Preserve the inherited model and its own later virtual
        # tank feedback; change only the represented service difference.
        def heat(f,t):
            power=np.minimum(actor.WATER*f,air)*(t-supply)
            return np.where(t>supply,np.minimum(power,air*np.maximum(0.,actor.DISCHARGE-supply)),power)
        q=heat(flow,self.actual);q0=heat(native_flow,self.reference)
        r.pending=(r.pending[0]+q-q0,air)
        strong=flow>=.6
        if actor._v68_previous_strong is not None:actor._v68_previous_strong=strong
        if actor._v68_command_fifo and actor._v68_command_fifo[-1] is not None:
            v,w,_,temp=actor._v68_command_fifo[-1]
            actor._v68_command_fifo[-1]=(v&strong,w,self.actual,temp)

    def finish(self,b,action,native_target,modified):
        if not self.valid or native_target is None or b.water_supply is None or not math.isfinite(self.reference):
            self.previous=None;return
        issued=_v71_native(action['continuous_action'][b.water_supply],310.,350.)
        self.previous=dict(actual=self.actual,reference=self.reference,native=native_target,issued=issued,
            gap=max(0.,self.actual-self.reference),modified=bool(modified),rates=self.rates)

    def report(self):
        return {k:v for k,v in vars(self).items() if k not in ('previous','days')}


class TransferPolicy(TransferPolicy):
    """V68 native planning plus independent measured storage-state transaction."""

    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.storage_safety=V71TankSafety()

    def get_action(self,obs):
        s=self.storage_safety;b=self.baseline;a=self.actor
        s.prepare(b,obs,a);x=obs; rollback=None
        # Virtualize ONLY the tank observation while a supported storage
        # difference exists. All room/weather/clock/occupancy inputs are real.
        if s.supports_stock(b,a) and s.actual-s.reference>s.EPS:
            idx=b.fields.get('hws_supply_water_temperature_sensor')
            if idx is not None:
                # The baseline dispatch is observation-only; preserve its
                # object identities because the native actor keys AHU slices
                # and area weights by id(unit). Snapshot only mutable actor.
                # Do not commit the snapshot/virtual frame until both are
                # allocated. No speculative dispatch has happened yet.
                try:
                    snapshot=_v71_copy.deepcopy(a,memo={id(b):b,id(self.building_meta_data):self.building_meta_data,id(self.action_spec):self.action_spec,**{id(u):u for u in b.ahus}})
                    virtual=np.array(obs,copy=True);virtual[idx]=np.float32(s.reference)
                except MemoryError:
                    if not V76_SNAPSHOT_GUARD_ENABLED:
                        raise
                    # Existing no-snapshot branch below marks the retained
                    # reference unverified and drops storage support. Release
                    # any partial snapshot before the single real dispatch.
                    snapshot=None;virtual=None
                else:
                    rollback=snapshot;x=virtual
                snapshot=None;virtual=None
        if rollback is None and math.isfinite(s.actual) and s.reference is not None and s.actual-s.reference>s.EPS:
            s.fault_latched=True;s.unverified_steps+=1;s.outstanding_unverified=True;s.reference=s.actual;s._drop_support()
        prior=a.response
        native=super().get_action(x)
        lost=(rollback is not None and (a.response is None or not s.supports_stock(b,a)))
        if lost:
            s.fault_latched=True;s.unverified_steps+=1;s.outstanding_unverified=True
            s._drop_support();s.reference=s.actual
            self.actor=rollback;a=self.actor
            native=super().get_action(obs)
            rollback=None
        elif prior is not None and a.response is None and s.previous is not None and s.previous['modified']:
            s.fault_latched=True;s.unverified_steps+=1;s.outstanding_unverified=True
            s._drop_support();s.reference=s.actual
        result,target,modified=s.decide(b,obs,a,native)
        if modified is None:
            # Unsupported active backup: undo the speculative native model
            # update and issue actual-measurement dispatch, with sticky failure.
            # No malformed or partially compensated vector is EVER emitted.
            if rollback is not None:
                self.actor=rollback;a=self.actor
                result=super().get_action(obs)
            target=_v71_native(result['continuous_action'][b.water_supply],310.,350.);modified=False
            s.reference=s.actual;s._drop_support()
        if modified is True and s.actual is not None and s.reference is not None and s.actual-s.reference>s.EPS:
            s.reconcile_compensated(b,a,result,native)
        s.finish(b,result,target,modified)
        return result


"""Frozen room occupancy observation/label contract for learning a causal inference model."""
ROOM_FEATURES=(
 'measured_K','delta_measured_K','innovation_kW','innovation_centered_kW','stable',
 'gain_K_per_kW','thermal_memory','prediction_sigma_K','current_pred_K','idle_pred_K',
 'slab_K','slab_coupling','ua_env','slab_gap_K','response_last_power_kW',
 'observed_intercept_kW','observed_conductance_kW_per_K','observed_net_kW',
 'pending_intercept_kW','pending_conductance_kW_per_K','pending_net_kW',
 'outdoor_K','area_cells','wall_exposure','ahu_area_fraction',
 'previous1_damper_cmd','previous1_valve_cmd','previous1_ahu_run','previous1_ahu_sat_cmd',
 'previous1_ahu_pressure_cmd','previous1_ahu_recirc_cmd','previous1_water_run','previous1_water_temp_cmd',
 'previous1_water_pressure_cmd','previous2_damper_cmd','previous2_valve_cmd','previous2_ahu_run',
 'previous2_ahu_sat_cmd','previous2_ahu_pressure_cmd','previous2_ahu_recirc_cmd','previous2_water_run',
 'previous2_water_temp_cmd','previous2_water_pressure_cmd')
GLOBAL_FEATURES=(
 'headcount_gateway','headcount_delta','schedule_now','schedule_soon','clock_hour','weekday',
 'measured_tank_K','inferred_room_cap','observed_peak_people','num_rooms','day_steps',
 'hours_until_next_occupancy','skip_adapt','thermal_steps','comfort_low_K','comfort_high_K',
 'prior_action_count','headcount_raw')


"""Deployment-safe extraction library. This module imports no simulator, truth or reward API."""

def _vector(v,n):
 return np.asarray(v,dtype=float).copy() if v is not None else np.full(n,np.nan)
def _attr(x,k,n):return _vector(getattr(x,k,None),n)
def _finite(v):return float(v) if v is not None and math.isfinite(float(v)) else np.nan

def capture_predict_inputs(response,skip_adapt):
 """Immediately before native ZoneResponse.predict; copy causal t-2 observed/t-1 pending commands."""
 n=len(response.gain)
 o1,a1=(_vector(v,n) for v in response.observed)
 o2,a2=(_vector(v,n) for v in response.pending)
 return dict(obs_intercept=o1,obs_air=a1,pending_intercept=o2,pending_air=a2,skip=bool(skip_adapt))
def finish_prediction(c,result,n):
 c['cur']=_vector(result[0],n);c['idle']=_vector(result[1],n);return c

def static_actor_mapping(actor,baseline):
 """Only public notebook metadata and native actor room order."""
 zones=[z for u in baseline.ahus for z in u['zones']]
 n=len(zones);area=actor._room_areas(baseline,zones)
 area=_vector(area,n)
 ahu_index=np.concatenate([np.full(len(u['zones']),i,np.int32) for i,u in enumerate(baseline.ahus)])
 return area,ahu_index

def previous_commands(baseline,history,lag):
 n=sum(len(u['zones']) for u in baseline.ahus)
 if len(history)<lag:return [np.full(n,np.nan) for _ in range(9)]
 c,d=history[-lag];out=[[] for _ in range(9)]
 for u in baseline.ahus:
  for z in u['zones']:
   for ar,v in zip(out,(c[z['damper']],c[z['valve']],d[u['run']],c[u['supply']],c[u['pressure']],c[u['recirc']],d[baseline.water_run],c[baseline.water_supply],c[baseline.water_pressure])):ar.append(float(v))
 return list(map(lambda v:_vector(v,n),out))

def features_from_actor(actor,baseline,observation,now,soon,people,prediction,previous_count,action_history,mapping=None):
 """Call immediately before V68.targets; prediction is a copy from its causal predict call.
 Pass physical gateway observation, not any V71 virtual tank observation.
 No new observation/action, no env truth required. Return X[R,F], G[G] float32 (missing NaNs).
 `action_history` is the preceding at-most-two actual emitted actions, never the action being selected.
 `mapping` may cache static actor room areas and AHU indices for the same building.
 """
 r=actor.response;n=len(r.gain);T=_attr(r,'last',n);assert T.shape==(n,)
 p=prediction;b=baseline
 raw=b._value(observation,b.fields.get('num_occupants'))
 if mapping is None:mapping=static_actor_mapping(actor,b)
 area,ahu_index=mapping
 outside=_vector(np.asarray(actor.ctx_outdoor)[ahu_index],n);exp=_attr(actor,'wall_exposure',n)
 au=np.concatenate([actor.areas[id(u)] for u in b.ahus])
 attr=lambda k:_attr(r,k,n)
 vals=[T,attr('last_delta'),attr('innovation'),attr('innovation')-np.nanmedian(attr('innovation')),attr('stable'),
       attr('gain'),attr('memory'),attr('sigma'),p['cur'],p['idle'],attr('slab_temp'),attr('slab_coupling'),attr('ua_env'),attr('slab_gap'),attr('last_power'),
       p['obs_intercept'],p['obs_air'],p['obs_intercept']-p['obs_air']*T,p['pending_intercept'],p['pending_air'],p['pending_intercept']-p['pending_air']*T,
       outside,area,exp,au,*previous_commands(b,action_history,1),*previous_commands(b,action_history,2)]
 X=np.stack(vals,axis=-1).astype('float32');assert X.shape==(n,len(ROOM_FEATURES))
 G=np.asarray([float(people),float(people)-previous_count,float(now),float(soon),_finite(actor.ctx_hod),_finite(actor._decode_time(b,observation)[1]),_finite(b._value(observation,b.fields.get('hws_supply_water_temperature_sensor'))),actor._inferred_room_cap(),
       actor.peak_people,n,actor.day_steps,_finite(actor.hours_until_next_occupancy),float(p['skip']),r.steps,*b.comfort,len(action_history),raw],dtype='float32')
 assert G.shape==(len(GLOBAL_FEATURES),)
 return X,G


"""Conservative, label-free projection of a learned vacancy prediction."""


def project_v72_vacancies(prediction, people, service, ready, required_room_valid):
    """Use direct learned admissions, never intersect with native proposals.

    `prediction` is calculated from causal public observations only. Unsupported
    model/aggregate/features mean ordinary occupied comfort for every uncertain
    room. An observed positive building count cannot justify all rooms vacant.
    No per-room capacity or actual occupancy label is consulted here.
    """
    valid=np.asarray(required_room_valid,dtype=bool)
    if valid.ndim!=1: raise ValueError('room support must be a vector')
    n=len(valid);empty=np.zeros(n,dtype=bool)
    if not service:return empty,'not_in_service'
    if not math.isfinite(float(people)) or people<=0 or abs(people-round(people))>1.e-5:
        return empty,'no_supported_positive_aggregate'
    if not ready:return empty,'uncertain_history'
    if prediction is None or not bool(prediction.get('supported',False)):
        return empty,'model_unsupported'
    score=np.asarray(prediction.get('admission_score'),dtype=float)
    p_now=np.asarray(prediction.get('vacancy_now'),dtype=float)
    p_action=np.asarray(prediction.get('vacancy_action'),dtype=float)
    threshold=float(prediction.get('threshold',math.nan))
    if score.shape!=(n,) or p_now.shape!=(n,) or p_action.shape!=(n,) or not math.isfinite(threshold) or threshold<0.:
        return empty,'model_contract_invalid'
    room_ok=valid&np.isfinite(score)&np.isfinite(p_now)&np.isfinite(p_action)&(score>=0.)&(score<=1.)&(p_now>=0.)&(p_now<=1.)&(p_action>=0.)&(p_action<=1.)
    # Model may supply room-specific support learned exclusively from public data.
    if prediction.get('room_supported') is not None:
        rs=np.asarray(prediction['room_supported'],dtype=bool)
        if rs.shape!=(n,):return empty,'model_contract_invalid'
        room_ok &= rs
    proposed=room_ok&(score>=threshold)
    if prediction.get('admit_vacant') is not None:
        learned_admit=np.asarray(prediction['admit_vacant'],dtype=bool)
        if learned_admit.shape!=(n,):return empty,'model_contract_invalid'
        proposed &= learned_admit  # frozen direct model's own public-aggregate projection
    # No assumption of identical bounded room capacities; only the necessary
    # logical consistency condition for a positive actual aggregate.
    if proposed.all():return empty,'aggregate_contradiction'
    return proposed,'learned_direct'







def softmax(z):
    z=np.asarray(z,float);z=z-np.max(z,axis=-1,keepdims=True)
    p=np.exp(z);return p/np.maximum(np.sum(p,axis=-1,keepdims=True),1e-300)




def v72_sigmoid(x):return 1./(1.+np.exp(-np.clip(np.asarray(x,float),-60.,60.)))
def v72_valid_total(x):return math.isfinite(float(x)) and float(x)>=0 and abs(float(x)-round(float(x)))<1e-5

def v72_schedule_pair(x):
    if isinstance(x,dict):x=(x.get('raw_schedule_now'),x.get('raw_schedule_soon'))
    if x is None:return None
    a=np.asarray(x)
    if a.shape!=(2,) or not np.isfinite(a.astype(float)).all() or not np.all((a==0)|(a==1)):return None
    return bool(a[0]),bool(a[1])




def v72_calibrate(raw,cal):return v72_sigmoid(float(cal['a'])*np.asarray(raw,float)+float(cal['b']))

def v72_admission(score,total,threshold,support=True):
    score=np.asarray(score,float);admit=np.isfinite(score)&(score>=float(threshold)) if support else np.zeros(score.shape,bool)
    # With nonzero actual aggregate at least one room must be occupied, no
    # assumption on people per room. Deterministic minimum confidence reserve.
    if support and float(total)>0 and admit.all():admit[np.argmin(score)]=False
    return admit



"""Learned signed room occupancy-event likelihood and fixed-lag Bayesian filter.

Thermal residual at t empirically signatures room count change from t-2 to
t-1. The filter revises the latent previous count using that evidence and
projects to the current publicly observed total without needing future
measurements. Room identities never enter features or transition parameters.
"""
EVENT_ROOM=('innovation_centered_kW','innovation_kW','stable','delta_measured_K',
            'gain_K_per_kW','thermal_memory','prediction_sigma_K','observed_net_kW',
            'pending_net_kW','response_last_power_kW','observed_conductance_kW_per_K',
            'pending_conductance_kW_per_K','previous1_damper_cmd','previous1_valve_cmd',
            'previous1_ahu_run','previous1_water_run','previous1_water_pressure_cmd')
class EventFeatures:
    """Physical residual and preceding service changes, no absolute clock/location."""
    def __init__(self,room_features,global_features):
        self.room=list(room_features);self.glob=list(global_features)
        self.idx=[self.room.index(k) for k in EVENT_ROOM]
        self.past=deque(maxlen=2);self.n=None
        self.tank=self.glob.index('measured_tank_K')
        self.innov=self.room.index('innovation_centered_kW')
    def reset(self):
        self.past.clear();self.n=None
    def one(self,x,xmask,g,gmask,*,reset=False):
        X=np.asarray(x,float);valid=np.asarray(xmask,bool)&np.isfinite(X);G=np.asarray(g,float);gv=np.asarray(gmask,bool)&np.isfinite(G)
        n=len(X)
        if reset or self.n!=n:self.reset()
        self.n=n
        now=np.where(valid[:,self.idx],X[:,self.idx],0.);mask=valid[:,self.idx].astype(float)
        tank=float(G[self.tank]) if gv[self.tank] else 0.;tv=bool(gv[self.tank])
        past=list(self.past);lag=[]
        for l in (1,2):
            old,om,ot,ov=past[-min(l,len(past))] if past else (now,mask,tank,tv)
            lag.extend([np.where((mask>0)&(om>0),now-old,0.),mask*om,np.full((n,1),tank-ot if tv and ov else 0.),np.full((n,1),float(tv and ov))])
        # Suppress building-wide common mode via same-time median and explicit
        # centered innovation from native thermal model, which may encode
        # broad weather/plant changes. Keep validity masks for abstention.
        rel=[]
        for i,k in enumerate(EVENT_ROOM):
            if k not in ('innovation_kW','delta_measured_K','observed_net_kW','pending_net_kW','response_last_power_kW'):continue
            ok=mask[:,i]>0.;mid=np.median(now[ok,i]) if ok.any() else 0.
            rel.append(np.where(ok,now[:,i]-mid,0.))
        out=np.concatenate([now,mask,np.column_stack(rel),*lag],axis=1)
        self.past.append((now.copy(),mask.copy(),tank,tv))
        # Core current residual evidence unavailable: classifier likelihood
        # must abstain for that room rather than invent a zero residual.
        support=valid[:,self.innov]
        return out.astype(np.float32),support.copy()

# V75 exact-algorithm faster FP64 occupancy kernels.
V75_OCC_SPEED_ENABLED = True

def _v75_signed_event_sums(j, N0, N1):
    ev=np.empty((j.shape[0],N0+N1+1),dtype=j.dtype)
    for k in range(ev.shape[1]):
        ev[:,k]=np.diagonal(j,offset=k-N0,axis1=1,axis2=2).sum(axis=1)
    return ev

def _v76_total_band(pre, post, room, width):
    """Only coefficients N..N-width+1 of pre[room] * post[room+1].

    Nonnegative, normalized FP64 tables. At the edges one factor is the
    exact delta at zero. In the interior a valid correlation computes the
    required band without forming the other 2*N+1-width coefficients.
    Keep the old convolution for short/wide bands where it is cheaper.
    """
    left, right = pre[room], post[room+1]
    if room == 0:
        return right[::-1][:width]
    if room + 1 == len(pre) - 1:
        return left[::-1][:width]
    n = len(left)
    if n < 128 or 3*width >= n:
        return np.convolve(left,right)[:n][::-1][:width]
    padded = np.empty(n + width - 1, dtype=left.dtype)
    padded[:width-1] = 0.
    padded[width-1:] = left
    return np.correlate(padded, right[::-1], 'valid')[::-1]


def _condition_nonnegative_columns(p,total):
    """Exact constrained categorical marginals preserving impossible zeros."""
    p=np.asarray(p,float);R,Q=p.shape;K=Q-1
    if not math.isfinite(float(total)):return None
    N=int(round(total))
    if abs(total-N)>1e-5 or not 0<=N<=R*K or not np.isfinite(p).all() or np.any(p<0):return None
    support=p>0
    if np.any(~support.any(axis=1)):return None
    k=np.arange(Q);lo=np.min(np.where(support,k,K+1),axis=1);hi=np.max(np.where(support,k,-1),axis=1)
    if N<lo.sum() or N>hi.sum():return None
    if N==lo.sum() or N==hi.sum():
        out=np.zeros_like(p);out[np.arange(R),lo if N==lo.sum() else hi]=1.;return out
    logw=np.full_like(p,-np.inf);logw[support]=np.log(p[support]);a,b=-50.,50.
    for _ in range(32):
        m=(a+b)/2.;tilted=softmax(logw+m*k)
        if (tilted@k).sum()<N:a=m
        else:b=m
    tilted=softmax(logw+(.5*(a+b))*k)
    pre=np.zeros((R+1,N+1));post=pre.copy();pre[0,0]=post[R,0]=1.
    for i in range(R):
        v=np.convolve(pre[i],tilted[i])[:N+1];pre[i+1]=v/max(v.sum(),1e-300)
        j=R-i-1;v=np.convolve(post[j+1],tilted[j])[:N+1];post[j]=v/max(v.sum(),1e-300)
    out=np.zeros_like(p)
    for i in range(R):
        if V75_OCC_SPEED_ENABLED:
            width=min(K,N)+1
            band=_v76_total_band(pre,post,i,width)
            out[i,:width]=tilted[i,:width]*band
        else:
            for j in np.flatnonzero(support[i,:min(K,N)+1]):
                t=N-j;out[i,j]=tilted[i,j]*np.dot(pre[i,:t+1],post[i+1,t::-1])
    s=out.sum(axis=1,keepdims=True)
    if np.any(s<=0) or not np.isfinite(s).all():return None
    out/=s
    if abs(float((out@k).sum())-N)>1e-7*max(1,N):raise ArithmeticError('event aggregate invariant')
    return out



"""Variable-support learned fixed-lag occupancy count-state filter (NumPy).
Per-room signed transition likelihood learned from causal thermal evidence;
public aggregate totals and net changes constrain posterior each tick.
No fixed pulse amplitude, room cap, native vacancy masks, or identities.
"""
V72_FILTER_FORMAT='v72-learned-variable-support-filter-v1'

def soft_sign(q):
 z=np.asarray(q,float);z=z-z.max(axis=-1,keepdims=True);p=np.exp(z);return p/p.sum(axis=-1,keepdims=True)
def logits_linear(a,x):return np.clip((np.asarray(x,float)-np.asarray(a['mean']))/np.asarray(a['std']),-8.,8.)@np.asarray(a['coef']).T+np.asarray(a['intercept'])
def sign_prob(a,x):
 z=logits_linear(a['sign'],x)
 if len(a['sign']['classes'])==2 and z.shape[-1]==1:z=np.concatenate([np.zeros_like(z),z],axis=-1)
 p=soft_sign(z);out=np.full((*p.shape[:-1],3),1e-12)
 out[...,np.asarray(a['sign']['classes'],int)]=p;return out/out.sum(axis=-1,keepdims=True)
def rate(a,x):
 if 'constant' in a:return np.full(np.asarray(x).shape[:-1],float(a['constant']))
 z=np.clip((np.asarray(x,float)-np.asarray(a['mean']))/np.asarray(a['std']),-8.,8.)@np.asarray(a['coef'])+float(a['intercept']);return np.exp(np.clip(z,-12.,8.))
def sign_rates(a,x):return sign_prob(a,x),rate(a['negative_magnitude'],x),rate(a['positive_magnitude'],x)
# Immutable numerical constants (not predictions, history or weights).
_V76_LOG_FACTORIAL = np.array([math.lgamma(j+1) for j in range(1025)], float)
_V76_LOG_FACTORIAL.setflags(write=False)
def log_poisson(k,lam):
 k=np.maximum(np.asarray(k,int),0);lam=np.maximum(np.asarray(lam,float),1e-12);mx=int(k.max()) if k.size else 0
 lg=_V76_LOG_FACTORIAL if mx < _V76_LOG_FACTORIAL.size else np.array([math.lgamma(j+1) for j in range(mx+1)],float)
 return -lam+k*np.log(lam)-lg[k]

def initial_dist(R,N):
 N=int(N)
 if N==0:return np.ones((R,1))
 if R==1:q=np.zeros((1,N+1));q[0,N]=1.;return q
 k=np.arange(N+1);lg=np.array([math.lgamma(j+1) for j in range(N+1)]);p=np.exp(lg[N]-lg[k]-lg[N-k]+k*math.log(1./R)+(N-k)*math.log1p(-1./R));p/=p.sum();return np.broadcast_to(p,(R,N+1)).copy()

class FilterFeatures:
 """Event likelihood uses only causal thermal features plus learned-scale
 high-pass prior observation. Transition context uses raw public calendar,
 aggregate history and public room area; no inferred cap or native schedule.
 """
 def __init__(self):
  self.rf=list(ROOM_FEATURES);self.gf=list(GLOBAL_FEATURES);self.r={k:i for i,k in enumerate(self.rf)};self.g={k:i for i,k in enumerate(self.gf)};self.ef=EventFeatures(self.rf,self.gf);self.reset()
 def reset(self):self.ef.reset();self.last=None;self.older=None;self.prev_total=None;self.peak=0.;self.elapsed_empty=0;self.elapsed_active=0;self.R=None
 def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,reset=False):
  X=np.asarray(X,float);G=np.asarray(G,float);R=len(X)
  if reset or self.R!=R:self.reset();self.R=R
  xv=np.isfinite(X) if X_valid is None else np.asarray(X_valid,bool)&np.isfinite(X);gv=np.isfinite(G) if G_valid is None else np.asarray(G_valid,bool)&np.isfinite(G)
  N=float(G[self.g['headcount_gateway']]);sched=v72_schedule_pair(raw_schedule);hour=float(G[self.g['clock_hour']]);weekday=float(G[self.g['weekday']]);ok=v72_valid_total(N) and sched is not None and math.isfinite(hour) and math.isfinite(weekday) and bool(gv[self.g['headcount_gateway']])
  e,room_support=self.ef.one(X,xv,G,gv,reset=reset);i=self.r['innovation_centered_kW'];j=self.r['innovation_kW'];values=np.stack([X[:,i],X[:,j]],1);mask=np.stack([xv[:,i],xv[:,j]],1);v=np.zeros((R,2));valid=np.zeros((R,2),bool)
  if self.last is not None and self.older is not None:
   x1,m1=self.last;x2,m2=self.older;valid=mask&m1&m2;v=np.where(valid,x1-.5*(x2+values),0.)
  self.older=self.last;self.last=(values.copy(),mask.copy());event=np.column_stack([e,v,valid.astype(float)]).astype(np.float32)
  if not ok:
   self.prev_total=None;self.elapsed_empty=self.elapsed_active=0;return event,room_support,np.zeros((R,13),np.float32),N,False
  delta=0. if self.prev_total is None else N-self.prev_total;self.peak=max(self.peak,N);self.elapsed_empty=self.elapsed_empty+1 if N==0 else 0;self.elapsed_active=self.elapsed_active+1 if N>0 else 0;self.prev_total=N
  area=X[:,self.r['area_cells']];area=np.where(np.isfinite(area)&(area>0),area,1.);area=area/area.mean()
  glob=np.array([math.sin(2*math.pi*hour/24),math.cos(2*math.pi*hour/24),math.sin(2*math.pi*weekday/7),math.cos(2*math.pi*weekday/7),float(sched[0]),float(sched[1]),N/R,delta/R,self.peak/R,math.log1p(self.elapsed_empty),math.log1p(self.elapsed_active),float(N>0)],float)
  context=np.column_stack([np.broadcast_to(glob[None,:],(R,len(glob))),area]).astype(np.float32);return event,room_support,context,N,True

def state_features(context,counts):
 c=np.asarray(counts,float);base=np.asarray(context,float);assert base.shape[:-1]==c.shape;N_per_room=base[...,6];return np.concatenate([base,c[...,None],np.log1p(c)[...,None],(c>0).astype(float)[...,None],(c/(1+N_per_room))[...,None]],axis=-1)

def observation_likelihood(model,event,supported,N0,N1,strength):
 d=np.arange(-N0,N1+1);neg=d<0;pos=d>0;cl=np.where(neg,0,np.where(pos,2,1));q,ln,lp=sign_rates(model,event);prior=np.asarray(model['weighted_sign_prior']);lr=np.log(np.maximum(q[:,cl],1e-12))-np.log(np.maximum(prior[cl],1e-12))[None,:]
 for m,lam,base in ((neg,ln,model['negative_base_rate']),(pos,lp,model['positive_base_rate'])):
  if m.any():k=np.abs(d[m])-1;lr[:,m]+=log_poisson(k[None,:],lam[:,None])-log_poisson(k[None,:],float(base))
 return np.where(np.asarray(supported,bool)[:,None],np.exp(np.clip(strength*lr,-30.,30.)),1.)

def _v76_compact_signed_dp(p, N):
    """Same nonnegative polynomial products, omitting exact outer zeros only.

    Each pair (offset, coefficients) represents a contiguous slice of the old
    zero-padded vector. Products above the target cannot contribute. Never
    threshold a coefficient or use FFT subtraction. Return None on a numeric
    guard so the original dense and tilted fallback paths remain available.
    """
    R,Q=p.shape
    if np.any(p<0):return None
    proper=p/p.sum(1,keepdims=True)
    def trim(x, offset=0):
        support=np.flatnonzero(x)
        if not len(support):return None
        a,b=int(support[0]),int(support[-1])+1
        return offset+a,x[a:b]
    rows=[trim(row) for row in proper]
    if any(v is None for v in rows):return None
    pre=[None]*(R+1);post=[None]*(R+1)
    pre[0]=post[R]=(0,np.ones(1))
    def advance(cur,row):
        off=cur[0]+row[0]
        if off>N:return None
        v=np.convolve(cur[1],row[1])[:N-off+1];total=v.sum()
        if total<1.e-250 or not np.isfinite(total):return None
        return trim(v/total,off)
    for i in range(R):
        j=R-i-1
        pre[i+1]=advance(pre[i],rows[i]);post[j]=advance(post[j+1],rows[j])
        if pre[i+1] is None or post[j] is None:return None
    out=np.zeros_like(proper)
    for i in range(R):
        off = N-pre[i][0]-post[i+1][0]
        a,b=pre[i][1],post[i+1][1]
        lower=max(rows[i][0],off-(len(a)+len(b)-2))
        upper=min(rows[i][0]+len(rows[i][1])-1,off)
        if lower>upper:return None
        if len(a)<len(b):a,b=b,a
        lo,hi=off-upper,off-lower
        # Coefficients lo..hi only, by a valid correlation of a against b.
        # The aligned window can be shorter than the old N+1 by orders of
        # magnitude, especially after many terms no longer carry mass.
        if len(b)==1:
            val=a[lo:hi+1]*b[0]
        elif len(a)*len(b)<=2048 or (hi-lo)*3>=len(a)+len(b):
            val=np.convolve(a,b)[lo:hi+1]
        else:
            start=lo-len(b)+1;stop=hi+1
            if start>=0 and stop<=len(a):
                window=a[start:stop]
            else:
                window=np.zeros(stop-start)
                u,v=max(0,start),min(stop,len(a))
                window[u-start:v-start]=a[u:v]
            val=np.correlate(window,b[::-1],'valid')
        out[i,lower:upper+1]=proper[i,lower:upper+1]*val[::-1]
    den=out.sum(1,keepdims=True)
    if np.any(den<1.e-250) or not np.isfinite(den).all():return None
    out/=den
    if abs(float((out@np.arange(Q)).sum())-N)>1.e-7*max(1,N):return None
    return out


def fast_condition(p,N):
 """Same exact conditional marginals by direct prefix/suffix convolution.
 Use robust tilted reference fallback when direct numerical mass is tiny."""
 p=np.asarray(p,float);R,Q=p.shape;N=int(N)
 if N==0:
  if np.all(p[:,0]>0):q=np.zeros_like(p);q[:,0]=1.;return q
  return _condition_nonnegative_columns(p,float(N))
 if N==R*(Q-1) and np.all(p[:,-1]>0):q=np.zeros_like(p);q[:,-1]=1.;return q
 if np.any(p.sum(1)<=0) or not np.isfinite(p).all():return None
 # Wide signed-event sum: compact polynomial support is beneficial at large
 # totals; short direct-count grids keep the original small dense kernel.
 if N>=512 and R>=16 and N>4*Q:
  result=_v76_compact_signed_dp(p,N)
  if result is not None:return result
 p=p/p.sum(1,keepdims=True);pre=np.zeros((R+1,N+1));post=pre.copy();pre[0,0]=post[R,0]=1.
 for i in range(R):
  v=np.convolve(pre[i],p[i])[:N+1];vsum=v.sum()
  j=R-i-1;w=np.convolve(post[j+1],p[j])[:N+1];wsum=w.sum()
  if min(vsum,wsum)<1e-250:return _condition_nonnegative_columns(p,float(N))
  pre[i+1]=v/vsum;post[j]=w/wsum
 out=np.zeros_like(p)
 for i in range(R):
  if V75_OCC_SPEED_ENABLED:
   width=min(Q-1,N)+1
   band=_v76_total_band(pre,post,i,width)
   # Keep support/invalid negative behavior of reference.
   valid=p[i,:width]>0
   out[i,:width]=np.where(valid,p[i,:width]*band,0.)
  else:
   for k in np.flatnonzero(p[i,:min(Q-1,N)+1]>0):
    t=N-k;out[i,k]=p[i,k]*np.dot(pre[i,:t+1],post[i+1,t::-1])
 den=out.sum(1,keepdims=True)
 if np.any(den<1e-250):return _condition_nonnegative_columns(p,float(N))
 out/=den
 if abs(float((out@np.arange(Q)).sum())-N)>1e-7*max(1,N):return _condition_nonnegative_columns(p,float(N))
 return out

def _v76_transition_mass(q0,N0,N1,old,p,ln,lp):
 R=len(q0)
 if max(N0,N1) >= 12 and np.isfinite(p).all() and np.isfinite(ln).all() and np.isfinite(lp).all():
  # Every (old,new) pair has exactly one applicable sign. Evaluate only
  # the appropriate Poisson mass. A negative event is already required
  # in the departure normalizer; reuse it rather than exponentiating twice.
  # Keep the R x Qold x Nold shape for the old lexicographic sum order.
  Q0,Q1=N0+1,N1+1
  mx=max(N0,N1)
  lg=_V76_LOG_FACTORIAL if mx<_V76_LOG_FACTORIAL.size else np.array([math.lgamma(i+1) for i in range(mx+1)],float)
  w=np.empty((R,Q0,Q1),float)
  diag=np.arange(min(Q0,Q1))
  w[:,diag,diag]=p[:,diag,1]
  if N0:
   oi,mag=np.tril_indices(Q0,k=-1,m=N0)
   lam=np.maximum(ln,1.e-12)
   dep=np.zeros((R,Q0,N0),float)
   dep[:,oi,mag]=np.exp(np.clip(-lam[:,oi]+mag*np.log(lam)[:,oi]-lg[mag],-700.,0.))
   norm=np.maximum(dep.sum(-1),1.e-300)
   dest=oi-1-mag
   if N1<N0-1:
    ok=dest<=N1
    oi,mag,dest=oi[ok],mag[ok],dest[ok]
   w[:,oi,dest]=p[:,oi,0]*(dep[:,oi,mag]/norm[:,oi])
  if N1:
   oi,dest=np.triu_indices(Q0,k=1,m=Q1)
   mag=dest-oi-1
   lam=np.maximum(lp,1.e-12)
   w[:,oi,dest]=p[:,oi,2]*np.exp(np.clip(-lam[:,oi]+mag*np.log(lam)[:,oi]-lg[mag],-700.,0.))
  idx=(np.arange(Q1)[None,:]-np.arange(Q0)[:,None])+N0
  return q0[...,None]*w,idx
 d=np.arange(N1+1)[None,:]-np.arange(N0+1)[:,None];neg=d<0;pos=d>0;zero=d==0;K=np.maximum(np.abs(d)-1,0)
 # Negative event magnitude truncated to physical previous count, normalize
 # over all feasible departures (even if N1 truncates a subset of new states).
 mg=np.arange(1,N0+1);neg_norm=np.ones((R,N0+1))
 if N0>0:
  dep=np.exp(np.clip(log_poisson(mg[None,None,:]-1,ln[...,None]),-700.,0.))* (mg[None,None,:]<=old[...,None]);neg_norm=np.where(old>0,np.maximum(dep.sum(-1),1e-300),1.)
 wneg=np.exp(np.clip(log_poisson(K[None,:,:],ln[...,None]),-700.,0.))/neg_norm[...,None]
 wpos=np.exp(np.clip(log_poisson(K[None,:,:],lp[...,None]),-700.,0.));w=p[...,0,None]*wneg*neg[None,:,:]+p[...,1,None]*zero[None,:,:]+p[...,2,None]*wpos*pos[None,:,:]
 # Positive transitions beyond observed aggregate cannot be present in
 # conditioned state; no per-room cap. Exact signed likelihood lookup.
 j=q0[...,None]*w;idx=d+N0
 return j,idx

def transition_joint(prior,N0,N1,context,model,likelihood=None):
 """Approximate factorized previous count state; exact aggregate-constrained
 signed events then exact present-count marginals, variable support 0..N.
 """
 R=len(prior);N0=int(N0);N1=int(N1)
 if N1==0:return np.ones((R,1)),True
 q0=np.asarray(prior,float);assert q0.shape==(R,N0+1)
 old=np.broadcast_to(np.arange(N0+1)[None,:],(R,N0+1));base=np.broadcast_to(np.asarray(context)[:,None,:],(R,N0+1,context.shape[-1]));features=state_features(base,old);p,ln,lp=sign_rates(model,features)
 p=p.copy();p[:,0,0]=0.;p/=p.sum(-1,keepdims=True)
 j,idx=_v76_transition_mass(q0,N0,N1,old,p,ln,lp)
 if likelihood is not None:j*=np.asarray(likelihood)[:,idx]
 if N0:
  if V75_OCC_SPEED_ENABLED:
   # Directly aggregate each room's nonnegative cells by signed-event
   # index (room-local FP64). Small bands keep the original diagonal sum.
   if N0+N1>=16 and R <= N0+N1:
    bins=idx.ravel()
    ev=np.empty((R,N0+N1+1))
    for room in range(R):
     ev[room]=np.bincount(bins,weights=j[room].ravel(),minlength=ev.shape[1])
   else:
    ev=_v75_signed_event_sums(j,N0,N1)
  else:
   ev=np.zeros((R,N0+N1+1))
   for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)
  conditioned=fast_condition(ev,N1-N0+R*N0)
  if conditioned is not None:
   factor=np.divide(conditioned,ev,out=np.zeros_like(ev),where=ev>0);j=j*factor[:,idx]
 present=fast_condition(j.sum(1),N1)
 if present is None:return initial_dist(R,N1),False
 return present,True

def future_summary(prior,context,model):
 R,Q=prior.shape;N0=Q-1;old=np.broadcast_to(np.arange(Q)[None,:],(R,Q));base=np.broadcast_to(np.asarray(context)[:,None,:],(R,Q,context.shape[-1]));x=state_features(base,old);p,ln,lp=sign_rates(model,x);p=p.copy();p[:,0,0]=0.;p/=p.sum(-1,keepdims=True);en=np.zeros((R,Q));at0=np.zeros((R,Q));at0[:,0]=p[:,0,1]
 if N0>0:
  mg=np.arange(1,N0+1);a=np.exp(np.clip(log_poisson(mg[None,None,:]-1,ln[...,None]),-700.,0.))*(mg[None,None,:]<=old[...,None]);a=np.divide(a,a.sum(-1,keepdims=True),out=np.zeros_like(a),where=a.sum(-1,keepdims=True)>0);en=(a*mg[None,None,:]).sum(-1);at0[:,1:]=p[:,1:,0]*a[:,np.arange(1,Q),np.arange(N0)]
 mu=old+p[...,2]*(1.+lp)-p[...,0]*en;return (prior*at0).sum(1),(prior*mu).sum(1),prior[:,0]*at0[:,0]

class LearnedStateFilter:
 def __init__(self,artifact):self.art=artifact;self.features=FilterFeatures();self.reset()
 def reset(self):self.features.reset();self.p_lag=None;self.older_total=None;self.prev_total=None;self.older_context=None;self.prev_context=None
 def step_prepared(self,event,event_support,context,N,ok=True):
  if not ok:
   self.p_lag=None;self.older_total=self.prev_total=None;self.older_context=self.prev_context=None;return None
  N=int(round(N));R=len(event);actual_ok=True
  if self.prev_total is None:now=initial_dist(R,N);self.p_lag=now;self.prev_total=N;self.prev_context=context.copy()
  else:
   if self.older_total is None:previous=self.p_lag
   else:
    like=observation_likelihood(self.art['event_model'],event,event_support,self.older_total,self.prev_total,float(self.art['likelihood_strength']));previous,k=transition_joint(self.p_lag,self.older_total,self.prev_total,self.older_context,self.art['transition_model'],like);actual_ok=actual_ok and k
   now,k=transition_joint(previous,self.prev_total,N,self.prev_context,self.art['transition_model']);actual_ok=actual_ok and k
   self.p_lag=previous;self.older_total=self.prev_total;self.older_context=self.prev_context.copy();self.prev_total=N;self.prev_context=context.copy()
  pn=now[:,0];mu=now@np.arange(N+1);pa,fa,pj=future_summary(now,context,self.art['future_model']);return {'p0_raw':pn,'p_action_raw':pa,'p_joint_raw':pj,'count_now':mu,'count_action':fa,'conditioning_supported':actual_ok,'posterior':now}
 def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
  if reset:self.reset()
  e,s,c,N,ok=self.features.step(X,G,X_valid,G_valid,raw_schedule,reset=reset);v=self.step_prepared(e,s,c,N,ok);R=len(X);zeros=np.zeros(R,float)
  if v is None or not v['conditioning_supported']:
   return {'supported':False,'admit_vacant':np.zeros(R,bool),'p_vacant_now':zeros.copy(),'p_vacant_action':zeros.copy(),'p_joint_vacant':zeros.copy(),'p_vacant_now_count_distribution':zeros.copy(),'admission_score':zeros.copy(),'expected_count_now':zeros.copy(),'expected_count_action':zeros.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False}
  out=filter_predict(self.art,v,c,N);out['room_supported']=np.asarray(s,bool).copy();out['admit_vacant'] &= out['room_supported'];return out

def logit(p):return np.log(np.clip(p,1e-9,1-1e-9)/np.clip(1.-p,1e-9,1-1e-9))
def filter_predict(artifact,v,context,N):
 cal=artifact['calibration'];direct=[v72_calibrate(logit(v[k]),cal[z]) for k,z in [('p0_raw','vacant_now'),('p_action_raw','vacant_action'),('p_joint_raw','vacant_joint')]];pn,pa,pj=direct
 if N==0:pn=np.ones_like(pn)
 score=pj if artifact['admission_score_mode']=='direct_joint' else np.minimum(np.minimum(pn,pa),np.minimum(pj,v['p0_raw']))
 a=v72_admission(score,N,artifact['admission_threshold']);gb=float(N>0) # persistence reference, not a learned replacement
 op=float(v72_calibrate(logits_linear(artifact['opening_model'],np.mean(context,axis=0))[0],cal['opening_within_30m'])) if artifact.get('opening_model') else None
 return {'supported':True,'admit_vacant':a,'p_vacant_now':pn,'p_vacant_action':pa,'p_joint_vacant':pj,'p_vacant_now_count_distribution':v['p0_raw'],'admission_score':score,'expected_count_now':v['count_now'],'expected_count_action':v['count_action'],'p_building_occupied_action':gb,'p_opening_within_30m':op,'opening_applicable':bool(N==0),'opening_deployment_enabled':False}


"""Cross-fitted learned reliability of variable-support occupancy filtering.
Only public causal raw features and inferred posterior/transition state enter.
Rejection score is distinct from calibrated room count and vacancy forecasts.
"""

RELIABILITY_FORMAT='v72-filter-cross-fitted-reliability-v1'
EVENT_FIELDS=['centered_residual','raw_residual','stable','temperature_delta','gain',
              'memory','prediction_sigma','observed_power','pending_power','last_power']
RELIABILITY_NAMES=tuple([
 'raw_p_vacant_now','raw_p_vacant_action','raw_p_joint_vacancy',
 'logit_now','logit_action','logit_joint','expected_count_now','expected_count_action',
 'posterior_std','posterior_entropy','normalized_entropy','effective_support',
 'posterior_mode_probability','posterior_positive_count_tail_gt1','relative_vacancy_score',
 'relative_count_mean','aggregate_marginal_error_per_room','aggregate_reserve_per_room',
 'observation_p_departure','observation_p_same','observation_p_arrival','observation_entropy',
 'transition_p_departure','transition_p_same','transition_p_arrival','obs_transition_JS',
 'previous_posterior_count_mean','previous_posterior_vacant','lag_revision_mean_change',
 'lag_revision_vacancy_change','lag_state_valid','event_valid','elapsed_since_valid_observation',
 'elapsed_since_stable_observation','elapsed_since_aggregate_change',
 'public_headcount_per_room','public_headcount_delta_per_room','public_peak_per_room',
 'public_elapsed_empty','public_elapsed_active','raw_schedule_now','raw_schedule_soon',
 'relative_public_area', 'centered_3pt_innovation','raw_3pt_innovation',
 'centered_3pt_valid','raw_3pt_valid'] + EVENT_FIELDS + [x+'_valid' for x in EVENT_FIELDS])

def entropy(p):
 return -np.sum(np.where(p>0,p*np.log(np.maximum(p,1e-300)),0.),axis=-1)

class ReliabilityFeatures:
 def __init__(self):self.reset()
 def reset(self):self.R=None;self.since_valid=None;self.since_stable=None;self.since_aggregate_change=0;self.prev_total=None
 def step(self,model,event,es,ct,N,ok=True):
  """Advance primary filter once; extract reliability features without labels."""
  R=len(event)
  if self.R!=R:self.reset();self.R=R;self.since_valid=np.zeros(R,int);self.since_stable=np.zeros(R,int)
  if not ok:
   v=model.step_prepared(event,es,ct,N,False);self.reset();return v,None
  event=np.asarray(event,float);es=np.asarray(es,bool);ct=np.asarray(ct,float);N=int(round(N))
  stable=es&(event[:,2]>.5)&(event[:,len(EVENT_ROOM)+2]>.5)
  self.since_valid=np.where(es,0,self.since_valid+1);self.since_stable=np.where(stable,0,self.since_stable+1)
  self.since_aggregate_change=0 if self.prev_total is None or self.prev_total!=N else self.since_aggregate_change+1;self.prev_total=N
  qold=model.p_lag;co=model.older_context;tprior=np.zeros((R,3));tprior[:,1]=1.;oldmean=np.zeros(R);oldp0=np.ones(R);lagvalid=np.zeros(R)
  if qold is not None and co is not None:
   Q=qold.shape[1];old=np.broadcast_to(np.arange(Q)[None,:],(R,Q));base=np.broadcast_to(np.asarray(co)[:,None,:],(R,Q,co.shape[-1]));pr=sign_prob(model.art['transition_model'],state_features(base,old));pr=pr.copy();pr[:,0,0]=0.;pr/=pr.sum(-1,keepdims=True)
   tprior=np.sum(qold[...,None]*pr,axis=1);oldmean=qold@np.arange(Q);oldp0=qold[:,0];lagvalid[:]=1.
  obs=sign_prob(model.art['event_model'],event);prior=np.asarray(model.art['event_model']['weighted_sign_prior'])
  # Prior-adjusted likelihood compared to latent-state transition prediction.
  obs=obs/np.maximum(prior[None,:],1e-12);obs/=obs.sum(1,keepdims=True);obs=np.where(es[:,None],obs,tprior)
  js=entropy(.5*(obs+tprior))-.5*(entropy(obs)+entropy(tprior))
  v=model.step_prepared(event,es,ct,N,True)
  if v is None or not v['conditioning_supported']:return v,None
  p=np.asarray(v['posterior']);k=np.arange(p.shape[1]);pn=v['p0_raw'];pa=v['p_action_raw'];pj=v['p_joint_raw'];mu=v['count_now'];fu=v['count_action'];h=entropy(p)
  lag_delta=np.zeros(R);lagp_delta=np.zeros(R)
  if qold is not None and co is not None and model.p_lag is not None:
   lag_delta=(model.p_lag@np.arange(model.p_lag.shape[1]))-oldmean;lagp_delta=model.p_lag[:,0]-oldp0
  F=np.column_stack([pn,pa,pj,logit(pn),logit(pa),logit(pj),mu,fu,
   np.sqrt(np.maximum(p@(k*k)-mu*mu,0.)),h,h/max(np.log(N+1),1.),np.exp(h),p.max(1),p[:,2:].sum(1),
   pj-np.median(pj),mu-np.median(mu),np.full(R,abs(mu.sum()-N)/R),np.full(R,N/R),
   obs,entropy(obs),tprior,js,oldmean,oldp0,lag_delta,lagp_delta,lagvalid,es,
   np.log1p(self.since_valid),np.log1p(self.since_stable),np.full(R,np.log1p(self.since_aggregate_change)),
   ct[:,[6,7,8,9,10,4,5,12]],event[:,-4:],event[:,:10],event[:,len(EVENT_ROOM):len(EVENT_ROOM)+10]])
  if F.shape!=(R,len(RELIABILITY_NAMES)) or not np.isfinite(F).all():raise ValueError('reliability feature shape/finite mismatch')
  return v,F.astype(np.float32)

def reliability_score(artifact,F):
 return v72_calibrate(logits_linear(artifact['reliability_model'],F)[...,0],artifact['reliability_calibration'])

class V72ReliabilityInference:
 def __init__(self,artifact):
  if artifact['format']!=RELIABILITY_FORMAT or artifact['base_filter']['format']!=V72_FILTER_FORMAT or tuple(artifact['reliability_feature_names'])!=RELIABILITY_NAMES:raise ValueError('reliability artifact schema')
  self.art=artifact;self.base=LearnedStateFilter(artifact['base_filter']);self.rf=ReliabilityFeatures()
 def reset(self):self.base.reset();self.rf.reset()
 def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
  if reset:self.reset()
  e,s,c,N,ok=self.base.features.step(X,G,X_valid,G_valid,raw_schedule,reset=reset);v,F=self.rf.step(self.base,e,s,c,N,ok);R=len(X)
  if F is None:
   z=np.zeros(R,float);return {'supported':False,'admit_vacant':np.zeros(R,bool),'p_vacant_now':z.copy(),'p_vacant_action':z.copy(),'p_joint_vacant':z.copy(),'p_vacant_now_count_distribution':z.copy(),'admission_score':z.copy(),'expected_count_now':z.copy(),'expected_count_action':z.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False}
  out=filter_predict(self.art['base_filter'],v,c,N);score=reliability_score(self.art,F);out['admission_score']=score;out['room_supported']=np.asarray(s,bool).copy();out['admit_vacant']=v72_admission(score,N,self.art['admission_threshold'],True)&out['room_supported'];return out


"""Bounded runtime wrapper for the final V72 research replacement.

The variable-support count model does not infer a maximum room occupancy.
Only projected numerical workload and actual public validity can abstain.
The resource envelope is an engineering implementation constraint, not a
building/city/occupancy parameter. No learned probability is clipped to fit it.
"""

FINAL_RESOURCE_LIMITS={'estimated_peak_working_bytes':256*1024*1024,
                       'estimated_signed_conditioning_work':2_000_000_000}

def transition_work(R,N0,N1):
    """Integer-only conservative shape/work bound before any count allocation.

    Include old-count departure normalization, two joint tensors, the signed
    bin mask scan, signed/present dynamic programming (including tilted
    fallback), and linear feature state. Constants bound simultaneous array
    families conservatively, not an observed byte or FLOP measurement.
    """
    R,N0,N1=int(R),int(N0),int(N1)
    Q=N0+N1+1;target=max(0,N1-N0+R*N0)
    pairs=(N0+1)*(N1+1);departure=(N0+1)*N0
    count_state=R*(N0+N1+2)
    bytes_est=8*(32*R*pairs+24*R*departure+8*(R+1)*(target+1)+8*(R+1)*(N1+1)+12*R*Q+96*count_state)
    # The per-signed-bin boolean indexing loop scans the whole count-pair
    # table for each k, even when only a few pair entries have that delta.
    signed_scan=(1+2*R)*Q*pairs
    signed_dp=8*R*Q*(target+1)+128*R*Q
    present_dp=8*R*(N1+1)*(N1+1)+128*R*(N1+1)
    work=signed_scan+signed_dp+present_dp+40*R*pairs+40*R*departure+96*count_state
    return bytes_est,work

def initial_and_future_work(R,N):
    """Guard posterior initialization and current-count future summary.

    future_summary normalizes truncated departures on a dense
    [R,N+1,N] array even after a tiny previous→huge current-count jump.
    """
    R,N=int(R),int(N);Q=N+1
    square=R*Q*N
    return 8*(24*square+96*R*Q+4*Q),40*square+96*R*Q

def resource_envelope(model,R,N,limits=FINAL_RESOURCE_LIMITS):
    """Evaluate every actual and prospective shape before count allocation."""
    R=int(R)
    if R<1 or not v72_valid_total(N):
        return False,{'reason':'invalid_public_total_or_geometry','estimated_peak_working_bytes':None,'estimated_signed_conditioning_work':None}
    N=int(round(N));pairs=[]
    if model.prev_total is not None:pairs.append((int(model.prev_total),N))
    if model.older_total is not None and model.prev_total is not None:pairs.append((int(model.older_total),int(model.prev_total)))
    # Always include the prospective same-total support, not only after
    # reset: a large upward jump can have a small old×new transition but
    # huge current-count future/next-state arrays.
    pairs.append((N,N))
    stats=[transition_work(R,a,b) for a,b in pairs]
    stats.append(initial_and_future_work(R,N))
    # Sum per-phase estimates instead of assuming no overlap between live
    # posterior/history/work arrays. Deliberately conservative envelope.
    peak=sum(x[0] for x in stats);work=sum(x[1] for x in stats)
    ok=peak<=limits['estimated_peak_working_bytes'] and work<=limits['estimated_signed_conditioning_work']
    return ok,{'reason':'supported' if ok else 'numerical_resource_envelope','estimated_peak_working_bytes':peak,'estimated_signed_conditioning_work':work}

def guarded_reliability_step(model,features,event,es,ct,N,ok,limits=FINAL_RESOURCE_LIMITS):
    # A rejected frame must not leave the prior posterior or event history
    # in the physical model: the next supported frame is a fresh sequence.
    if not ok:
        model.reset();features.reset()
        return None,None,{'reason':'invalid_public_observation','estimated_peak_working_bytes':None,'estimated_signed_conditioning_work':None}
    ready,resource=resource_envelope(model,len(event),N,limits)
    if not ready:
        model.reset();features.reset()
        return None,None,resource
    v,x=features.step(model,event,es,ct,N,True)
    if x is None:
        model.reset();features.reset()
        resource={**resource,'reason':'numerical_conditioning_failed'}
    return v,x,resource

class V72FinalReliabilityInference(V72ReliabilityInference):
    """Same actor API as the earlier frozen learned reliability model.
    Admission branch is selected on FIT only and immutable after calibration.
    """
    def __init__(self,artifact):
        super().__init__(artifact)
        if artifact.get('resource_limits')!=FINAL_RESOURCE_LIMITS or artifact.get('selected_admission') not in ('reliability','primary'):
            raise ValueError('final V72 runtime/protocol mismatch')
    def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
        if reset:self.reset()
        e,s,c,N,ok=self.base.features.step(X,G,X_valid,G_valid,raw_schedule,reset=reset)
        v,F,resource=guarded_reliability_step(self.base,self.rf,e,s,c,N,ok,self.art['resource_limits']);R=len(X)
        if F is None:
            z=np.zeros(R,float)
            return {'supported':False,'admit_vacant':np.zeros(R,bool),'p_vacant_now':z.copy(),'p_vacant_action':z.copy(),'p_joint_vacant':z.copy(),'p_vacant_now_count_distribution':z.copy(),'admission_score':z.copy(),'expected_count_now':z.copy(),'expected_count_action':z.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False,'resource_diagnostic':resource}
        p=filter_predict(self.art['base_filter'],v,c,N)
        score=reliability_score(self.art,F) if self.art['selected_admission']=='reliability' else p['admission_score']
        p['admission_score']=score;p['room_supported']=np.asarray(s,bool).copy()
        p['admit_vacant']=v72_admission(score,N,self.art['admission_threshold'],True)&p['room_supported'];p['resource_diagnostic']=resource;return p







import json,gzip,base64
V72_ARTIFACT=json.loads(gzip.decompress(base64.b85decode('ABzY8000000t4-x+j1Srk!Ak{&mb-19#Nk#uk$FA!482#5-kv*0btc=Wcv5nYeyVhhy$wFVo9=TmbzL(B9WI!55I2T{<o9&H@Ba5_b0!c{MzE1_m@}q``b6?w>Nip`r-b5fAQvae|5QgcX@Sr|JOIahLh8iCkM{n?|1iKZue)`yHESOlVARHa=ZKO?DN^LyYt=k{n_=+Z=C=1(C+;H^5**C=zrZ@>Y#sj{#PBny7_Q<_`CVPAO2we=s(a;`~UNKf3C+nJHPqzaHp>hKK$wDn>)SM<<0Hc-TlS0pZC}Iw>O`;^EK;mb@_kw*N+GH@89c!m%r}M?!J8fd~<vM?2kX)T<p(2-`>1itMTlY`d^p+%lRz#yUVMy5BF>RcK*$J?X$b{o7?@<U(7%GwBPaYyAL03_aAom`?F8G+Ygu5yQ{PP?JalM-=5vx+<ba=&h7qgf2&J8`Q^<!4((VAt@y?M^X`^!_To2p`i3tK?rv`{f8AYub^LLK?r(S3yy%N-Kl{bH^s{5nu6*|7SO4pOvyiv@UoUUI+?_qH=(ANh^7|=aNXqWR8Na^cYMg&|{&9ExVgL274(tEyw|Dm}qaN%MN!kCpw|uUju6CdABp`Q}*XQe;vnR{);tXBu-PQh^r#ybSho|`b<=xfg`Ps+)?qa_3lW+OrcNhDs``wW<KJRybIdb@L^ZlpKQ(m7R-dWh!?z}tyxWD+K=YQPB4~On<<|aN!?7GhGcE8i%b1mBbR@Y0P@6Rr;uWue+o{PLV`0Vt<S|83l{QPi|B>eK?iv@>sp8PnM8#&YK?Qf@M@&f7DhutOj`n3OabNkmRKo^%*5c(1yKJ6YPT(|gq^V|NGbN1I4m)9R2e!kk>-9P;B;(?w$`ip~077jnYc*KX_@SqPr%*TEB@#}|v_{H-_e?0%`3p^Zse2sPJ&(D=QdhP1um%p8Oul@3;?QI-6)UEcAN~)=jbn0W<2(^wldLJWKj<v0)G)7EYNo~ugZ_3*~TFN2la7nqHzKL(Q62jI-%%hYrws`ucy^X!5l1B(Fw2{JT(6xGxqt)7L89DjL$T^3ebjO%$)(u1JE!DO)o!N8Jwe%1n_ozSBV}+bk;lZ|1d(V9fo30SMo+G?X+Zd@0{S!lJk<&(qTaPWo(vxnjBZ)r>xs94ajG;F!roU{hZ$0br`?mSjgRWgi&q04)Ld&P+ZH>8TDRL-%(<ATSg!cGeEsWfvF2obZ-nSA<&fI$2ijI{nB|ZPvijL`#IjuH*0Ug#~)$F^ro@&s+pta1kuq0d52VnX2e|j^0F<vb9rWMe8Zrj*$@Odrft>)TNDn)<8OX!SkYaz#?RT+L-Erd?gvTwl;q4lczN8e(^K6un^i$&kKuu?H>B?o<YAJ(VXv<7-yeK389po5S9<TQ>R(x0;OWmGMZzOLR)OQAFQ44d9Q=aD2U#}|{^wxJi36ofJ)kvdQEsTJ0{4}FXheT(#V^rG+Bw#w4yWC_sAAybmpk+$5ub}8!~`nl-iPB~fsXdNW!wV%GJZ(HDd=>}a7IqLq6KBHGbpD>jzM}5$kTd@%Qo@JPS97gK3<`hP068qp!yw$>zr;%#US`NN~7NKtXj9G8oLs&O2lGz~9m%wbTW&XObpMoAsFC$q&7Ag;?J8elDC(Vy4$*B?_y^20*<vd-mrC18D6FYJleJmsBTGf~(#&sM$@Atj(f9Rn<qrNY!33FsiO6>ICe0~-*^(^HjrItd{=3*nIk&CumuHGs-6!fRMl$JM2aY!pf$zPRLsX?Djs;lN+Py5@Nq@T3cvNqk85S5@msggV-iw(u0ID$5Ji`+r`-72I?GiaMie`RZ_Bz+`Jr&p+(L?v)6Wc^)`7L%~*JyNiu3DTZj%2~R5tI4O8(p%C0*GY3%<)W)eUsr7x*?^F&8%Hd9qf#W85>vzmMW&@lU0Pc&g$iLaciu-YE%7WVZrN&DdRto}G@Y-F&0j}u+=EW6$akIUTsu!1P=+QJDY~hI(7!SPQcPNdsgz|@^p>(037y;X;h;6MK9<Z%>Q;RIHasNSFIao)`r5wQE`4-%468hJWmzv>R$C$PESdcg^;)upQTLg;J4Z=Gk-~`DjlLSMrk|w_v>Byfy$Xka*{ZQs{gISyk)G#CN0(;ed|jvwYuY1gh7`y^N|kDlOFpcgv<iA6nPRDUX}80QOF=iOHpyebWb@)hnn;V5T1~u_S5jgk)uMX^l&n`xnil~<8j3Vdn|BUawv60JEPA)`)vv2eXV<I8tv`7~y*27MNbBf9WllL=x<tBJtE5-gYq6eMV;L(+Pc54?g&(LjE;-m|VTz+PGFCRo)XCoZG+s=vAmNtLt!Nv6S-rnxLVkc&B6q!^ybbL#86mWz#IzL-b;&|us{~%@*hx=6*f;)_W;nmuzn5zG6YDF7NV*lFtf)UruPl$W0zQG3!kaKADOn7Mq*eZi6}8N_7F9YFV_xHQrbd)N%BPYOBl+-3=&NZb$lhtkN}>C2v&1n-l1F8w^?M(cSZEETBJ_2&c>Z%)imt!a_G()|;dqNkoQ5P3QPchB<77#+w7<-Rys~6HFO8?Of;=_J)xfXf%%-C{OIxZo#D#--vn`R$kdi8;`4#nq`owzWD6^pd>0`Q~UWJ`0CAx9R{#H(zwwY9??3MJE-6ow|xfAMc!yy`RzPjXzy(w8uQWzG3s_%&7m~ls>Onf5FUam4v71dnUU+V$&y(MoOo{}x=(DP_dN+PwKk|G~OMP+;(J$&8Pn@6by>GCQ|DPPKZNg^+Y2bHLu7s~n)awDXaw6`+eRJG*mIx^CH7yPwt3IWPM?v31OX%ZY;E-CLr8!>CMNyEyks}fiAwNBDUkb<*knO-?MeW?xID8IVvsxtp|8g9uCSCxg*r^Z45#xiRKFkAXZ|GiY}kQB%(mhIEu#>1_oWU{uh1VZw+$;0%<)K3yU$ul}8ZgXLhyf<B8lY5AlX(gd=7YPfr4>rPzDa+D5(nxv^JuKT{u4_u0o)L9Mz@f+bo|TzmF84{_NA9^y_;OnlvZV9bPg3mjOw6zRC~aYB8@<~SDhah*T>Xo=F7vUpM$#b(M?K=h&kIQ7q3tF95*Qt~ozOm%lwc~ed@~yYT~bcHyl;Fte5!e?>=lu>uO)50ymIFEy#K%Rs3hZikN#Pz_L7MEeE<1g`c`qI-dK?zaYxsN4d`Npws%fMN;~rh_r%x=mvtzWzdsLi&lUT=o4+R5-JSd*n_mMSx>i$rU3T&G<lV_Hm^19FG)F>^^`)KZbAC^MrO$tQqH7cxJ?z1?VtrCGU-oC8F7NIL!2Mt+zr5dF-R<=ly9@t9Vf_8a+x^|go2v_MLxdqEmaQ73N_6+#-TrK5WqHPD$=a*^?)G|r@#fdv?IpQ|H!DYZ$l^L#I}=zB5&hlehwEpNJ?^2lVZnqbs6zEx<ApL^S1c*Y4NtM_@pOj#9(kfG6yEIWIB=ISt1~LMn<zaJ@mrEDSH<K=S4xQyt~&rFn$iYQXs)|@m*|HLBOGuu<W`hvO%#5~%u5)ghjKf9A|DCYQ$|P;XT`|+m~KMYFV7rRYpc_&$mBL?<IC7Mu+b0lI|!(VRR?d8(Ew7FvTd<ygL}skCh1+4pE~@2vLL#&<U?9-*g=09K*)@hpNGEl&{M&bF_OcQmLA<u`HCndoN_s<)c16P(97~g^{p#TQ<w*3&6DhD#K<Z3K7Qs5(&bx*PMq5jwK0#z&7rOAyA+v%m3Rp0<y??8AV8KmosS@|M*)5(wotesA01H`lD$e?MZlo{I4{s}G!mYxc9V9556*X%NJ?n&ytNzax?jMblBtsZCq9`D)kYYoP*K)9YLyf_eCuQ#$B!XgQkbZF#<*TQVmf#b1uSLmOkJAjsF2#znzVx>qn`u2S}s>>I=rqNaUv86C;%nSIy^MdM$l4g>C5zGxI%RNNZh5*u+^VJ|IZ(?*Rhc&Bkw1Ncq6!bZCgnM8lRW68Uf#u=&H{}221~^P;ec__f$CCochwW^ZJT%=EzH-yk#Qfxiyk=1Zj<YM#_&8EzQeqw0Gp~DLP+brvOR5PsOD{9%tfC8%P1}XcE1KJ(^-Jy}C7Bli(Fi`;BuqyzhpoiDW8xt93iF!U`T`)1?gB+}_$LgLRRDAeY<vlJbh{8Dvc47fai(mzL+M&?}H?)hP#6U_&{|OtR^D4sXq)DVPZ4)MTsvhiGkurOrwX{E6WB<HsGc%PqB*rT>e*og$I`+IEm2NDCK*&}38;ARO|kIBC*XBN7XeOZZ){_9O#{x1(rCUlpyH+saT_(^7GeUYsew78EZx1ugP<kVhwr62g~sY9{I|{##PCO)ej<OPoPD7uMfM!Q*Y!=`N9r3bjx;Aq$D>l<6T(lfR?QTgfxAQRF8Pm_#ygM@}L^rC%zh)EZKhaqOxUE(%6AZ78YcR{gx%u;jWF@L+75vXP3{-cO1LNndeRCK*vs>5Wz4VHFVSI<gxIV)3VD#)k0GNw=u)Fn({2<(vOLeh)38Y*2L_11qFwQxHwAW7a#!k5h<2N!8%gC-o79<}D&6^IeXdrO1C^9~Gx3XVaXhBn6{yL70*i=J3vhAwzL)wtG-!o>F$a;YR2;ebzSQwGi=<rp0b9Jt+@E20Gz65aCsOuQSCd2U!{iTUxx@e9M6gis9#y(n`IMRzp^jCGyBw8)-vAMrmVxtd$bnoU_^xmi{0J+8R}UiypGhys=_^N(=J18nq_pZzI(%DesXLla^IxQy5Po6AxRjHfExrmLOMdkpCN0CVtF^*G;6f<*7LB6%VQAK&~`8#YfR=)+&>28d<caMRCfP`cieApl{E+IA^YnSe-`J?wsi)d`&Xl6gzd9nQSH#!Iov!%90Z_g;s<VOU7t=l_X28lE2eKYExpnNG5eGh?GT|DfpKs$&e?4QMqs=B>fhWP<<iZAoKTW=2UeGaxY6q(bZW6iM$Ma%ynd3)ma{}FzD5_f&B_NpL#|zk&;_qKk35{OtapI9B=;bY)3hV2}f9;oEl;I1CAx?U=m2DZ_})aY%@tM^B~QnErZkQ{Jg|i%DGdgmIez)GPh*C^y2K$Kr%Dn!IFeXh457tL&8*-7ocU8_Ldi*)zmXM&X6lJoI}M7EU(z&Cj~6sB27ESbkb~lq+6rDx5P;f2Q^Ioit0^}6F(i9KyE#tz$jN&Z>~bEgdz~xf!5pc^LQMEAl3f2{xhTwbQ38Y5|GqcBDJH_h_DZQ6JC$4?i{aPqe%c<H>fUV=;B1!88=?fSZA47qMDHWMxnURKUH*-SwKbP`eN<0AjLyorc7cd*m8E~=g~j*=#pkMmCO~H+%YpIL}~gtMoDv?MMKGFB6%TI1ERvxBg@gLD+YXj=WdRkCjHU?JPhg+PJc&=gmTOZ4med9s~MaEvYyia1M}pBNuX#pw`G}@jv8t~q-2pxTbn?(OOLP3uK!4uarQuVWcm9Y&%ardmCZ@2fU(!Uw7Bc6)<~|(L?{AJ$4=8aDMC(oWF3v)rYerEC*kZ<CU?Gw!d#(FRZ%u`<MGawIte~ouQQ#izfE!p6f6PDn3h7DWK@^(NGEU8mCNi{%zzw3ZPoEpdjDN}1$U-XZK??`w&rhaE3zD0!xY(f_OV<HG?8p;cg#3e#!42ukx5L_iqoOjhCn9|s{Li=4Yx{tO+Ggf3biuV3mX-BJ7i;3nmTTCp`uxciP}=sln!L~3x8sGR3wD&m=>&HKYH35mm~>~<nibgwWD3iC)*PUOVAp65!(^UfraO`(r^J>I}x2iu5+VO>AfIFpJJ;5dH`YF2VK%tM6nquv@P8tC#T5{H9d^hrv0=Lhocj>g)c32+R=oy{vijQQRy8wX+)`9DdO~vhoXp8BoZCb2zXC&5ctq?en|3f^?P3P&!;$Bc&0>BVC{%2TrrRlq4WZrX)N$kp{yfImca~cvu2p`M(8UEmO&{_%><H^8}Jw4BQvjQ^bzj4+&>AbcNPc-Nn^mzqrNjkJFN=tuaSBy-74Eh0ht14B2YVeqFhJ<J!+3~r421n@GYlKTU4)0sXXIF7QMZGT{mM3W&*7MtI*p~sn$b#rw(ibei*x6w$OVBiv_r%Q}xdiE9fL`Btq2_c7rG7+%~zXa=bS7^VC;A5C3ZqPq|i*A)VKpB%e|o0B&Ufd=id6R>HMNasu@W!juJ@*r;>kw`@&rIH1Slr%KM`K$HzHe3J{I(~>kZnUzier0uY7t=#}XO3K^u<tiI^I}(cH3U%l0biImYlby&UY-TAzPoX<&#|_dQvQP4?fZ&3|ZNOTqfjtH2ZqV~cnXC$eA`tB|q8bGwIUhX>%K@afRLX<_)R7-s@4B(=?eyj0$^pqde8oukPFmN9Td+siC#?6@XF8(;L6r?O7-s3fKpdu5Hpb|%*7_m@XFwN7Cyt*|{U5WD^kvyHwHWWx<ukv2ZpKq0D3^Pa4K$6^=`wgC7t!bE?tJ1VX_rbzDra(2zg9>@ShB<-fIGk=1EqnHnX)n@Et^98LMddMiS7z;s7r=OzpNT$BiSrjRb))$J%b0fz9M##jN7s>FHR&w0}^hdtW7Fm!fkuXs1tBU`Wt&-0~m>OZrV%QwsRXr8P5pBST?jyi=~jPY+zW}s5a$X7^o*zdg-FF(2JGu1ne8j{Zk~5ix~^7!{7x9{zv{p4r1Q*=>w2R$yXWuwMRnCrI$%dN`cD3PdFReD+PqHL_lsh81nCVPkCoxPy)uM0m+l@t@dgX*}?>@Py1>rTDg9m^q30`!2pa-$vFcwr=nKI+{(B(5^L~cB!%aT5AC96m>4BPr*83vT-29UTb3%4h7Ac>m#4bTlACi|piA{Hu-9*#S;-Jqe7Benh8N(k%OFLb)S<6Jc6Gy7q`o%+!I7?y!42^DW;UPf=m1Jg1Q=%_Gm<SODAfO;aL^ZoOwm6*CkDMFvTgKUP^H(ip_dlW>F3cu^5~Ri+F3~0_F`;Pp7`%h>U$eAF^kAGNwkaxKs!ey8}=h6`8iH~9X(C{Q0d+jz+ENwt~6=$R0#-X1r%#oz7$0_V3ZQkG4aZS_&)&*-mnsRSs)xS?JbEkHFqZk491P%QK^4Uh<U{Q@3NHStSip~%7nI_78<2Dm+J`NS~vO<+-o~}9>G4)#)e}F%yLFx8At(jetKNW#EXNg)zT4gp{XVmw36gwb2L{q{2q$?<f?(q)l%hc8osDoqyZWhJm;9Z1#D^|Rj1b@gV28p@V{xh=))8GQfP1}`^t&I&|N-c!7`+Y7LkMzsYvGaKYBj6PS~<UtP4(K_C$dui5vm!pWIm?i3eiY+)~%)u9VLsHM_aaPJLvG6)jY{F-26`Bix5VZX!}mBdfGTS1w?l$!A2czH*+TCvD_H3=lB5M%HFP+Ta8Eb4sy1b8=9@$=Ww{tR&aaK9bSX)uO#8qs6OK480^#)@>Ei!OJ9i27%qXTpZ~@0R0Ybvi-CXPsC83dbfp6u^M^*!;kUpq{t%<Hq8q_`(Jq+stJ5x`P>vpo5fW^kJ^%wCj<!LdtUGbk~zHX)FwI-E6D*eAKxk}$Vrhq*)Zu@r-*2%p?kAXd>Q>~!1HPR3i2Fk{rl<3HT~r@X@A;%xW2sqa<PAc0G@3J^51mTK~BKcaaR@%p^=+IpX;!rBui5Z6&=H%R?uTKFwm65!xei<iX?zCQ{l+^bM{oFvzNF7Xk?r9W;wbwx#2)@)i!Nxrv-O7wnCfuP?je;Y;{Om#ABzqAVr6rUIcVu8nYDMDs8`=LYSO8e|Y(6Zs1GqOr7x|X@~~QcYyM4v;B$;9f?3KO<YCvO#NKqRE@Nl;9op;)P+o!OyyVLAu{bh4}IsMCqjv54i;g#4>T(RJ8DGuTV5uCRzrF(X}TDzKG*1FR`4q?hpcaY^~{X|j^ZW#1|LVx{ft|rueAX{!N}uZ?PUsWq7fOGk~R$kr5)J|c}S_wyz+wEW_JweRDz3kz@O2HncYOt3eq;wBp}+1jFm1)3#bXET<6gN26ScxIy7^3n#3vd%tr3xXKs#=GCf6lWEq}iowTWkgEn3#EblZ>)~#-PaH@K&txdX(My3vUWMSwcmQ0Q!ZYSM|tLcRXvf;cpZ8--xrZ$j^OoMDi-`Y<p|1sM`#w>S56c8?GwO`*x;96u^C@T<<PSs9|IyLva*Vfk;+~7E<;AYX~hZd(kDHjHf+&Lel7+}4WpuxQW)E<Nz-wIzIy`09vuz_#PiZ>Jwv<ctUZX@9V=AIt^^#ni`3W;E<sk7jC{7fkTU~H|^w@cgM;i&vqU|OjVQcayfeOLQGlhOmPauDJS+);5LNa6G-@3J1cCxy#}W7j2t`E6z*s0XhRa3<H>Kqj*kKjrhs2zCQ_H1$x$DLQuE)PwTl3&C@)2V`ZT2}zRS_`c-dX^Wp?dlkXB?Ex&Ou3*0cG$`l*xrk-9pC`~>SPIxJLYWQZ&Hc`%TNtyC8q^4`j!u)OxsdNQ82N(yZg`XvI4H|g%|+2^&nAm4zeVafX)~5mt7!=;)kp0?@GrPg$IhA=E*>v}8(zS^P6<9HcXm?tnUKgFjhzMU(p^!}u94~oD^EM5k&f^a(8#MrsW@ClpoU(8lNi$NbvC}rpf<Q*jOHJ${V0&<;fqL1kszGzyuQ5DneGp#$uLC+x0N>uEkkp7HBbyB0BJYPPWT@=Ya@>lG4`GAfSEZ*4ccTTse?%i0)b68a*9QrG&A(z4+2xIS`1UyX<f81U?DmvyV<HhDoCptaVVs!7fT8HORj@!4`D_X^sNJ-g{z=U^;zsx%QXSpJNZbCoP`rk8v+(w3b6UUnZg%UKKTdMdv@w2FwmZmEp2U<%B9+&X91{g$fP22*%v!sv^2~Js`J{C%?+Z8)vo~&K&8P!iWz=}9|i1nDWpM^LBsTT;1tkC43xry|3{nrKN(PS>NImttPQnR>5xX3hJ3#?)48yvWQz6RLudc&W_Aa-2qYyVEniHbJUNgu$l#__r!yuyNCgsSQk$uogFu$CP}Yfn-NJ&x%L(G^=qr=eug6cLr%n2WUP4*cHnV8DDlh`zV{p&RbvIs(Y{UovkY}od`WB_)0$z01agaHXHrf_riflj+*rso6>9jr>QVau#L{*!i{h&`~4v=7cvF!CYkWlbWa!E;<qcYqBu_5joFgZXdeY^zZ+NrM8>IyhSqPo7ahYH=m5z>F4Z8m}Ph9a@VV66DuHst|^3+W4}aJGr#(|@^))@V3dz>W>I#eS$HX39i&)739M4rp2;wVYwdCbS1SJ+fqz+rgiP5Cp_^a<VDEcCvS=UaJ6b+`wp+bqt*00A1Tx`_MYphP(A92LS{lpk(x>9sEk0d>4**lQ9Q<b@VAl2HZn(I~rg<p#X&B5)!(VK?=B*pXhMPD1EM+_HXE${CWJ}d;C%QD=pM<p-{mhN&kd|R@SasP%i07AnWv!B3sKn)qZqM7xO_kTl>bzl?n&xT-h$tmW!Gp;YX8sMO5?bT!Gul84!CGz1IT|1BMdRu|kI!4y|!AY$z|<c-h1&Im-R8WId<FBNNTog<aBi$*b1^WF#$jKu`$U*KUiZ*q|+&h^8Mu)6X<Wz0u@5c<j~iM@$U07tOa|7@r(1Y%s!^sa2$JQN%LW1VxkbLQhRE5N;an<aGtwL?`s$>g}uhYP{B!$`f1yTGHWm!Jh*DAG_gzm($X{!TUjz-M6<VgfW>e3z|@u7!WdN02ZV>wnL~Kz+1r0wbACWts*pD+D7$1;C?Pkq&?@Bl0?yvtkl{t86Fn-<RBrpG0|FG+JHiPrKqq_opNn3mGr97xEuR&T&UeiurbXCVBzs|>DYq3k&HEko#hW1i8YY@1UJi*gNh&u)ynPAWLvDW0{ty*5+=|qEEPZ|ZmaGkUO{=&79$&wOy@TbQvab7j#$I&WIsjp|A#FzyV;yq@#cWB$IhYY@}T-^vTd`R{^SBwgpWMM;qdb+3PqG|s!_R!8D7uwbuGjkEtscM7eCJKK3=|mAd7~61=tN?GS&sR>h$D5Z+)?cNp;U@_qShQaCxA2K2}sgMMU^dO?;|NGpkw@!&5LV3SIWm%~cH$jb1H-$e!LG;Wcztz{Ogegeo-MlSWlM-0cuz0dZ3YT?Apaxx<o|X<R`AjYWM`NZ?9eXkTqEgi-?O#&Fk=C~@|qr%_Qsk0r;#*|iPlG{6Pv(Od|bIX2qw<yj7hCw1l|S&@APj=j0}*p^mm2+F9Q-T3IR1(sO26A8!T)MEpD1=)Sv_m}zN)PElO&O?vlNPiVkUtDZ?atr~&qymLkTNoE&3^N~+;T#K;(&%J&Q{cuYJAS5{yq&A9Ssyen>^$i$LTv#3`GKz@jX*|<E^AnvW`NZ3Tm#4uH*ha91zMjK#wl_M5e(;nVu5CBsIzoeSVpF0Dr9-}ly!5Kdqs}?-q5=0{?_@bk&XaAJSo1OUO#nns70#Vgea-b=M7K*VYp%3$bI^wu7|>-x)BL)2QpmhBWzfM)>c}<yh0<+S}ANphgR@HVo&#pFea`SGx?uc$pVbP`KN^c^M~F{I#5}SPHE9>ob9ze1Ya}^b`hkMGm%ih(&-h*^R{xRyg5(Qx?8x(+DwcT4Jp+86zkAUyJ)r~7r+)N>UGE@+FLo2W=@3nsw~2w$;Hy)uqOE%Xgy!#kC4aFd5g@AzIrnUtXB<|UwTYlJ(29mpbQEB(Kv9k(7+D~GX5$Wd*U3~Op$!5{MB|SCI$&LoiQK;3ar?(V|$o38g3!jX4d1Ae}e&!5{n*h5dt-L$_+k3GJVSb42>*Nn&2RSgV}9CKkm@twj{=vxD<@@tI|)8Fa-}9#V`-6^NQY7v=AkMo_^nJJt?H1!KJZiR-#N`yc0Y?V7b^kW2I^#y&$D4<r*fUmaYw2;foxkF%g>qUTOTA1j={Jnu)nmdLqSNMq6OqF82z4+SW`92apizfNYXVsoe-r2f9+|SHUooO*?XuYYb-I1OozmWD(dVNSDz7jhi|d@6OByt3uCC_!r0{={;*u#~7ei*s*T80a<P9OZhRux6)~On`HLE%+DD|O2OWbB1k!W3mB83yq#|cZDaxK2_nr<*<MM=(kRsF$Z>~Tg-YKfCHR)d&T?a&Oj?9PT=r~MoU&UyGi2xy79PKF@3WhYlIk#um6-q=C1(=2d8S@~$&Oi<LXR#zk*M^zi6apoE*5kWwk9y$pdm5OASm3PsgEb96amVk-?=qdgyK*1;w%GBptuGn0Y~yI4rL-_P~y<HnKnMqvPiRVhhJy0>JEb-c|@9E{bI8=SiyfFEwhD?tQS><0WPU6DXtyh1#wH;eq1`94HKAeKpb%pgz9J?mqJTExs@Tvl{eB0RTCIiC-k|JxWWRoNrjhT4}fVqLo~6n&$NVro#V1HZ>!pm-JwVc?e>@l-9tt&Q_Zw*`ERhoK?<YqTqk+7%#s2ZnB<v-;N^aCmVMb-yB{Vxnet)FNJFMxq_tK5fL#E-uu<rop8UL2brN(hw43GG21H*Fn;bIhh4dMwkp@N(+95v!YaRsHPz3h>#;0;&VbB`RVzxLr2!8ajVr9hMV|&jU_*AP#VVHiZTU{piiQ8>~`nlGZl^ENR?!H<D-ehhkM=kL&<SX(psJM^ic?aBq`MtEcCPyvoG|+ES$Q_Hl6DQq_yWEw@5tH5uPE8Waf&AD?G!1<J&EVihC&uZ*i&GP8u;NPf&ol9!s0K>gwN;=zdLs2vnlz)qULh_fU1oLY>$YxEocZVxVilu!$!E=EGthq$;gr#~5?2P9)(|NeD7gbV?!X5rPY#+d9bq2DdZp;W3gE!twRArxvWH>=d7_7Q+T-Wpf9>HX!VW4ROhOQoK~bIqZn(`>axg`a4h$K15}VUSHf#v*xdQC2(@i;gCQ&1Lvj;c#9l)^kf@QP5r8Q>+KmmP+K<KfB?GTK@8cJ^lRmU3IA`7Ex4k;J&T3YC<#x1Fq!Xnj^SB6O@LCzKYK*Jz{)h$ff8gCq?s8$|kxO6a(z#cJP;alg@=<fOsom6pgyi-eo@U2E;1=4}0lnQr%KLu{{{D9%o=B?(cpvsl&DrqKCO9>Ak^z;A%%Wf+pA<@f$xHvb@AxSizQ2hBR>i-#sXRRCusG}AeeH`N(TQNb8OG&&kd1s|dA}N&3ZByexpVF$>3EqLel$FKVKnAku@O=j!`#KCMy}S?%QfCCtvK^Z(JB1qOAt&QIt-Vm7WP3L&4Fn!AkmsD^4c2zRw~IJemg)Gdlfl6j<|t4a44ykQH$<dF!_*Ei3I`s`N(`0RHpz^EhlXUZXo)5<CRrSiz0A&lVzL5ItA~Yvm~_I9p=FwSWteXXKD@Shg33>sJt~HX0o_azkBoLMf5^eLIi$1k<04$lEq`+-c|b&mpd{GAO%E!u5ncsDBNgsEzX;Ot@`VpazpALfT|%b`9WyY~=loSgCCrM7cH?Um6=QuWp(E;;u{z%<sXX+lnDkz^*&i>;Jd|FZop<C`zwIwSe7yIl#ShnKpBWN4eOl59ponOskuJjg(#5$E6VZrL`y>&Kkmiw|>RNu%8(*$py(S5{NQ<S3t!Ios;5{?F)bO~XY5QqMCMmO-_JYg4zq~)Yz4^^+8We`kBff)|lKvhSu7Gk$ld<G~{`<3eny)eZFR*fTGaDVRpfB9i)W@7RmkeAQE6r$jK%Ni(pe`&0xQ@a|1~~#yEpT4;i42p0qtfV6GAJE_xy_8HW>X`njmaj{(@)deU?A+U4PaE<{*6h6C@(|2N)NRuNg_>Gfk=z*I)Q4Wem18p7}{dj0D}^uhYOgF<oRs2*ykv$!(%|#L;cJFIwUKeJ^+J=KbLf*H05yRsV;^*Px?wEZx{#>pMr%+?=U5gUa&riJSk)Z_r;n|tIw87n$kO%Q>J)vRh=~4QlaPR6Ns7(*rjuSkTb385Cooys{EWk<vavvPDtbG^c$JO$211Q6mSBQnFzJ6Gct5w&TugsE-<N$F?Ak-#7Bb11=BR=${DmMZ4&6M$#!+0&Vp)e4d?y9A=GSKTQTa40F82DU>Z+z=r?C`XoD$cbcM!ObB8g>=EiiQ^qhqgiWqv{OmLCx0kcIJofOF?_wA6ihMbj%mZK>h_@d}FC80zEbu^L*F_+#95EFn=oj|A#@hg)B7}Ym3LiFkYvp_eb#h1$zBTyc6KLB!=-nU-7nZ#zWl_v@ihrWURpc%BzOc6Y=p?TC>fKPEYkU`X0pm8hOl9SXGh&XJ!2&m+GQbWucnb>ab>-1pb)e0o!9bN(KLj`bRAXGI(+lW{iAf(snlVz&c<lJId4?{G-#lzk+OUULz2@G~avQ|YxYOj+zC@{UHhbD@#IeAGo&*gi`K=Z(?!dRm)R~D4Y@R%_6<%*f3x#cF_r5}bv%B}KTHE<z@1kAyjdesd)0Z6bksj3T_ibmP8TGinYCW{L3MOZ0oMqoNncLr!%cox1e9#HZKQKwyvJVUYLK$XQQM)JJ6kC%MPENPR`rE_M$dpS8ks#%vz#GT2nn=pepc`jX$Fm981sR2GN#+_B#!xq~-ICI%*`Ef8H`57Vf?ak}~C;*0B_BqXKS_r3^h-S1S(Pz-iugO`oQ!_;jm|9#-5zg4dKAm)9vo65~PVWnoO8cC`K)w$%W8&Ge5;dqN@ZUgagQ>~aSh8xI2E*IpTz+z5WMcKT$X>2~J6xJ%{9LBrY)x)K)feb<6qXq-Nb7hk?i5JCc4u*@dmtYGUIsaB?L~`hdK=xw)8N-4Mn5eOfs8_d6zU%Z)=>636hxf?g01-<cF5-RI~rt>C&1DHcYtDm1;kTGJTI2&v~6d1LZ2>Uctzt%RyNWJ!=QUZ|H*mlB{9j2*)nsARIC${(l?N-GM#o%a+56`kVB^U(7Z=k1b9sV9PiO}=6IlEiA=1=aOJli@-a9+k$O7bMdQJ#B<MT>%N{2&55n0{S(8^1K4cj`THU3MYCC={GtXG=NkEqIbY>>%6Q_t4$y^Q$&hDXvFtyG~N+BB<7)Ro5!kfTcR>)D1!w8EDBbWs&(fknRX~}kuuLS+f+zf<JNFzke5L$S%L2ggVJyds<n1Vwa6<iXNC2~J7NlTXiP^iE?BQ#CxxW1}Zz~xa=m~*a!e1u>UF{TI2>_5$`#8nV5F~scf*O?KI!*)^s^(@iqdICjgN_mo_azGU(5EisHrNfX5Mm_SG%sme&)oLO_TTvj%6xa?xJ4q#N8m^MH1zIQ4q*aG$!nw^B2?y3Qk6a$Rl_~?0Xa>O@n`)K$1z;3quvVkfHXjuS2e^H5gDEp{8Gwd?iohB3A*PC?Xa@<|jK*xMRcaU_5zWYzXWeShgxdzj)||kvTrrTtXMk0uBB8f<fekb0f0+IY7V+?03ygmyGz<uL0mp?PNq<k4Fx)ihNvN0mBxo<)O=!bYAnIh8XBvaS%S_Y(Snzu*(4pEb9e|vT2$-osT7(FAHZw7^{R@2w)ih2rkoMVdD`lu5^aGnFCq6NlncN#F>b|xSlx=}zKNy3>f@7dKUR3iK0gBPF6E!4HMVPG2lW?ufE;h#zu2U6a;5HNV$@?&pqelzHC(6Z3NCVZ>&~s`9M26fJdVw@KLJDwmM{?0%@P-m`Uo1)6@^pBqycq}ydbhrst$f21CE?dKG{copsc%>W128{3#sn$_?Qh@BN+TMFPJStI=h<*YZEP5s+Zar1jWJwkl_79y%XWe(A7FIpq)pqL>fnim4gYS`NgPLP=`p6Xt8A;_Oiv%K4uxBJI?oi1HfV*?2p5VP_W~*>^PTEO@)VfealnT#q=#%B57X8FAdhV&N-!&m8^d9&VDQlBc;WKKv^V2xhi7t(_+#^E?b_F%%|g>1ArB3^W9l3D(J+hdc#CWNE2b0MU`m&<xcQrB_Ce+WJS@~h1}(eF>~X$v(w8yEo>na;QGrTWtX+gdbWBO~%1TI6A_g15JUgZ|uQNNAm@YFC32QWs3u#cR>&^7QFViVbPoRS&tnn)yL=xruvMF5QUzAPZR^Q5e5JA98*r4S|EAxS}k*Zy|4iX;>IH1hR*z%bEVLpXRI32SQ>pfhxGR}{&E%nJ|i5fwghOg5pAoaeHPNB|tNT<C2;<bD&m7>i|xs@qt3?yb~n<2|)Sf!VipkDsDkCREEZ<7Hl`c*uXh&;4}4qLcK92gLa9R8uL_LW1X?}AY)c@BhADNHaK;1i4%d`zX7w2ln`(7>q_91Ggt&=Pi9Ff?u!g@khRMl%hDyE!)kyZCi7rA-vf;YsKXA|Er8Dc~6C#Fn<L=6iw30<>7$e7Q+B$@EjW!f1-tWu7Hd8dTvJKg`8AeLOV4AI~HS<7dsBj|((=5gH*M6<=bqSp*_+0x$qi87}_%@|e{Pa{wd07OZMvej!+EH-b4P!lXGK3cMS!QFjODOs079y0e4Bb7%4J=>>LHq^=1(Xh)mB(GDYL9+N4!v%w7-jK%4=iPLa8BBUD%_h8hOOQ~k}93F-hXDWr_1a^^9{K(H!DNN*K#5a{krXqQSyHO5ukAZ;H1F)u$OX6G-Cl3uS*b?#xgBDH4ZSw8p^BPa+fk;lID7Is97?HI`Daw1q7BLBs3ELBP0ldo%?tG-WXyaLQfP-YP5Sx|5VRE7V+=1i5FLVsUz}+ZoUJ`9J&~F3$9rj8lU$~j{wVe&=T-@}yH;gQ#&vs^JIL&#OY(;2Nb8utGN7@!ZD=>t<yJyb8&ps0=bh?6<Ap|(I2N&`(Bn<FO$EvW98`3v)jw&2zQUImsNnjeoggEEI!m?MG<vS^DwN_Hj#OY)$C+G!qP<3T<j&zwLg_!~mE<%z2tW48uV5p~d`~w-yY~9~Xgvpk5Vhmmmg1=z3eIOqsG%@Q_U*)w(27tvUI$dL~Ap!+N2e<;lKPOSht<wHHx4>jtA`c22gb5fqt|W@d5u**KzQD|(WTKwPJm|t`b7y&2Q$!<Aj?z^gHaOh8@nKHv+DNA0u6pv)_JAN|@^baNP-bLgtFz02#-+XnA#7y#B;Y*an!A)p?odWy8W5D-d?ASIvWGn}TYe6f)fXHPHR=nLhpyw~d`iS6rN=(6f!H1fq0h&3+IePAcFqPNX`cw)2p1VGV#GZdj5m%$frrBs%T)5o-U#Ch{wTYoPeuf2`0(_aOGn4@CoqeX5~h+==Ww260%OM0H8YSith8dV{23(O|1f=0%I`{_P?Lv+uK@(>t79ZjPdCBwx3VWJ=$sq6;18rW0DTg)!=r8=fczdAsK7kpYTnsG&ppt3jBs=I1g~{?gO+;0A-E7hj9PK=o0H&`aT`pd7;7r=Or99E1HroC5iepYKM4K!g#8=D3n+7)n<1}7{yi)+m_7!E>0}Jj@hdq|-x#b8{c{b^QYV#;89f7u*D{^^ZjXpz1h6JLa}OO*Fa>~J&$MzUIHK7Z0iVS_A=Sig*(TpGImU@6r#zBYDhK>Vg9QP?_PoaUC>nzM6cR1F@B>0p@_*3h)rZ6hPC9{78K&EMOnpGV!=Q2)T4v&e4^9|gAeUH~6L3=IEASlL`tav~<SDf{ck(=-0bmAaJy@AB7Mev$94wZeKN(<r7;9^2E!A--6zVE(q5D0jr!Z)EmDou}n+KVuvo&&_jy2Da)XqzbRs>Ek+*L>!03BG3c%XgoPzzdxeHufyogia)#!Q8*91lhQ3c&;{T#*P{n!S*vp}j7S$IJ<a6_vw$qOcmWsAPJYHLzOe%pn8IIHOFcBw_j56@xMN@WL>{LOSGS=7iQhoD@1E<TD%#T6nD2f))~(q~xF!h2`X*NSx4#?E*%nd^GbW!N5?WQCXEb^CpZ9uwf*5G`o`cG(-*~FM74nJ)R~q^E_{pS^e2R316BDL5Z-t1O#&-8p%4Evkkw(;COm+U{iys29jRy$g<5`hZ*Pi0-?`x5_3Q%Ax)%a98rwW0>`P|D8Z6jXUd6*2q`*{AvgKREPLXX;m+bOZ+#~En+K#*s+`q4nh&#+BcP+5ZG23cXp3&(KcKa;O$Ux5eafU224c>PEOgvdEJ*X5t}Io7loBS>Nhnhc(eV&?UiXkfVXn-^ZUXBvZPcXC+B`UD=3ecHfo;=9sWV+t?RzvPaT{UJA(H;kanUO2Z$P=1W`G1YQ=HRQ6D=o1dkt93oF9uO^bmlurg7oFQu3ob5NDJ@S;6xn^a+Sn>O{ucZ4PcRXth4ipTL|$S%`VsRHY8{mn-DVH5k@$K!6gUHE@IUdCfjhzBCn|VS-8d&j(gD5AI-2D>a--1^rEai+2rCGnhIp_CxxF*&8kg%6|uPu((hZ7c+7UMxIGuMO|FNi;f^Wf1o#z4(=3nU?IdUnAsO_)f)+8DTTfUy&1-YaPuCJTTM5K5S3aM$-=S#Pg1j(L?Bdj^-h(^fCedTJk2&4?LEeqVj0jQ68GtFYV^PY5cYD66z9E2p}=#*L$u}$Up}sm^qF7Hp|G<Fni8N~vTEO*LwTXmUP+<6ywj`64hZxmfTY?JyM304@Q9s*gim0Nh@#hm5vza>v=ZOWp{&cgyC;r`<~Upy7n7XH)5`{9w_E%=hth!lyv(6k?bFXlTaDJ79LkN>@bdb@V-n@DC0bgORNaUs;P-a)Y)@K%pzd)MhzXUM-V8bvv~O4Mnn{&$(pk)zk!2nM!w)*XZ_H~Fl&hF{j1=wKgNX$?2xA~l9>$Z9pyPc5-zfg0B*zc3ek!U=N)D5!YyG>d0s(Kwe|(MuVGgas)jp9M7+UusbytyR@D1k9I94+7E>UHM=~}fzvo$gKcpRJQnH1z0sp4WuU=+6bq#x(3LSY|0i2&#y=4yi&SdLb=Rdbe_<`tHXDFtz+9FB}Y4HW5ubw6rqb-kkEJi3tdew&RT^41`ck(^5Y)({^IA{#dmG&#GDCrTj}=u@@)@N|^`c93v5aFoqi*F^Tz$rU|KC!hBsdC;f|g@v1RKEX~exTTpeo*%fq4W7&}%(W_Gw|}Fp@pTNOvkFZ`Knutiy$El<W=|%#xw`zz{_67M&5d@~{q6qx!~IA7MmIg#U3|K{y90Z5cYd?dh9|#hMX&Gnx4*84=<@nRH`!fXzMGe2NBp`w-(BCIUElo1Pdlp=<~k)(JHQ@rdr#g;-?>Z7Bsy5D?qubIwmJD_(B?3c#@Ya<zV$tqzWBne^>EsVe#4Vr-tVsNP-*MtyYs`-`2NgC-&{G3_D~PE2f#oh7jao;2H6j~{eRtDqGs3K8M8Zpfe_Eo3dh~a4>@e2T-d<mJi9mh^*ir<P))yG-haHjK1<uD^#qR6GC*GnUx0ts>m&Y5f5xcKV*Rs+kl*A-Alvafp5X6KW#<0l?f&lL&DDi(?|;JMBgzzA-Td{FY|+{NdiU;XfAR7)UOh*eX@9jp#~?i1Pl9<XIo`dyyt=&qt7KAlzxkrAadvh2=@M=Jx0C(d{pF_}fA)F5`^(vHH@AP`KJWf|&jumKoZPqk<V5U&t?TuLVTfK{{hdyKh;a4D>sGc2GRZqR4SJv$&-1&qAAP(p=f<U__vd|gaUL(EtuEeO)N?7ucjsl>$8piNc3$&)x$zelE+O=jzyCk>KH*Hho&W#')))


# V76 tank snapshots: offline weights are constants, not rollback state.
# Freeze a controller's deployment copy once, inside the existing model
# allocation guard. No building observations or online state are shared.
from collections.abc import Mapping as _V76Mapping
from types import MappingProxyType as _V76MappingProxy

V76_FROZEN_SNAPSHOT_PARAMETERS = True

class _V76NumericParameters(tuple):
    """Bytes, dtype and shape; return a fresh read-only view per access."""
    __slots__ = ()
    def as_array(self):
        return np.frombuffer(self[0], dtype=self[1]).reshape(self[2])

class _V76FrozenParameters(_V76Mapping):
    __slots__ = ('_data',)
    def __init__(self, value):
        object.__setattr__(self, '_data', _V76MappingProxy(
            {k: _v76_freeze_parameters(v, k) for k, v in value.items()}))
    def __setattr__(self, key, value):
        raise TypeError("frozen V76 parameters")
    def __delattr__(self, key):
        raise TypeError("frozen V76 parameters")
    def __getitem__(self, k):
        v = self._data[k]
        return v.as_array() if type(v) is _V76NumericParameters else v
    def __len__(self): return len(self._data)
    def __iter__(self): return iter(self._data)
    def __deepcopy__(self, memo):
        # Only recursive JSON constants are reachable from this object.
        memo[id(self)] = self
        return self

def _v76_freeze_parameters(v, field=None):
    if type(v) is dict:
        return _V76FrozenParameters(v)
    if type(v) is list:
        # These fields already go through np.asarray on each inference call.
        # Keep identical dtype, rank, shape and values, but parse only once.
        if field in ('coef', 'mean', 'std', 'intercept', 'weighted_sign_prior', 'classes'):
            a = np.asarray(v)
            if a.dtype.kind in "bifu":
                return _V76NumericParameters((a.tobytes(order='C'), a.dtype.str, a.shape))
        return tuple(_v76_freeze_parameters(x) for x in v)
    if v is None or type(v) in (str, bool, int, float):
        return v
    raise TypeError("V76 frozen parameters must be decoded JSON")

# V75 timing ablations. Native closure routing is restored by default.
# The exact legacy EOD arm is opt-in; known-positive/unknown public headcount
# must not induce premature shutoff within the current service schedule.
V75_RESTORE_NATIVE_CLOSURE = True
V75_LEGACY_EOD = False
V75_REVIEW_FIXES_ENABLED = True
V76_SNAPSHOT_GUARD_ENABLED = True


def v75_eod_off(end_steps, near_eve, people):
    if not (end_steps >= 12 and near_eve):
        return False
    return bool(V75_LEGACY_EOD or (math.isfinite(people) and people == 0.))


# V72 extension appended to the exact V71 notebook after replacing its direct
# occupancy call site. V71 plant/storage/dispatch remains upstream of final legal action.
# Builder embeds exact feature source, projection, backend, and frozen artifact.

class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        contract=capture_predict_inputs(self,skip_adapt)
        result=super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._v72_predict_contract=finish_prediction(contract,result,len(self.gain))
        return result


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """V72: replace individual-room occupancy inference with a shared causal learned model.

    Measured building headcount is a factual gateway input; model outputs uncertain
    room probabilities/count estimates. No native room departure predictor is
    consulted. Physical dispatch, comfort fence, and V71 storage shell remain.
    Building-level closure/recovery logic remains native in this version; positive
    public count always overrides an inferred closure. Opening probability, if the
    model has a separately trained head, is a recorded diagnostic only.
    """
    def __init__(self,parent,**kwargs):
        if kwargs.get('adaptive_occ',True) is False:
            raise ValueError('V72 does not permit the legacy per-room departure inference ablation')
        super().__init__(parent,**kwargs)

    def _v72_reset_inference(self):
        try:
            if getattr(self,'_v72_model',None) is None:
                self._v72_model=V72Backend(_v76_freeze_parameters(V72_ARTIFACT)
                    if V76_FROZEN_SNAPSHOT_PARAMETERS else V72_ARTIFACT)
            else:
                self._v72_model.reset()
        except MemoryError:
            if not V75_REVIEW_FIXES_ENABLED:
                raise
            # A failed reset or allocation leaves the optional model unusable.
            # Do not keep partially updated state; native control stays live.
            self._v72_model=None
        self._v72_history=[]
        self._v72_prev_people=math.nan
        self._v72_last_tick=None
        self._v72_mapping=None
        self._v72_mapping_owner=None
        self._v72_ready=False
        self._v72_prediction=None
        self._v72_room_valid=None
        self._v72_called=False
        self._v72_last=None

    def reset(self):
        super().reset()
        self._v72_reset_inference()
        self._v75_closed_tick=None
        self._v75_closed_count=None
        self._v75_closed_run=0

    def _v72_tick(self,b,obs):
        hod,dow=self._decode_time(b,obs)
        if dow is None or not math.isfinite(hod):return None
        t=12.*hod;n=round(t)
        # The public clock is on the documented five-minute action grid. A gap
        # cannot support causal command/sensor alignment; do not interpolate.
        if abs(t-n)>1.e-3:return None
        return int(dow)*288+int(n)%288

    def apply(self,b,obs,nominal):
        tick=self._v72_tick(b,obs)
        continuous=(tick is not None and self._v72_last_tick is not None
                    and (tick-self._v72_last_tick)%(7*288)==1 and self.baseline is b)
        if not continuous or (V75_REVIEW_FIXES_ENABLED and self._v72_model is None):
            self._v72_reset_inference()
        # Native V68 response carries two preceding command slots. Before they
        # are aligned on a contiguous clock, abstain from vacancy widening.
        self._v72_ready=bool(continuous and len(self._v72_history)==2)
        # V71 may substitute a counterfactual tank in native planning. The
        # model's measured environmental inputs must remain the real gateway
        # readings captured by the outer final TransferPolicy.
        self._v72_observation=getattr(self,'_v72_gateway_observation',None)
        if self._v72_observation is None:
            self._v72_observation=obs
        self._v72_call_tick=tick
        self._v72_prediction=None;self._v72_room_valid=None
        self._v72_called=False;self._v72_last=None
        result=super().apply(b,obs,nominal)
        # Do not record `result` here: TransferPolicy below records the actual
        # selected legal action after the V71 storage shell.
        return result

    def _closure_hours(self,baseline,dow,hod,now,soon,people,rooms):
        hours=super()._closure_hours(baseline,dow,hod,now,soon,people,rooms)
        if V75_RESTORE_NATIVE_CLOSURE:
            # Preserve native holiday/weekend/business-hour protection, while
            # treating a delayed count at ordinary closing as weak evidence.
            if V75_REVIEW_FIXES_ENABLED:
                self._v75_observe_closed_count(baseline,dow,hod,now,people)
                if self._unscheduled_arrival:
                    return None
            return hours
        if math.isfinite(people) and people>0.:
            # Original V72 broad positive-headcount override; ablation only.
            # Native calendar or inferred holiday must not suppress all-room service.
            self.holiday_mode=False
            self._holiday_day=None
            self.holiday_probability=0.
            self.hold_arrival_standby=False
            if not now:self._unscheduled_arrival=True
            return None
        return hours

    def _v75_observe_closed_count(self,baseline,dow,hod,now,people):
        # Causal public aggregate only: tolerate two lagged-positive intervals;
        # persistent positive or a contiguous closed zero->positive confirms
        # service. Preserve existing native protection independently.
        tick=self._v72_call_tick
        valid=(not now and isinstance(tick,(int,np.integer))
               and dow is not None and math.isfinite(hod)
               and v72_valid_total(people)
               and 0 <= baseline.morning < baseline.evening <= 24
               and (tick % 288 < round(baseline.morning*12)
                    or tick % 288 >= round(baseline.evening*12)))
        if not valid:
            self._v75_closed_tick=None
            self._v75_closed_count=None
            self._v75_closed_run=0
            return
        prev=self._v75_closed_tick
        contiguous=(prev is not None and (tick-prev)%(7*288)==1)
        if prev==tick:
            self._v75_closed_tick=None
            self._v75_closed_count=None
            self._v75_closed_run=0
            return
        recent_zero=contiguous and self._v75_closed_count==0
        self._v75_closed_run=(self._v75_closed_run+1 if contiguous else 1) if people>0 else 0
        self._v75_closed_tick=tick
        self._v75_closed_count=people
        if people>0 and (recent_zero or self._v75_closed_run>=3):
            self._unscheduled_arrival=True

    def targets(self,b,now,soon,people):
        self._v72_prediction=None
        self._v72_room_valid=None
        self._v72_called=True
        r=self.response
        contract=getattr(r,'_v72_predict_contract',None)
        if contract is not None and (not V75_REVIEW_FIXES_ENABLED or self._v72_model is not None):
            try:
                if self._v72_mapping_owner is not b:
                    self._v72_mapping=static_actor_mapping(self,b)
                    self._v72_mapping_owner=b
                # This exact boundary is BEFORE base targets advance day_steps,
                # peak_people or native occupancy state, as in the fitted corpus.
                X,G=features_from_actor(self,b,self._v72_observation,now,soon,people,
                                        contract,self._v72_prev_people,self._v72_history,self._v72_mapping)
                fields={k:i for i,k in enumerate(ROOM_FEATURES)}
                critical=[fields[k] for k in ('measured_K','delta_measured_K','innovation_kW',
                          'gain_K_per_kW','prediction_sigma_K','current_pred_K','idle_pred_K','outdoor_K')]
                self._v72_room_valid=np.isfinite(X[:,critical]).all(axis=1)
                raw_schedule=(b._value(self._v72_observation,b.fields.get('comfort_mode_now')),
                              b._value(self._v72_observation,b.fields.get('comfort_mode_soon')))
                self._v72_prediction=self._v72_model.step(X,G,raw_schedule=raw_schedule)
            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError) as exc:
                # Quarantine incomplete optional model state. This does not
                # touch the native room tracker or physical dispatch.
                if isinstance(exc,MemoryError):
                    if not V75_REVIEW_FIXES_ENABLED:
                        raise
                    self._v72_model=None
                else:
                    try:
                        self._v72_model.reset()
                    except MemoryError:
                        if not V75_REVIEW_FIXES_ENABLED:
                            raise
                        self._v72_model=None
                self._v72_history=[];self._v72_prev_people=math.nan
                self._v72_ready=False
                self._v72_prediction=None
                self._v72_room_valid=None
        low,high=super().targets(b,now,soon,people)
        if self._v72_last is not None:
            self._v72_last['applied_low']=np.asarray(low,dtype=float).copy()
            self._v72_last['applied_high']=np.asarray(high,dtype=float).copy()
        return low,high

    def _v72_predict_vacant(self,b,now,soon,people,empty,eod_off,n_z):
        # Called at the exact base V68 targets vacancy site; legacy per-room
        # predictor not executed, even before its old seven-hour daily gate.
        self.departures=None
        service=bool(now and not empty and not eod_off)
        valid=self._v72_room_valid
        if valid is None:valid=np.zeros(n_z,dtype=bool)
        pred=self._v72_prediction
        vacant,reason=project_v72_vacancies(pred,people,service,self._v72_ready,valid)
        if vacant.shape!=(n_z,):raise ValueError('V72 model room shape mismatch')
        # Diagnostics are causal model outputs only. No private truth is read by
        # this controller, and these values are never a substitute for evaluation.
        self._v72_last={'service':service,'headcount':float(people),'ready':bool(self._v72_ready),
                         'reason':reason,'learned_supported':bool(pred is not None and pred.get('supported',False)),
                         'vacant':vacant.copy(),'room_feature_valid':np.asarray(valid,bool).copy(),
                         'prediction':pred}
        return vacant

    def _v72_record_emitted(self,action):
        # Called ONLY by the final TransferPolicy after V71 hard transaction.
        if not self._v72_called or self._v72_call_tick is None:
            self._v72_reset_inference();return
        c=np.asarray(action['continuous_action'],dtype=np.float32)
        d=np.asarray(action['discrete_action'],dtype=np.int32)
        if c.ndim!=1 or d.ndim!=1 or not np.isfinite(c).all():
            self._v72_reset_inference();return
        self._v72_history.append((c.copy(),d.copy()))
        self._v72_history=self._v72_history[-2:]
        self._v72_prev_people=float(self.ctx_people) if math.isfinite(self.ctx_people) else math.nan
        self._v72_last_tick=self._v72_call_tick


class TransferPolicy(TransferPolicy):
    """V72 experimental learned room occupancy on the independently frozen V71."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v72_diagnostics={'decisions':0,'learned_supported_steps':0,'learned_direct_steps':0,
                              'vacant_room_ticks':0,'vacancy_steps':0,'fallback_or_nonservice_steps':0,
                              'reason_counts':{}}
    def get_action(self,obs):
        # Mark the exact physical frame before the V71 transaction. If V71
        # deep-copies/rolls back the speculative actor, the raw frame and
        # predecision inference state are copied as well; only the selected
        # final actor is recorded below. Never record a stale previous call.
        initial=self.actor
        initial._v72_gateway_observation=obs
        initial._v72_called=False
        initial._v72_last=None
        try:
            action=super().get_action(obs)
        finally:
            self.actor._v72_gateway_observation=None
            initial._v72_gateway_observation=None
        diag=self.actor._v72_last
        d=self.v72_diagnostics;d['decisions']+=1
        reason=diag['reason'] if diag is not None else 'native_plant_fallback'
        d['reason_counts'][reason]=d['reason_counts'].get(reason,0)+1
        if diag is not None and diag['learned_supported']:d['learned_supported_steps']+=1
        if reason=='learned_direct':d['learned_direct_steps']+=1
        else:d['fallback_or_nonservice_steps']+=1
        if diag is not None:
            n=int(np.sum(diag['vacant']));d['vacant_room_ticks']+=n;d['vacancy_steps']+=int(n>0)
        self.actor._v72_record_emitted(action)
        return action


"""Generated additive capture of V72 present-count factors.
Do not hand edit. The original filter/transition functions are not replaced.
Generated by generate_capture.py from pinned source/occupancy_model_v72_filter.py.
"""

def v72_trajectory_capture_transition(prior,N0,N1,context,model,likelihood=None):
 """Approximate factorized previous count state; exact aggregate-constrained
 signed events then exact present-count marginals, variable support 0..N.
 """
 R=len(prior);N0=int(N0);N1=int(N1)
 if N1==0:return np.ones((R,1)),True,np.ones((R,1))
 q0=np.asarray(prior,float);assert q0.shape==(R,N0+1)
 old=np.broadcast_to(np.arange(N0+1)[None,:],(R,N0+1));base=np.broadcast_to(np.asarray(context)[:,None,:],(R,N0+1,context.shape[-1]));features=state_features(base,old);p,ln,lp=sign_rates(model,features)
 p=p.copy();p[:,0,0]=0.;p/=p.sum(-1,keepdims=True)
 j,idx=_v76_transition_mass(q0,N0,N1,old,p,ln,lp)
 if likelihood is not None:j*=np.asarray(likelihood)[:,idx]
 if N0:
  if V75_OCC_SPEED_ENABLED:
   # Directly aggregate each room's nonnegative cells by signed-event
   # index (room-local FP64). Small bands keep the original diagonal sum.
   if N0+N1>=16 and R <= N0+N1:
    bins=idx.ravel()
    ev=np.empty((R,N0+N1+1))
    for room in range(R):
     ev[room]=np.bincount(bins,weights=j[room].ravel(),minlength=ev.shape[1])
   else:
    ev=_v75_signed_event_sums(j,N0,N1)
  else:
   ev=np.zeros((R,N0+N1+1))
   for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)
  conditioned=fast_condition(ev,N1-N0+R*N0)
  if conditioned is not None:
   factor=np.divide(conditioned,ev,out=np.zeros_like(ev),where=ev>0);j=j*factor[:,idx]
 present_factor=j.sum(1)
 present=fast_condition(present_factor,N1)
 if present is None:return initial_dist(R,N1),False,None
 return present,True,present_factor


class V72TrajectoryStateFilter(LearnedStateFilter):
 def reset(self):
  super().reset()
  self._trajectory_raw_frame=None
 def step_prepared(self,event,event_support,context,N,ok=True):
  self._trajectory_raw_frame=None;present_factor=None
  if not ok:
   self.p_lag=None;self.older_total=self.prev_total=None;self.older_context=self.prev_context=None;return None
  N=int(round(N));R=len(event);actual_ok=True
  if self.prev_total is None:now=initial_dist(R,N);self.p_lag=now;self.prev_total=N;self.prev_context=context.copy()
  else:
   if self.older_total is None:previous=self.p_lag
   else:
    like=observation_likelihood(self.art['event_model'],event,event_support,self.older_total,self.prev_total,float(self.art['likelihood_strength']));previous,k=transition_joint(self.p_lag,self.older_total,self.prev_total,self.older_context,self.art['transition_model'],like);actual_ok=actual_ok and k
   now,k,present_factor=v72_trajectory_capture_transition(previous,self.prev_total,N,self.prev_context,self.art['transition_model']);actual_ok=actual_ok and k
   self.p_lag=previous;self.older_total=self.prev_total;self.older_context=self.prev_context.copy();self.prev_total=N;self.prev_context=context.copy()
  if N==0:present_factor=np.ones((R,1))
  if actual_ok:self._trajectory_raw_frame=(now,present_factor)
  pn=now[:,0];mu=now@np.arange(N+1);pa,fa,pj=future_summary(now,context,self.art['future_model']);return {'p0_raw':pn,'p_action_raw':pa,'p_joint_raw':pj,'count_now':mu,'count_action':fa,'conditioning_supported':actual_ok,'posterior':now}


"""Frozen experimental trajectory prior, no controller admission changes."""
V72_TRAJECTORY_CLOCK10_WEIGHTS = (0.37844951428912793, 1.0)
V72_TRAJECTORY_OFFSETS = (-12, -6, -3, 0, 3, 6, 12)


"""Bounded streaming V72 shadow count prediction (NumPy only).

Past original posterior observations, never modified forecasts, enter history.
Current clock10 uses captured preconditioning factors with exactly one total
conditioning. Future trajectory10 uses incremental strictly-earlier-slot
distance sums and completed historical day target distributions. No action.
"""
import copy

# Engineering envelopes only; not room capacities or learned population limits.
V72_TRAJECTORY_HISTORY_BYTES = 32 * 1024 * 1024
V72_TRAJECTORY_SCRATCH_BYTES = 16 * 1024 * 1024
V72_TRAJECTORY_MAP_WORK = 2_000_000


def v72_trajectory_joint_map(p):
    """Same constrained product-of-marginals decoder as frozen research.
    Shape R x (N+1), where N is the observed aggregate, not a room cap.
    """
    p = np.asarray(p, dtype=float)
    R, C = p.shape
    N = C - 1
    if R * C * C > V72_TRAJECTORY_MAP_WORK:
        return None
    if C == 1 and np.all(p == 1.):
        # Aggregate zero has exactly one feasible joint assignment.
        return np.zeros(R, np.int32)
    dp = np.full(C, -np.inf)
    dp[0] = 0.
    back = np.zeros((R, C), np.int32)
    l = np.where(p > 0, np.log(np.maximum(p, 1.e-300)), -np.inf)
    if V75_OCC_SPEED_ENABLED and C <= 256 and np.isfinite(p).all():
        # Candidate axis ascending: argmax selects same first maximum as
        # strict > updates. Impossible totals retain zero backpointer.
        targets=np.arange(C)[:,None]-np.arange(C)[None,:]
        allowed=targets>=0
        source=np.maximum(targets,0)
        rows=np.arange(C)
        for i in range(R):
            candidates=np.where(allowed,dp[source]+l[i,None,:],-np.inf)
            choice=candidates.argmax(axis=1)
            dp=candidates[rows,choice]
            back[i]=np.where(np.isfinite(dp),choice,0)
    else:
        for i in range(R):
            nxt = np.full_like(dp, -np.inf)
            for k in range(C):
                v = dp[:C-k] + l[i, k]
                better = v > nxt[k:]
                nxt[k:] = np.where(better, v, nxt[k:])
                back[i, k:] = np.where(better, k, back[i, k:])
            dp = nxt
    if not np.isfinite(dp[N]):
        return None
    result = np.empty(R, np.int32)
    s = N
    for i in range(R-1, -1, -1):
        a = back[i, s]
        result[i] = a
        s -= int(a)
    if s != 0:
        raise ArithmeticError('V72 count MAP sum mismatch')
    return result


def v72_trajectory_condition_factor(a, delta):
    """Tilt original preconditioning factors, preserve their physical zeros,
    condition once under aggregate N; mirrors frozen vectorized research.
    """
    a = np.asarray(a, float)
    if (not np.isfinite(a).all() or np.any(a < 0)
            or np.any(a.sum(1) <= 0)):
        raise ValueError('invalid original factors')
    R, C = a.shape
    N = C - 1
    if N == 0:
        return np.ones_like(a)
    if R * C * C > V72_TRAJECTORY_MAP_WORK:
        raise ValueError('current shadow work envelope')
    a = a / a.sum(1, keepdims=True)
    z = np.where(a > 0, np.log(np.maximum(a, 1.e-300)), -np.inf)
    z += np.clip(delta, -1.5, 1.5)
    peak = z.max(1, keepdims=True)
    lse = peak + np.log(np.exp(z-peak).sum(1, keepdims=True))
    p = np.exp(z-lse)
    p /= p.sum(1, keepdims=True)
    pre = np.zeros((R+1, C))
    suf = np.zeros_like(pre)
    pre[0, 0] = 1.
    suf[R, 0] = 1.
    for i in range(R):
        j = R-i-1
        # Compute the same truncated polynomial products in NumPy.
        pre[i+1] = np.convolve(pre[i], p[i])[:C]
        suf[j] = np.convolve(suf[j+1], p[j])[:C]
        x = pre[i+1].sum()
        y = suf[j].sum()
        if min(x, y) <= 0:
            raise ArithmeticError('infeasible shadow factor total')
        pre[i+1] /= x
        suf[j] /= y
    out = np.zeros_like(p)
    for k in range(C):
        rev = C-k
        out[:, k] = p[:, k] * np.einsum('ri,ri->r', pre[:R, :rev],
                                        suf[1:, :rev][:, ::-1])
    if np.any(out.sum(1) <= 0):
        raise ArithmeticError('empty shadow marginal')
    out /= out.sum(1, keepdims=True)
    if not np.isclose((out @ np.arange(C)).sum(), N, atol=2.e-7, rtol=0):
        raise ArithmeticError('shadow expected count total mismatch')
    return out


# Snapshotting this rolling filter used to copy up to 72 large numeric
# rows on EACH speculative step, although the filter overwrites only one
# complete row. Keep private ring indices + immutable row bytes: overwriting
# one branch cannot mutate another. Logical byte accounting remains dense.
V76_SNAPSHOT_RING_ROWS = True

class _V76SnapshotRing:
    __slots__ = ('_shape', '_rows', 'nbytes')

    def __init__(self, rows, shape):
        self._shape = tuple(shape)
        self.nbytes = int(rows)*math.prod(shape)*8
        self._rows = [None]*rows

    def __getitem__(self, index):
        # A fresh array header prevents shape/stride changes leaking across
        # branches. Immutable bytes also prevent writeability re-enablement.
        data = self._rows[index]
        if data is None: return np.zeros(self._shape, dtype=np.float64)
        return np.frombuffer(data, dtype=np.float64).reshape(self._shape)

    def __setitem__(self, index, value):
        x = np.asarray(value, dtype=np.float64)
        if x.shape != self._shape:
            raise ValueError('invalid V76 trajectory ring row')
        self._rows[index] = x.tobytes(order='C')

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        new._shape = self._shape
        new.nbytes = self.nbytes
        new._rows = self._rows.copy()
        return new

class V72TrajectoryHistory:
    """Single-building causal profile bank with at most ten completed observed
    matching-type days each for weekdays and weekends.

    Candidate distance accumulators are incremental: 24/72-slot ring and
    cumulative prior-prefix sums, not quadratic whole-day recomputation.
    Completed arrays are immutable and may be shared across V71 transaction
    deep copies; current day and rolling accumulators are always copied.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._completed = [[], []]
        self._weekdays = 0
        self._last_tick = None
        self._signature = None
        self._group = None
        self._current_p = None
        self._current_h = None
        self._current_valid = None
        self._candidates = ()
        self._ring = None
        self._sum_all = self._sum24 = self._sum72 = None
        self._prefix_count = 0
        self._future_disabled_day = False

    def __deepcopy__(self, memo):
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == '_completed':
                setattr(new, k, [list(d) for d in v])
            elif k == '_candidates':
                setattr(new, k, v)
            elif isinstance(v, np.ndarray):
                setattr(new, k, v.copy())
            else:
                setattr(new, k, copy.deepcopy(v, memo))
        return new

    def retained_bytes(self):
        n = 0
        for g in self._completed:
            for day in g:
                n += sum(x.nbytes for x in day)
        for k in ('_current_p','_current_h','_current_valid','_ring',
                  '_sum_all','_sum24','_sum72'):
            v = getattr(self, k)
            if isinstance(v, (np.ndarray, _V76SnapshotRing)):
                n += v.nbytes
        return n

    @staticmethod
    def _clock(hour, weekday):
        if not (math.isfinite(float(hour)) and math.isfinite(float(weekday))):
            return None
        v, w = 12.*float(hour), float(weekday)
        n, wd = int(round(v)), int(round(w))
        if (abs(v-n) > 1.e-3 or abs(w-wd) > 1.e-3
                or not (0 <= n <= 288 and 0 <= wd <= 6)):
            return None
        slot = n % 288
        tick = wd*288+slot
        # Current count is the interval ending at this decision.
        observed_slot = (slot-1) % 288
        observed_wd = (wd-int(slot == 0)) % 7
        return tick, observed_slot, int(observed_wd >= 5)

    def _commit(self):
        if self._current_p is None:
            return
        arrays = (self._current_p, self._current_h, self._current_valid)
        for x in arrays:
            x.setflags(write=False)
        days = self._completed[self._group]
        days.append(arrays)
        self._completed[self._group] = days[-10:]
        if self._group == 0:
            self._weekdays += 1
        self._current_p = self._current_h = self._current_valid = None
        self._ring = self._sum_all = self._sum24 = self._sum72 = None
        self._candidates = ()

    def _start(self, R, C, group):
        self._group = group
        hist = self._completed[group]
        candidates = tuple((d, off, -.025*abs(off)-.045*(len(hist)-j-1))
                           for j,d in enumerate(hist)
                           for off in V72_TRAJECTORY_OFFSETS)
        D = len(candidates)
        need = 288*R*C*4 + 288*5 + (72+3)*D*(R+1)*2*8
        if self.retained_bytes()+need > V72_TRAJECTORY_HISTORY_BYTES:
            raise MemoryError('trajectory history byte envelope')
        self._current_p = np.zeros((288,R,C),np.float32)
        self._current_h = np.zeros(288,np.int32)
        self._current_valid = np.zeros(288,bool)
        self._candidates = candidates
        self._ring = (_V76SnapshotRing(72, (D,R+1,2)) if V76_SNAPSHOT_RING_ROWS else
                      np.zeros((72,D,R+1,2),float))
        self._sum_all = np.zeros((D,R+1,2),float)
        self._sum24 = self._sum_all.copy()
        self._sum72 = self._sum_all.copy()
        self._prefix_count = 0
        self._future_disabled_day = False

    def _grow(self, C):
        p = self._current_p
        if p.shape[-1] >= C:
            return
        # Include both temporarily live arrays during support growth.
        if self.retained_bytes()+288*p.shape[1]*C*4 > V72_TRAJECTORY_HISTORY_BYTES:
            raise MemoryError('trajectory growing support byte envelope')
        q = np.zeros((*p.shape[:2],C),np.float32)
        q[...,:p.shape[-1]] = p
        self._current_p = q

    def _clock_delta(self,p,s):
        R,C=p.shape
        rows=[]
        for d in self._completed[self._group]:
            if d[2][s]:
                x=np.zeros((R,C),np.float32)
                k=min(C,d[0].shape[-1])
                x[:,:k]=d[0][s,:,:k]
                rows.append(x)
        n=len(rows)
        if not n:
            return None,n
        # Frozen research uses float64 weights on float32 historical rows.
        hist=np.stack(rows)
        prof=np.einsum('d,drc->rc',np.full(n,1./n),hist,optimize=True)
        pool=prof.mean(0,keepdims=True)
        current=p.mean(0,keepdims=True)
        a=prof*n+pool+.005
        b=pool*n+pool+.005
        local=np.log(np.maximum(1.e-7,a))-np.log(np.maximum(1.e-7,b))
        local-=local.mean(0,keepdims=True)
        shape=np.log(pool*n+current+.005)-np.log(current*(n+1)+.005)
        unc=np.sqrt(np.clip(1-p.max(-1),0,1))[:,None]
        conf=n/(n+1)
        local=(np.clip(local,-1,1)*unc*conf).astype('float32')
        shape=(np.clip(shape,-1,1)*unc*conf).astype('float32')
        # Preserve frozen float32 trace then float64 weight application.
        w=np.asarray(V72_TRAJECTORY_CLOCK10_WEIGHTS,dtype=float)
        delta=np.stack([local,shape],axis=-1)@w
        return delta,n

    @staticmethod
    def _ratio(v):
        return np.divide(v[...,0],v[...,1],out=np.zeros_like(v[...,0]),
                         where=v[...,1]>1.e-10)

    def _future_and_advance(self,p,H,s):
        D=len(self._candidates)
        if D==0:
            return None,'no_matching_day_history'
        if self._future_disabled_day:
            return None,'future_resource_abstention'
        R,C=p.shape
        K=max(C,max(d[0].shape[-1] for d,_,_ in self._candidates))
        if D*R*K*4*12 > V72_TRAJECTORY_SCRATCH_BYTES:
            # Do not silently resume with incomplete prefix accumulators.
            self._future_disabled_day=True
            return None,'future_resource_envelope'
        q=np.zeros((D,R,K),np.float32)
        future=np.zeros_like(q)
        valid=np.zeros(D,bool)
        future_valid=np.zeros(D,bool)
        J=np.zeros(D,np.int32)
        penalty=np.zeros(D,float)
        for i,(d,off,pen) in enumerate(self._candidates):
            j=s+off
            k=d[0].shape[-1]
            penalty[i]=pen
            if 0<=j<288 and d[2][j]:
                q[i,:,:k]=d[0][j]
                J[i]=d[1][j]
                valid[i]=True
            jf=j+12
            if valid[i] and 0<=jf<288 and d[2][jf]:
                future[i,:,:k]=d[0][jf]
                future_valid[i]=True
        a=self._ratio(self._sum72)
        b=self._ratio(self._sum24)
        c=self._ratio(self._sum_all)
        recent_den=self._sum72[...,1]
        effective=recent_den/(recent_den+3.)
        room=effective[:,:R]*(.5*a[:,:R]+.2*b[:,:R]+.3*c[:,:R])
        now=((H-J)/(1+.5*(H+J)))**2
        agg=effective[:,R]*(.5*a[:,R]+.2*b[:,R]+.3*c[:,R])+.35*now*valid
        score=-6.*(.65*room+.35*agg[:,None])+penalty[:,None]
        result=None
        reason='no_aligned_history_target'
        if s+12>=288:
            reason='forecast_crosses_local_midnight'
        elif future_valid.any():
            score=np.where(future_valid[:,None],score,-1.e8)
            w=np.exp(score-score.max(0,keepdims=True))*future_valid[:,None]
            w/=w.sum(0,keepdims=True)
            result=np.einsum('dr,drc->rc',w,future,optimize=True).astype('float32')
            reason='trajectory10_completed_day_profile'
        # Strictly after forecasting, record observed old posterior discrepancy.
        v=np.zeros((R,K),np.float32)
        v[:,:C]=p
        d=.5*((np.sqrt(v[None])-np.sqrt(q))**2).sum(-1)
        conf=(.1+.9*np.maximum(1-v[None,:,0],1-q[:,:,0]))*valid[:,None]
        gw=(.1+.9*((H>0)|(J>0)))*valid
        err=np.zeros((D,R+1,2),float)
        err[:,:R,0]=d*conf
        err[:,:R,1]=conf
        err[:,R,0]=now*gw
        err[:,R,1]=gw
        t=self._prefix_count
        i=t%72
        old72=self._ring[i] if t>=72 else 0.
        old24=self._ring[(t-24)%72] if t>=24 else 0.
        self._sum72+=err-old72
        self._sum24+=err-old24
        self._sum_all+=err
        self._ring[i]=err
        self._prefix_count+=1
        return result,reason

    def _pack(self,p,map_count,future,reason,corrected,days,s,return_reason,H):
        count=np.arange(p.shape[-1])
        current=dict(supported=True,distribution=np.asarray(p).copy(),
                     count_values=count,expected_count=p@count,
                     map_count=map_count, map_supported=map_count is not None,
                     decoder='aggregate_constrained_product_of_marginals_MAP',
                     observed_aggregate=int(H),interval_minutes=(-5,0),
                     correction_applied=bool(corrected),reason=reason)
        if future is None:
            f=dict(supported=False,reason=return_reason,horizon_minutes=60,
                   interval_minutes=(55,60),
                   distribution=None,expected_count=None,mode_count=None,
                   conditioned_on_future_total=False)
        else:
            k=np.arange(future.shape[-1])
            f=dict(supported=True,reason=return_reason,horizon_minutes=60,
                   interval_minutes=(55,60),distribution=future.copy(),
                   count_values=k,expected_count=future@k,
                   mode_count=future.argmax(1),
                   decoder='unconditioned_per_room_marginal_mode',
                   conditioned_on_future_total=False)
        return dict(supported=True,method='clock10_current__trajectory10_future60',
                    controller_uses_prediction=False,current=current,
                    future_60min=f,completed_observed_weekdays=self._weekdays,
                    matching_history_days=int(days),observed_slot=s,
                    retained_history_bytes=self.retained_bytes())

    def step(self,posterior,raw_factor,head,hour,weekday,room_key=None):
        """One original supported sequential posterior, no future input.
        room_key identifies the same public ordered geometry/room list; reset
        on change. Invalid/discontinuous clocks reset only the shadow bank.
        """
        p=np.asarray(posterior,float)
        if not math.isfinite(float(head)):
            self.reset()
            return dict(supported=False,reason='invalid_current_aggregate',
                        controller_uses_prediction=False,current=None,future_60min=None)
        H=int(round(float(head)))
        if (p.ndim!=2 or p.shape[0]<1 or p.shape[1]!=H+1
                or H<0 or abs(float(head)-H)>1.e-5
                or not np.isfinite(p).all() or np.any(p<0)
                or not np.allclose(p.sum(1),1.,atol=1.e-8,rtol=0)
                or not np.isclose((p@np.arange(H+1)).sum(),H,atol=1.e-7,rtol=0)):
            self.reset()
            return dict(supported=False,reason='invalid_original_count_posterior',
                        controller_uses_prediction=False,current=None,future_60min=None)
        clock=self._clock(hour,weekday)
        reason='original_no_clock_history'
        if clock is None:
            self.reset()
            return self._pack(p,v72_trajectory_joint_map(p),None,reason,False,0,None,reason,H)
        tick,s,group=clock
        key=(p.shape[0],room_key)
        continuous=(self._last_tick is not None and
                    (tick-self._last_tick)%(7*288)==1 and self._signature==key)
        if not continuous:
            self.reset()
            reason='cold_or_discontinuous_history'
        else:
            reason='original_no_matching_history'
        self._signature=key
        try:
            if self._current_p is not None and s==0:
                self._commit()
            if self._current_p is None:
                self._start(len(p),p.shape[1],group)
            elif group!=self._group:
                raise ValueError('observed day clock inconsistent')
            self._grow(p.shape[1])
            p32=p.astype('float32')
            if H == 0:
                # The zero-total posterior cannot be tilted. Still count matching
                # days and update all historical, timing and future-forecast state.
                delta=None
                days=sum(bool(d[2][s]) for d in self._completed[self._group])
            else:
                delta,days=self._clock_delta(p32,s)
            current=p
            corrected=False
            if (delta is not None and np.max(np.abs(delta))>0.
                    and raw_factor is not None and H>0):
                factor=np.asarray(raw_factor,float)
                if factor.shape!=p.shape:
                    raise ValueError('captured factor shape')
                try:
                    current=v72_trajectory_condition_factor(factor,delta)
                    corrected=True
                    reason='clock10_factor_correction'
                except (ValueError,ArithmeticError,FloatingPointError):
                    current=p
                    reason='shadow_factor_abstention'
            elif days and raw_factor is None:
                reason='original_missing_preconditioning_factor'
            future,f_reason=self._future_and_advance(p32,H,s)
            # Original frozen posterior only; no corrected marginal stored.
            self._current_p[s]=0.
            self._current_p[s,:,:p.shape[1]]=p32
            self._current_h[s]=H
            self._current_valid[s]=True
            self._last_tick=tick
            m=v72_trajectory_joint_map(current)
            return self._pack(current,m,future,reason,corrected,days,s,f_reason,H)
        except (MemoryError,ValueError,ArithmeticError,FloatingPointError,IndexError):
            self.reset()
            reason='trajectory_shadow_abstention'
            return self._pack(p,v72_trajectory_joint_map(p),None,reason,False,0,s,reason,H)


"""Public experimental V72 count predictor; old admission path unchanged."""


class V72TrajectoryFinalReliabilityInference(V72FinalReliabilityInference):
    """Call the original guarded step exactly; attach shadow count predictions.

    Existing p_vacant_* / expected_count_now / admit_vacant fields are those
    of the original model and still drive the existing target projection.
    The new primary count forecaster is the separate count_prediction field.
    """
    def __init__(self, artifact):
        super().__init__(artifact)
        self.base = V72TrajectoryStateFilter(artifact['base_filter'])
        self._reset_trajectory_context()

    def _reset_trajectory_context(self):
        # Dropping the optional bank is allocation-free. Reconstruct it lazily
        # outside the original observer's step so even a shadow allocation
        # failure cannot invalidate the native guarded forecast/admission.
        self.trajectory_history = None
        self._observer_rows = None
        self._observer_key = None
        self._observer_tick = None
        self._observer_identity_untrusted = False

    def __deepcopy__(self, memo):
        # V71 may snapshot the speculative actor before choosing an action.
        # An optional-bank copy failure must not abort that native transaction.
        # Copy every original observer field normally; only the bank abstains.
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k != 'trajectory_history':
                setattr(new,k,copy.deepcopy(v,memo))
                continue
            try:
                new.trajectory_history = copy.deepcopy(v,memo)
            except Exception:
                memo.pop(id(v),None)
                new.trajectory_history = None
        return new

    def reset(self):
        super().reset()
        self._reset_trajectory_context()

    @staticmethod
    def _room_key(X, room_ids):
        if room_ids is not None:
            if isinstance(room_ids, (str, bytes)):
                raise ValueError('ordered room-id sequence required')
            supplied = tuple(room_ids)
            if any(v is None or isinstance(v,(list,tuple,dict,set,np.ndarray)) or
                   (isinstance(v,(float,np.floating)) and not math.isfinite(float(v))) or
                   not str(v).strip() for v in supplied):
                raise ValueError('missing or malformed public room id')
            ids = tuple(str(v) for v in supplied)
            if len(ids) != len(X) or len(set(ids)) != len(ids):
                raise ValueError('unique ordered public room ids required')
            return ids
        # Public static geometry only; used solely to detect mapping changes,
        # not as a learned room identity. Caller retains stable room order;
        # identical-geometry room permutations require explicit room_ids/reset.
        geometry = np.asarray(X, dtype=np.float32)[:,22:25]
        return np.where(np.isfinite(geometry), geometry, np.float32(np.nan)).tobytes()

    @staticmethod
    def _public_tick(G, G_valid):
        # Independent guard, not a call into the optional trajectory bank.
        # The organizer presents only local weekday and cyclic hour.
        if G_valid is not None and not (bool(G_valid[4]) and bool(G_valid[5])):
            return None
        hour,weekday=float(G[4]),float(G[5])
        if not (math.isfinite(hour) and math.isfinite(weekday)):
            return None
        v=12.*hour; n,wd=round(v),round(weekday)
        if (abs(v-n)>1.e-3 or abs(weekday-wd)>1.e-3 or
                not(0<=n<=288 and 0<=wd<=6)):
            return None
        return int(wd)*288+int(n)%288

    @staticmethod
    def _unsupported_prediction(reason, error_type=None):
        out = {'supported':False,'reason':reason,'controller_uses_prediction':False,
               'current':None,'future_60min':None}
        if error_type is not None:out['error_type']=error_type
        return out

    def step(self, X, G, X_valid=None, G_valid=None, raw_schedule=None, *,
             reset=False, room_ids=None):
        # Establish the identity and interval BEFORE the sequential state is
        # advanced. A validated changed mapping or noncontiguous public clock
        # invalidates position/lag evidence in both models, not just the bank.
        # This is redundant on the normal organizer path (actor already resets
        # on gaps/new scenarios) but essential for callers of the bare API.
        key = None;tick = None;key_error = None;clock_error = None
        try:
            key = self._room_key(X,room_ids)
        except Exception as exc:
            key_error = type(exc).__name__
        try:
            tick = self._public_tick(G,G_valid)
        except Exception as exc:
            clock_error = type(exc).__name__
        rows = len(X)
        if self._observer_rows is not None:
            changed_rows = rows != self._observer_rows
            changed_key = key is not None and (self._observer_identity_untrusted or
                           (self._observer_key is not None and key != self._observer_key))
            broken_clock = (clock_error is None and
                            (tick is None or self._observer_tick is None or
                             (tick-self._observer_tick)%(7*288)!=1))
            reset = bool(reset or changed_rows or changed_key or broken_clock)
        # Do not catch original-model errors in the shadow exception handler.
        original = super().step(X,G,X_valid,G_valid,raw_schedule,reset=reset)
        if not original.get('supported',False) or self.base._trajectory_raw_frame is None:
            self._reset_trajectory_context()
            original['count_prediction'] = self._unsupported_prediction('original_guard_unsupported')
            return original
        self._observer_rows = rows
        if key is not None:
            self._observer_key = key
            self._observer_identity_untrusted = False
        elif room_ids is not None and key_error is not None:
            # This ambiguous frame cannot authenticate room correspondence.
            # Preserve its old output, but the next verified mapping starts
            # fresh before old positional state is consumed again.
            self._observer_identity_untrusted = True
        self._observer_tick = tick
        # The old predictor is already computed, and no new optional code
        # may invalidate it or its state. Includes exceptional memory failure.
        try:
            if key_error is not None or clock_error is not None:
                self.trajectory_history = None
                error = key_error or clock_error
                reason = 'invalid_room_identity' if key_error is not None else 'invalid_shadow_clock'
                original['count_prediction'] = self._unsupported_prediction(reason,error)
            else:
                if self.trajectory_history is None:self.trajectory_history = V72TrajectoryHistory()
                posterior,factor = self.base._trajectory_raw_frame
                hour, weekday = (G[4],G[5]) if tick is not None else (np.nan,np.nan)
                original['count_prediction'] = self.trajectory_history.step(posterior,factor,G[0],hour,weekday,key)
        except Exception as exc:
            # The observer state and every old field remain exactly as computed.
            # Do not call arbitrary shadow reset code again on an error path.
            self.trajectory_history = None
            original['count_prediction'] = self._unsupported_prediction('shadow_prediction_exception',type(exc).__name__)
        return original


class V72TrajectoryBackend:
    """V72 final backend; retains historical projection keys and threshold."""
    def __init__(self, artifact):
        self.model=V72TrajectoryFinalReliabilityInference(artifact)
        self.threshold=float(artifact['admission_threshold'])

    def reset(self):
        self.model.reset()

    def step(self,X,G,raw_schedule=None,*,room_ids=None,reset=False):
        p=self.model.step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),
                          raw_schedule=raw_schedule,room_ids=room_ids,reset=reset)
        return dict(**p,vacancy_now=p['p_vacant_now'],
                    vacancy_action=p['p_vacant_action'],threshold=self.threshold)


# V72 count-first research output; keep old target projection fields.
V72Backend = V72TrajectoryBackend

class TransferPolicy(TransferPolicy):
    def get_occupancy_prediction(self):
        """Last selected actor count prediction; not an HVAC action or admission."""
        last=getattr(self.actor,'_v72_last',None)
        pred=last.get('prediction') if last else None
        return copy.deepcopy(pred.get('count_prediction')) if pred else None


"""Pure completed-day causal occupancy intent. No simulator, truth or reward API."""

def v73_profile_mass(days, rooms, slot):
    """Return lower empirical occupancy mass profile for action-aligned 13 bins.

    V72's completed original posterior rows represent intervals [s,s+5min).
    At decision slot k, the official reward interval is bin k+1; the 60-min
    lead uses that bin through k+13 inclusive. No cross-day extrapolation.
    """
    if not isinstance(slot,(int,np.integer)) or not 1<=slot<=274 or rooms<1:
        return None
    profiles=[]
    for d in list(days)[-10:]:
        if not isinstance(d,(tuple,list)) or len(d)!=3:
            return None
        p,h,valid=d
        if not (isinstance(p,np.ndarray) and p.ndim==3 and p.shape[:2]==(288,rooms)
                and p.shape[2]>=1 and h.shape==(288,) and valid.shape==(288,)):
            return None
        if not np.all(valid):continue # full completed observed days only
        selected=p[slot+1:slot+14]
        if (not np.isfinite(selected).all() or np.any(selected<0.)
                or not np.allclose(selected.sum(axis=2),1.,atol=2.e-6,rtol=0.)):
            return None
        profiles.append(np.clip(1.-selected[:,:,0],0.,1.))
    if len(profiles)<3:return None
    x=np.asarray(profiles,dtype=float)
    return np.quantile(x,.25,axis=0),len(x)



"""Forecast-conditioned V73 soft readiness on exact V72; no oracle or RL residual."""
V73_PLANNER_ENABLED=True

def _v73_complete_zone_map(b):
    """Authenticate the static organizer room -> sensor -> actuator map once per episode.

    The native parser can skip a missing zone or accept repeated identifiers.
    Its permissive fallback stays untouched; only the optional planner abstains.
    """
    try:
        meta=b.building_meta_data
        assignments=meta['ahu_zone_assignments']
        fields=list(meta['observation_field_names'])
        controls=meta['zone_action_indices']
        if not assignments or len(assignments)!=len(b.ahus):return False
        # The base policy uses numeric AHU order. Verify the parsed physical
        # rows, not just the number of learned-row features.
        def order(key):
            m=re.search(r"\d+",str(key))
            return (int(m.group()) if m else -1,str(key))
        rooms=set();sensors=set();actions=set()
        # Do not let native integer casts or a set conceal aliased commands.
        plant_indices=[]
        for field,parsed in (('temp_indices',b.supply_indices),
                             ('pressure_indices',b.pressure_indices),
                             ('recirculation_indices',b.recirc_indices),
                             ('water_indices',b.water_indices)):
            raw=list(meta[field])
            if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer))
                   or not 0<=i<b.n_continuous for i in raw):return False
            if raw!=parsed:return False
            plant_indices.extend(raw)
        plant=set(plant_indices)
        if len(plant)!=len(plant_indices):return False
        for key,unit in zip(sorted(assignments,key=order),b.ahus):
            declared=assignments[key]
            if not declared or len(declared)!=len(unit['zones']):return False
            for room,zone in zip(declared,unit['zones']):
                vav=str(room).replace('room_','VAV_')
                name=vav+'_zone_air_temperature_sensor'
                idx=zone['temperature']
                if (vav in rooms or fields.count(name)!=1 or idx in sensors or
                        not 0<=idx<len(fields) or fields[idx]!=name):return False
                rooms.add(vav);sensors.add(idx)
                for role,field in (('damper','supply_air_damper_percentage_command'),
                                   ('valve','reheat_valve_percentage_command')):
                    a=zone[role]
                    if (isinstance(a,(bool,np.bool_)) or not isinstance(a,(int,np.integer))
                            or a!=controls[vav][field] or not 0<=a<b.n_continuous
                            or a in actions or a in plant):return False
                    actions.add(a)
        observed={i for i,f in enumerate(fields)
                  if str(f).startswith('VAV_') and str(f).endswith('_zone_air_temperature_sensor')}
        return bool(rooms) and rooms==set(controls) and sensors==observed
    except Exception:
        return False

class _V73PlannerTankGuard(V71TankSafety):
    def prepare(self, baseline, obs, actor):
        old=self.rate_transition_contradictions
        super().prepare(baseline,obs,actor)
        actor._v73_planner_blocked=bool(not self.valid or self.rate_transition_contradictions!=old
            or self.fault_latched or self.outstanding_unverified or self.actual!=self.reference)

def _v73_validate_count_distribution(obj,n):
    if not isinstance(obj,dict) or not obj.get('supported'):return None
    p=np.asarray(obj.get('distribution'),dtype=float)
    values=np.asarray(obj.get('count_values'))
    if (p.ndim!=2 or p.shape[0]!=n or p.shape[1]<1 or values.shape!=(p.shape[1],)
            or not np.array_equal(values,np.arange(p.shape[1]))
            or not np.isfinite(p).all() or np.any(p<0.) or not np.allclose(p.sum(1),1.,atol=2.e-6,rtol=0.)):
        return None
    return p

def _v73_soft_urgency(actor,baseline,people):
    """Same-step V72 selected inference and completed old posterior only."""
    pred=actor._v72_prediction
    if not (actor._v72_ready and actor._v72_called and actor._v72_mapping_owner is baseline
            and actor._v72_room_valid is not None and np.all(actor._v72_room_valid)):
        return None,'v72_unsupported'
    cp=pred.get('count_prediction') if isinstance(pred,dict) else None
    if not isinstance(cp,dict) or not cp.get('supported'):return None,'count_unsupported'
    n=len(actor.response.gain)
    if n<1 or actor._v72_room_valid.shape!=(n,):return None,'room_mapping'
    if (not math.isfinite(float(people)) or float(people)<0.
            or abs(float(people)-round(float(people)))>1.e-5):
        return None,'aggregate'
    count=int(round(float(people)))
    current=cp.get('current');future=cp.get('future_60min')
    p=_v73_validate_count_distribution(current,n);f=_v73_validate_count_distribution(future,n)
    if p is None or f is None:return None,'count_unsupported'
    if (p.shape[1]!=count+1 or current.get('observed_aggregate')!=count
            or tuple(current.get('interval_minutes',()))!=(-5,0)
            or tuple(future.get('interval_minutes',()))!=(55,60)
            or future.get('conditioned_on_future_total') is not False
            or abs(float((p@np.arange(p.shape[1])).sum())-count)>1.e-4):
        return None,'count_contract'
    tick=actor._v72_call_tick
    hist=getattr(getattr(actor._v72_model,'model',None),'trajectory_history',None)
    if (not isinstance(tick,(int,np.integer)) or hist is None or hist._last_tick!=tick):
        return None,'clock'
    slot=tick%288;group=int((tick//288)>=5)
    if (not 1<=slot<=274 or cp.get('observed_slot')!=(slot-1)%288 or hist._group!=group):
        return None,'day_boundary'
    if not all(np.isfinite(v).all() for v in (actor.response.gain,actor.response.sigma,actor.response.last)):
        return None,'thermal_inputs'
    if np.any(np.asarray(actor.response.gain)<=0.) or np.any(np.asarray(actor.response.sigma)<0.):
        return None,'thermal_inputs'
    result=v73_profile_mass(hist._completed[group],n,slot)
    if result is None:return None,'history_support'
    profile,days=result
    weighted=profile*(13.-np.arange(13))[:,None]/13.
    urgency=np.max(weighted,axis=0)*np.clip(1.-f[:,0],0.,1.)
    if not np.isfinite(urgency).all():return None,'history_numeric'
    return dict(urgency=np.clip(urgency,0.,1.),lead_slot=np.argmax(weighted,axis=0),
        matching_complete_days=int(days),forecast_slot=int(slot),
        future60_occupancy_mass=np.clip(1.-f[:,0],0.,1.),
        current_occupancy_mass=np.clip(1.-p[:,0],0.,1.)), 'supported'

def _v73_tighten_band(actor,baseline,sl,current,idle,low,high,urgency,in_service):
    """Only original-demand positive readiness; return None if unsupported."""
    lo,hi=map(float,baseline.comfort)
    arrays=(current,idle,low,high,urgency,np.asarray(actor.response.gain[sl],dtype=float))
    if (hi-lo<=.4 or any(np.asarray(x).shape!=np.asarray(current).shape or not np.isfinite(x).all() for x in arrays)
            or np.any(low>high) or np.any(urgency<0.) or np.any(urgency>1.)):
        return None,'invalid_target'
    g=arrays[-1]
    if np.any(g<=0.):return None,'invalid_target'
    orig=np.clip(np.zeros(len(g)),(low-idle)/g,(high-idle)/g)
    if float(np.max(np.abs(orig)))<.06:return None,'no_native_demand'
    vacant=(low<lo-.5)&(high>hi+.5)
    if actor.tail_safe and any(actor._emergency_risk(current,idle,~vacant,lo,hi,bool(in_service))):
        return None,'native_emergency_guard'
    heating=(orig>.02)&(idle<lo+.10)&(low<lo+.10)
    cooling=(orig<-.02)&(idle>hi-.10)&(high>hi-.10)
    a=np.where(heating,low+np.minimum(.10*urgency,np.maximum(0.,lo+.10-low)),low)
    z=np.where(cooling,high-np.minimum(.10*urgency,np.maximum(0.,high-hi+.10)),high)
    if np.any(a>z) or np.any(a<low) or np.any(z>high):
        return None,'invalid_target'
    new=np.clip(np.zeros(len(g)),(a-idle)/g,(z-idle)/g)
    new_vacant=(a<lo-.5)&(z>hi+.5)
    # Dispatch reconstructs this mask from the final bands. Crossing its
    # threshold can turn a previously acceptable vacant-room temperature
    # into an active-room emergency after the pre-check above.
    if (not np.array_equal(new_vacant,vacant) or np.any((orig==0.)&(new!=0.))
            or np.any(orig*new<0.) or np.any(a-low>.100000000001) or np.any(high-z>.100000000001)):
        return None,'target_contract'
    k=int(np.count_nonzero((a!=low)|(z!=high)))
    if not k:return None,'no_target_change'
    # Native dispatch reconstructs idle from the lower power bound. Recheck
    # its actual post-tightening inputs (including rounding at the threshold).
    if actor.tail_safe:
        dispatch_idle=a-g*((a-idle)/g)
        if any(actor._emergency_risk(current,dispatch_idle,~new_vacant,lo,hi,bool(in_service))):
            return None,'native_emergency_guard'
    return (a,z,k),'tightened'

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v73_planning_intent=None
        self._v73_planner_diag={}
        self._v73_planner_blocked=True
    def _v73_note(self,k,n=1):
        d=getattr(self,'_v73_planner_diag',None)
        if d is None:self._v73_planner_diag=d={}
        d[k]=d.get(k,0)+int(n)

    def apply(self,b,obs,nominal):
        self._v73_planning_intent=None
        self._v73_planner_diag={}
        return super().apply(b,obs,nominal)

    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        # Same-step V72 targets/inference already executed normally.
        self._v73_planning_intent=None
        if not V73_PLANNER_ENABLED:return low,high
        self._v73_note('decision_hook_calls')
        if not getattr(baseline,'_v73_complete_mapping',False):
            self._v73_note('room_mapping');return low,high
        if getattr(self,'_v73_planner_blocked',True):
            self._v73_note('storage_abstention');return low,high
        try:
            intent,reason=_v73_soft_urgency(self,baseline,people)
            if intent is None:
                self._v73_note(reason);return low,high
            self._v73_planning_intent=intent
            self._v73_note('supported_calls')
            self._v73_note('positive_intent_rooms',np.count_nonzero(intent['urgency']>0.))
            # Do not fake schedule, occupancy or plant context. The native
            # pre-recovery function below handles its own exact bands.
            if not (now and not self.ctx_empty and not self.ctx_eod_off):
                return low,high
            a,z=low.copy(),high.copy()
            changes=0
            for u in baseline.ahus:
                sl=self.slices.get(id(u))
                if sl is None:continue
                q,why=_v73_tighten_band(self,baseline,sl,current[sl],idle[sl],low[sl],high[sl],
                            intent['urgency'][sl],True)
                if q is None:
                    self._v73_note(why);continue
                a[sl],z[sl],k=q
                changes+=k
            if changes:self._v73_note('active_target_rooms',changes)
            return a,z
        except Exception:
            # Optional planner must fail closed without resetting the
            # original V72 observer or changing native storage state.
            self._v73_planning_intent=None
            self._v73_note('planner_exception')
            return low,high

    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        native=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        # Native None/no action and native flush remain exactly unchanged.
        if (not V73_PLANNER_ENABLED or native is None or native[2]
                or self._v73_planning_intent is None):
            return native
        try:
            low,high,flush=native
            q,reason=_v73_tighten_band(self,baseline,sl,current,idle,low,high,
                      self._v73_planning_intent['urgency'][sl],False)
            if q is None:
                self._v73_note(reason);return native
            a,z,k=q
            self._v73_note('recovery_target_rooms',k)
            return a,z,flush
        except Exception:
            self._v73_note('planner_exception')
            return native

class TransferPolicy(TransferPolicy):
    """Causal positive-only readiness; original V72 occupancy still active."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        if V73_PLANNER_ENABLED:
            self.storage_safety=_V73PlannerTankGuard()
            self.baseline._v73_complete_mapping=_v73_complete_zone_map(self.baseline)
        self.v73_planner_statistics={}
    def get_action(self,obs):
        answer=super().get_action(obs)
        for k,v in getattr(self.actor,'_v73_planner_diag',{}).items():
            self.v73_planner_statistics[k]=self.v73_planner_statistics.get(k,0)+int(v)
        return answer
    def get_planning_intent(self):
        """Defensive copy of the last selected actor's causal readiness intent."""
        q=getattr(self.actor,'_v73_planning_intent',None)
        return copy.deepcopy(q) if q is not None else None


"""V74 experiment: evaluate service alternatives against executed native AHU dispatch.

Readiness forecasts create hypotheses; do not directly alter service targets.
Vacancy selection, equipment guards and tank transaction remain native.
"""
V74_SERVICE_ENABLED = True


V80_EQUIV_ENABLED = True

def _v80_inverse_dry_rows(ref, idle, gain, demand, returning, outside, *,
                          air_scale, min_peak, min_damper, max_recirc,
                          max_air, sat_grid):
    """Generate at most two quantized colder-SAT candidates at equal nominal service.

    Preserve T*=(idle+gain*a*S)/(1+gain*a) at each room by solving
    C=(idle-T*)/gain, a_new=C/(T*-S_new), with no water/reheat.
    These are hypotheses; V78's unchanged robust scorer decides.
    """
    sat0, rc0, pk0, dm0, ar0, vl0, _ = ref
    idle,gain,demand,ar0,vl0 = [np.asarray(v,dtype=float) for v in
                               (idle,gain,demand,ar0,vl0)]
    if (idle.ndim!=1 or not idle.size or any(v.shape!=idle.shape or
            not np.isfinite(v).all() for v in (idle,gain,demand,ar0,vl0))
            or not all(map(math.isfinite,(sat0,rc0,pk0,returning,outside,
                    air_scale,min_peak,min_damper,max_recirc,max_air)))
            or air_scale<=0. or not 0.<min_peak<=1.60
            or not 0.<=min_damper<=1. or not 0.<=rc0<=max_recirc
            or max_air<=0. or np.any(gain<=0.)
            or np.any(vl0!=0.) or np.any(demand>0.)
            or not np.any(demand<0.) or np.any(ar0<=0.)):
        return []
    # Match the native scorer's recirculation convention. Command recirc is
    # already quantized by the incoming native action; verify its roundtrip.
    rc_cmd=np.float32(2.*rc0-1.)
    rc_dec=(float(rc_cmd)+1.)*.5
    # The telemetry command encoding has a represented ceiling (.7 may
    # decode a few ulps above .7); reject material differences, and verify
    # modeled service with the roundtrip rather than clipping airflow.
    if abs(rc_dec-rc0)>1e-7 or rc_dec>max_recirc+1e-7:
        return []
    mixed = rc0*returning + (1.-rc0)*outside
    mixed_cmd = rc_dec*returning + (1.-rc_dec)*outside
    supply0=min(sat0,mixed)
    ref_temp=(idle+gain*ar0*supply0)/(1.+gain*ar0)
    # Use the stable equivalent power identity, avoiding cancellation
    # when idle and T* differ by only a few floating-point ulps.
    cooling=ar0*(ref_temp-supply0)
    if np.any(~np.isfinite(cooling)) or np.any(cooling<=0.):
        return []
    grid={285.0,*[float(s) for s in sat_grid if math.isfinite(float(s))
                  and 285.<=float(s)<=305.]}
    lower=[s for s in grid if s < supply0-1e-6]
    if not lower:
        return []
    targets=sorted({min(lower),max(lower)},reverse=True)
    rows=[]
    for target in targets:
        sat_cmd=np.float32((target-295.)/10.)
        sat=295.+10.*float(sat_cmd)
        supply=min(sat,mixed)
        supply_cmd=min(sat,mixed_cmd)
        if supply>=supply0-1e-6 or not 285.<=sat<=305.:
            continue
        gap=ref_temp-supply
        if np.any(gap<=0.):
            continue
        req=cooling/gap
        p_req=max(min_peak,float(np.max(req))/air_scale)
        if not math.isfinite(p_req) or p_req>min(1.60,pk0)+1e-9:
            continue
        p32=np.float32(.2*p_req*p_req-1.)
        p=math.sqrt(max(0.,5.*(float(p32)+1.)))
        if p<p_req:
            p32=np.nextafter(p32,np.float32(np.inf))
            p=math.sqrt(max(0.,5.*(float(p32)+1.)))
        if not min_peak<=p<=1.60+1e-7 or p>pk0+1e-7:
            continue
        damper_req=req/(air_scale*p)
        if np.any(damper_req<min_damper-1e-12) or np.any(damper_req>1.+1e-12):
            continue  # Minimum flow prevents equivalence; never force clipping.
        d32=(2.*damper_req-1.).astype(np.float32)
        d=(d32.astype(float)+1.)*.5
        # Round upwards only for float32 boundary representation of the
        # equipment floor. Reject if this breaks thermal equivalence.
        below=d<min_damper
        if np.any(below):
            d32[below]=np.nextafter(d32[below],np.float32(np.inf))
            d=(d32.astype(float)+1.)*.5
        ar=air_scale*p*d
        if (np.any(d<min_damper) or np.any(d>1.)
                or not np.isfinite(ar).all() or ar.sum()>max_air
                or np.any(ar>ar0+1e-7) or not ar.sum()<ar0.sum()-1e-7):
            continue
        # Check both the modeled row and actual float32 command reconstruction.
        for s in (supply,supply_cmd):
            predicted=(idle+gain*ar*s)/(1.+gain*ar)
            if np.max(np.abs(predicted-ref_temp))>2e-6:
                break
        else:
            rows.append((sat,rc0,p,d,ar,np.zeros_like(vl0),
                         'equiv_cold_sat_less_air'))
    return rows

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self, baseline, now, soon, people, low, high, current, idle):
        # Keep original intent support checks and causal history but do not
        # execute any target corrections before the marginal comparison.
        super()._v73_plan_targets(baseline, now, soon, people, low, high, current, idle)
        self._v73_planner_diag.pop('active_target_rooms', None)
        return low, high

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        # Pure native recovertargets; do not change pre-opening control in this
        # first active-service-only experiment. Preserve V73 intent diagnostics.
        intent = self._v73_planning_intent
        try:
            self._v73_planning_intent = None
            return super()._pre_recovery_targets(outside, current, idle, sl, baseline)
        finally:
            self._v73_planning_intent = intent

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        result = super().dispatch(unit, outside, current, demand, lower, low, high,
                                  continuous, discrete, flush_only=flush_only)
        sl = self.slices.get(id(unit))
        if (not V74_SERVICE_ENABLED or sl is None or flush_only or not self.ctx_now
                or self.ctx_empty or self.ctx_eod_off or self._v73_planning_intent is None
                or not discrete[unit['run']] or not self.mpc_enabled):
            return result
        self._v73_note('v74_service_comparison_calls')
        try:
            evaluated = self._v74_compare_service(unit, outside, current, demand, lower, low, high,
                                                  continuous, result, sl)
        except Exception:
            self._v73_note('v74_score_exception')
            return result
        if evaluated is None:
            return result
        sat, recirc, peak, damper, air, valve, supply, label = evaluated
        # Commit only after every check succeeds. Keep native on/off; parent
        # will issue one shared water pressure from ALL returned absolute valves.
        continuous[unit['pressure']] = np.clip(.2 * peak ** 2 - 1., -1., 1.)
        continuous[unit['supply']] = np.clip((sat-295.)/10., -1., 1.)
        continuous[unit['recirc']] = np.clip(2.*recirc - 1., -1., 1.)
        for zone, opening in zip(unit['zones'], damper):
            continuous[zone['damper']] = np.clip(2.*opening-1.,-1.,1.)
        heat = np.minimum(valve*self.WATER*max(0.,350.-supply),
                          air*np.maximum(0.,self.DISCHARGE-supply))
        self._v73_note('v74_service_changes')
        self._v73_note('v74_selected_'+label)
        # Reuse the native active-target diagnostic counter to denote candidate
        # activation (not target tightening).
        self._v73_note('active_target_rooms', int(np.count_nonzero(
            (air != result[0]) | (valve != result[2]))))
        return air, air*supply+heat, valve

    def _v74_compare_service(self, unit, outside, current, demand, lower, low, high, c, native, sl):
        b = self.baseline
        real_low, real_high = map(float,b.comfort)
        gain = self.response.gain[sl]
        sigma = self.response.sigma[sl]
        mem = self.response.memory[sl]
        idle = low - gain*lower
        n = len(current)
        urgency = self._v73_planning_intent['urgency'][sl]
        arrays = (current, demand, low, high, gain, sigma, mem, idle, urgency, native[0], native[2])
        if (any(np.shape(x)!=(n,) or not np.isfinite(x).all() for x in arrays)
                or np.any(gain<=0.) or np.any(sigma<0.) or np.any(low>high)
                or not np.isfinite(self.ctx_tank) or not 310.<=self.ctx_tank<=350.
                or not np.isfinite(outside) or np.any(urgency<0.) or np.any(urgency>1.)):
            self._v73_note('v74_invalid_input'); return None
        vacant=(low<real_low-.5)&(high>real_high+.5)
        if any(self._emergency_risk(current,idle,~vacant,real_low,real_high,True)):
            self._v73_note('v74_native_emergency'); return None
        if not np.any(~vacant):
            return None
        area=self.areas[id(unit)]
        returning=float(np.dot(area,current))
        sat=295.+10.*float(c[unit['supply']])
        recirc=(float(c[unit['recirc']])+1.)/2.
        if not all(map(math.isfinite,(sat,recirc,float(c[unit['pressure']])))):
            return None
        peak=math.sqrt(max(0.,5.*(float(c[unit['pressure']])+1.)))
        damper=np.array([(float(c[z['damper']])+1.)/2. for z in unit['zones']])
        air=np.asarray(native[0],dtype=float)
        valve=np.asarray(native[2],dtype=float)
        if (peak<=0. or not np.allclose(air,self.AIR*peak*damper,rtol=2e-6,atol=2e-6)
                or np.any(valve<0.) or np.any(valve>1.)):
            self._v73_note('v74_native_physics_mismatch');return None
        # Since AHUs are evaluated sequentially and share one pump, each
        # accepted first action must be componentwise no worse in *sum/max
        # absolute valve opening*. That is sufficient for nonincrease of
        # sum(openings) * global_max(openings)^2, not proof of actual meters.
        # The constraint also bars a new water demand on an originally dry AHU.
        native_sum, native_max=float(valve.sum()),float(valve.max())
        rows=[(sat,min(recirc,.70),peak,damper,self.AIR*peak*damper,valve,'native')]
        # Existing uncertainty-adaptive margin determines the largest safe
        # signed move: no room is deliberately moved outside the comfort band,
        # and admitted vacant bands are unchanged.
        safe_margin=np.clip(self.base_margin+self.sigma_mult*sigma,.015,.095)
        active=~vacant
        # Test native V73 tightening as hypothesis, not a command, alongside
        # relaxation toward the uncertainty-adaptive boundary and a midpoint.
        q,_=_v73_tighten_band(self,b,sl,current,idle,low,high,urgency,True)
        proposals=[]
        if q is not None:proposals.append(('ready',q[0],q[1]))
        target_lo=np.where(active,np.minimum(low,np.maximum(real_low,real_low+safe_margin*(1.-urgency))),low)
        target_hi=np.where(active,np.maximum(high,np.minimum(real_high,real_high-safe_margin*(1.-urgency))),high)
        proposals += [('trim',target_lo,target_hi),('trim_mid',.5*(low+target_lo),.5*(high+target_hi))]
        limits=self._running_limits()
        for kind,a,z in proposals:
            if np.array_equal(a,low) and np.array_equal(z,high):continue
            if (np.any(a>z) or not np.array_equal((a<real_low-.5)&(z>real_high+.5),vacant)):
                continue
            l=(a-idle)/gain
            new=np.clip(np.zeros(n),l,(z-idle)/gain)
            # Do not create a new demand or reverse any room's native demand.
            if np.any((demand==0.)&(new!=0.)) or np.any(demand*new<0.):continue
            rr,ss,cc,pp,dd,aa,vv,labels=self._build_candidates(
                 outside,returning,current,idle,gain,a,z,real_low,real_high,new,l,vacant)
            live = np.flatnonzero(rr)
            if not live.size:
                continue
            s, r, p = ss[live], cc[live], pp[live]
            if limits is None:
                dm = np.stack([dd[i] for i in live])
                ar, vl = aa[live], vv[live]
            else:
                r, p, dm, ar, vl = self._v76_project_rows(
                    limits, r, p, aa[live], s, returning, outside, l, a)
            # Every predicate from the original per-row guard, along the room axis.
            # Negate its ">" tests explicitly (including NaN comparison semantics).
            feasible = (np.isfinite(dm).all(1) & np.isfinite(ar).all(1) & np.isfinite(vl).all(1)
                        & np.isfinite(s) & np.isfinite(r) & np.isfinite(p)
                        & (p>0.) & (p<=math.sqrt(10.)) & (s>=285.) & (s<=305.) & (r>=0.) & (r<=.70)
                        & (dm>=0.).all(1) & (dm<=1.).all(1) & (vl>=0.).all(1) & (vl<=1.).all(1)
                        & np.isclose(ar, (self.AIR*p)[:,None]*dm, rtol=1e-8, atol=1e-8).all(1)
                        & ~(vl.sum(axis=1)>native_sum+1e-12) & ~(vl.max(axis=1)>native_max+1e-12))
            keep = np.flatnonzero(feasible)
            if not keep.size:
                continue
            qs = 295.+10.*((s[keep]-295.)/10.).astype(np.float32).astype(float)
            qr = np.minimum(((2.*r[keep]-1.).astype(np.float32).astype(float)+1.)/2., .70)
            pq = 5.*((.2*p[keep]*p[keep]-1.).astype(np.float32).astype(float)+1.)
            qd = ((2.*dm[keep]-1.).astype(np.float32).astype(float)+1.)/2.
            for j, k in enumerate(keep):
                # Use the same scalar libm sqrt as the original.
                qp = math.sqrt(max(0., float(pq[j])))
                qar = self.AIR * qp * qd[j]
                row = (float(qs[j]), float(qr[j]), qp, qd[j], qar, vl[k], kind+'_'+labels[live[k]])
                if any(_v75_candidate_equal(row, old) for old in rows):
                    continue
                rows.append(row)
        # New round-2 hypothesis bank, independent of signed target changes.
        # Optimize fan pressure for preserved *commanded* ventilation and SAT
        # at fixed airflow by analytically preserving nominal coil+air service.
        # Retain exact original guards and score continuation below.
        ref=rows[0];sat0,rc0,pk0,dm0,ar0,vl0,_=ref
        min_peak=limits.min_peak if limits is not None else 1.
        min_damper=limits.min_damper if limits is not None else .10
        # Minimum pressure capable of supplying the same flow to every room.
        target_peak=max(min_peak,float(np.max(ar0))/self.AIR)
        # Round upwards if the nearest representable pressure cannot supply
        # the hottest/most demanding room. Do not reduce ventilation on purpose.
        p32=np.float32(.2*target_peak**2-1.)
        if math.sqrt(max(0.,5.*(float(p32)+1.)))<target_peak:
            p32=np.nextafter(p32,np.float32(np.inf))
        pknew=math.sqrt(max(0.,5.*(float(p32)+1.)))
        if pknew<pk0-1e-8 and pknew>=min_peak-1e-8:
            dm_req=ar0/(self.AIR*pknew)
            if np.all(dm_req>=min_damper-1e-8) and np.all(dm_req<=1.+1e-9):
                dmnew=(np.asarray(2.*np.clip(dm_req,min_damper,1.)-1.,dtype=np.float32).astype(float)+1.)/2.
                arnew=self.AIR*pknew*dmnew
                if np.allclose(arnew,ar0,atol=2e-7,rtol=2e-7):
                    rows.append((sat0,rc0,pknew,dmnew,arnew,vl0,'equiv_pressure'))
                    self._v73_note('v74_equiv_pressure_proposals')

        mixed=rc0*returning+(1.-rc0)*outside
        supply0=min(sat0,mixed)
        nominal_tank=350. if self.instant_boiler is True else self.ctx_tank
        old_heat=np.minimum(vl0*self.WATER*max(0.,nominal_tank-supply0),
                            ar0*max(0.,self.DISCHARGE-supply0))
        positive=ar0>1e-9
        if positive.any():
            # No room with zero reheat may be given warmer air at the same
            # airflow. The tightest room determines the maximum common SAT.
            bump=min(max(0.,mixed-supply0),max(0.,305.-supply0),
                     max(0.,float(np.min(old_heat[positive]/ar0[positive]))))
            if bump>1e-5:
                for frac in (.5,1.):
                    sat_new=295.+10.*float(np.float32((supply0+frac*bump-295.)/10.))
                    supply_new=min(mixed,sat_new)
                    req=old_heat-ar0*(supply_new-supply0)
                    cap=self.WATER*max(0.,nominal_tank-supply_new)
                    if (supply_new<=supply0 or not 285.<=sat_new<=305. or cap<=0.
                            or np.any(req< -1e-8) or np.any(req>ar0*max(0.,self.DISCHARGE-supply_new)+1e-8)):
                        continue
                    vnew=np.maximum(0.,req)/cap
                    if (np.max(vnew)>native_max+1e-12 or vnew.sum()>native_sum+1e-12 
                            or np.max(vnew)>1. or not np.isfinite(vnew).all()):
                        continue
                    rows.append((sat_new,rc0,pk0,dm0,ar0,vnew,'equiv_warm_sat'))
                    self._v73_note('v74_equiv_sat_proposals')
        # Round 3: expand physically service-equivalent warmer SAT
        # through increased airflow where required. No room's native airflow
        # is deliberately reduced, and inverse coil heat preserves nominal
        # first-step native thermal service under the estimated tank.
        if positive.any() and mixed>supply0+1e-5:
            ref_temp=(idle+gain*(ar0*supply0+old_heat))/(1.+gain*ar0)
            q=(ref_temp-idle)/gain
            # Maximum safe normal flow and common fan pressure constraints.
            maxcap=self.MAX_FLOW_M3_S
            if self.adaptive_hvac and self.hvac_id is not None:
                maxcap=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False)
            max_air=float(maxcap)*self.AIR_RHO_CP
            # Thermal balance gives upper bound where a cooling demand cannot
            # be provided even at the total AHU airflow ceiling.
            cool=q<0.
            upper=min(305.,mixed)
            if cool.any() and max_air>0.:
                upper=min(upper,float(np.min(ref_temp[cool]+q[cool]/max_air)))
            targets=set(s for s in self.SAT_CANDIDATES if supply0<s<=upper)
            if upper>supply0:targets.update((upper,.5*(upper+supply0)))
            for t_sat in sorted(targets):
                sat_new=295.+10.*float(np.float32((t_sat-295.)/10.))
                supply_new=min(sat_new,mixed)
                gap=ref_temp-supply_new
                if np.any(cool & (gap<=0.)) or supply_new<=supply0:continue
                with np.errstate(divide='ignore',invalid='ignore'):
                    required=np.where(cool,np.maximum(0.,-q/np.maximum(gap,1e-12)),0.)
                ar_req=np.maximum(ar0,required)
                pk=max(min_peak,float(np.max(ar_req))/self.AIR)
                if pk>1.60:continue # existing normal-dispatch bound
                par=np.float32(.2*pk**2-1.)
                if math.sqrt(max(0.,5.*(float(par)+1.)))<pk:
                    par=np.nextafter(par,np.float32(np.inf))
                pk=math.sqrt(max(0.,5.*(float(par)+1.)))
                dm_req=np.clip(ar_req/(self.AIR*pk),min_damper,1.)
                dm=(np.asarray(2.*dm_req-1.,dtype=np.float32).astype(float)+1.)/2.
                ar=self.AIR*pk*dm
                if (ar.sum()>max_air or np.any(ar<ar0-2e-7) or np.any(ar<ar_req-2e-7)):
                    continue
                new_heat=q-ar*(supply_new-ref_temp)
                cap=self.WATER*max(0.,nominal_tank-supply_new)
                if (cap<=0. or np.any(new_heat< -2e-7) or 
                        np.any(new_heat>ar*max(0.,self.DISCHARGE-supply_new)+1e-8)):
                    continue
                vnew=np.maximum(0.,new_heat)/cap
                if (not np.isfinite(vnew).all() or np.max(vnew)>native_max+1e-12
                        or vnew.sum()>native_sum+1e-12 or np.max(vnew)>1.):
                    continue
                row=(sat_new,rc0,pk,dm,ar,vnew,'equiv_warm_sat_more_air')
                if any(_v75_candidate_equal(row, old) for old in rows):
                    continue
                rows.append(row)
                self._v73_note('v74_equiv_more_air_proposals')
        # V80: bounded inverse dry-cooling family; native guards and scoring unchanged.
        if globals().get('V80_EQUIV_ENABLED', False) is True and np.all(vl0==0.):
            # Reject non-dry native intercepts (e.g. any hidden water service),
            # unsupported capacity, or emergency/mixed demand. The containing
            # secondary optimizer has already checked native emergency flags.
            if np.allclose(native[1],ar0*supply0,rtol=2e-6,atol=2e-6):
                maxcap=self.MAX_FLOW_M3_S
                if self.adaptive_hvac and self.hvac_id is not None and self._cur_ahu_idx is not None:
                    maxcap=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False)
                max_recirc=min(.70, limits.max_recirc if limits is not None else .70)
                for row in _v80_inverse_dry_rows(
                        ref,idle,gain,demand,returning,outside,air_scale=self.AIR,
                        min_peak=min_peak,min_damper=min_damper,max_recirc=max_recirc,
                        max_air=float(maxcap)*self.AIR_RHO_CP,sat_grid=self.SAT_CANDIDATES):
                    if any(_v75_candidate_equal(row, old) for old in rows):
                        continue
                    rows.append(row)
                    self._v73_note('v80_equiv_cold_proposals')
        if len(rows)==1:
            self._v73_note('v74_no_alternative');return None
        self._v73_note('v74_distinct_alternatives',len(rows)-1)
        w_elec,w_gas,occ,te,tg,ts=self._step_weights(self.horizon,self.ctx_now,self.ctx_soon)
        # ALL first-action candidates share the same untouched native targets
        # and continuation policy, so scores are comparable.
        result=self._v74_rollout_score(
            np.ones(len(rows),bool),np.array([r[0] for r in rows]),
            np.array([r[1] for r in rows]),np.array([r[2] for r in rows]),
            np.stack([r[4] for r in rows]),np.stack([r[5] for r in rows]),outside,
            area,current,idle,gain,mem,real_low,real_high,low,high,safe_margin,vacant,
            w_elec,w_gas,occ,te,tg,ts,sl,False)
        scores,resources,cold,hot=result
        if (not np.isfinite(scores[0]) or not np.isfinite(resources[0]).all()
                or not np.isfinite(cold[0]).all() or not np.isfinite(hot[0]).all()):
            self._v73_note('v74_native_unscorable');return None
        # No extra predicted true comfort excursion in either uncertainty
        # corner, any room (including admitted vacant), at any occupied step.
        # No extra weighted operating resource use; use native relative gain
        # hurdle and terminal value rather than treating a margin as reward.
        finite_candidates=np.isfinite(scores)&np.isfinite(resources).all(axis=1)
        resources_ok=np.all(resources<=resources[0]+1e-12,axis=1)
        cold_ok=np.all(cold<=cold[0]+1e-10,axis=(1,2,3))
        hot_ok=np.all(hot<=hot[0]+1e-10,axis=(1,2,3))
        gain_ok=scores < scores[0]*(1.-self.min_gain_frac)-1e-8
        feasible=np.ones(len(scores),dtype=bool)
        feasible[0]=False
        for name,check in (('finite',finite_candidates),('resources',resources_ok),('cold',cold_ok),('hot',hot_ok),('gain',gain_ok)):
            self._v73_note('v74_reject_'+name,int(np.count_nonzero(feasible & ~check)))
            self._v73_note('v74_independent_fail_'+name,int(np.count_nonzero(~check[1:])))
            feasible &= check
        if not np.any(feasible):
            self._v73_note('v74_no_supported_gain');return None
        k=int(np.argmin(np.where(feasible,scores,np.inf)))
        sat,recirc,peak,damper,air,valve,label=rows[k]
        return sat,recirc,peak,damper,air,valve,min(sat,recirc*returning+(1.-recirc)*outside),label

    def _v74_rollout_score(
        self,
        run0, sat0, recirc0, peak0, air0, valve0,
        outside,
        weights_area,
        current,
        idle,
        gain,
        mem,
        real_low,
        real_high,
        inner_low,
        inner_high,
        safe_margin,
        vacant,
        w_elec,
        w_gas,
        occ,
        term_elec,
        term_gas,
        term_scale,
        sl,
        forecast_risk,
    ):
        limits = self._running_limits()
        max_recirc = min(0.70, limits.max_recirc) if limits else 0.70
        min_peak = limits.min_peak if limits else 1.0
        min_damper = limits.min_damper if limits else 0.10
        n_cand = len(run0)
        n_z = len(current)
        n_rows = 2 * n_cand
        ret_off = np.tile(np.array([-0.25, 0.25]), n_cand)
        drift_off = np.tile(np.array([-1., 1.]), n_cand)[:, None] * np.maximum(.02, self.response.sigma[sl])[None,:]

        run_s = np.repeat(run0, 2)
        sat_s = np.repeat(sat0, 2)
        recirc_s = np.repeat(recirc0, 2)
        peak_s = np.repeat(peak0, 2)
        air_s = np.repeat(air0, 2, axis=0)
        valve_s = np.repeat(valve0, 2, axis=0)

        x = np.broadcast_to(current, (n_rows, n_z)).copy()
        free = np.broadcast_to(idle, (n_rows, n_z)).copy()
        g = gain[None, :]
        m = mem[None, :]
        inv_g = 1.0 / g
        inv_air = 1.0 / self.AIR
        w_a = weights_area
        any_vacant = bool(np.any(vacant))
        occ_mask = (~vacant).astype(float)[None, :] if any_vacant else None

        widen = self.vacant_widen_k if self.tail_safe else 4.0
        safe_lo = np.where(vacant, real_low - widen, real_low + safe_margin)[None, :]
        safe_hi = np.where(vacant, real_high + widen, real_high - safe_margin)[None, :]
        score_lo = np.where(vacant, real_low - widen, real_low)[None, :]
        score_hi = np.where(vacant, real_high + widen, real_high)[None, :]
        in_lo = inner_low[None, :]
        in_hi = inner_high[None, :]

        n_occ_rooms = self._effective_occ_rooms()
        w_comf = self.comfort_risk_mult * 0.6 / (5.0 * n_occ_rooms)
        max_flow_cap = self.MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None and self._cur_ahu_idx is not None:
            max_flow_cap = self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx, emergency=False)
        max_air_kw_k = max_flow_cap * self.AIR_RHO_CP
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

        total_cost = np.zeros(n_rows, dtype=float)
        valid = np.ones(n_rows, dtype=bool)
        first_true_dev = np.zeros(n_rows, dtype=float)
        resource = np.zeros((n_rows,2))
        cold_path = np.zeros((n_rows,self.horizon,n_z))
        hot_path = np.zeros_like(cold_path)
        # Cold tank bound for the first candidate step; retain native modeled
        # command-temperature for subsequent shared target continuation.
        first_tank = np.tile([min(350.,self.ctx_tank),350.],n_cand)[:,None]
        if self.instant_boiler is True:
            first_tank[:] = 350.

        steps = self.horizon
        # After the final occupied step, when terminal scoring is absent,
        # only scratch temperatures change. Validity, paths and scores do not.
        if steps > 1 and not occ[steps - 1] and not (term_scale > 0. and occ[steps]):
            active_steps = np.flatnonzero(occ[:steps])
            steps = max(1, int(active_steps[-1]) + 1) if active_steps.size else 1
        wall_drift = None
        if steps > 1 and self.response.geometry_control and self.response.wall_forecast is not None:
            walls, ref = self.response.walls, self.response.prev_current
            if type(walls) is WallExchange and ref is not None and 'drift' not in vars(walls):
                wall_drift = walls._v76_bind_rollout_drift(outside, sl, ref)
            else:
                wall_drift = lambda x: walls.drift(x, outside, sl, ref)
        for h in range(steps):
            if h > 0:
                # The first step already includes wall exchange in idle.
                if wall_drift is not None:
                    free = free + wall_drift(x)
                if not occ[h]:
                    x_next = free
                    free_next = free + m * (x_next - x)
                    x, free = x_next, free_next
                    continue
                lower_h = (in_lo - free) * inv_g
                upper_h = (in_hi - free) * inv_g
                dem_h = np.clip(0.0, lower_h, upper_h)
                if self.coast_enabled:
                    can_coast = np.all(free >= safe_lo, axis=1) & np.all(free <= safe_hi, axis=1)
                    run_s = (~can_coast) & (np.max(np.abs(dem_h), axis=1) >= 0.06)
                else:
                    run_s = np.max(np.abs(dem_h), axis=1) >= 0.06

                if not np.any(run_s):
                    x_next = free
                    free_next = free + m * (x_next - x)
                    dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                    if any_vacant:
                        dev_occ = dev * occ_mask
                    else:
                        dev_occ = dev
                    shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                    if self.tail_safe:
                        barrier = self.tail_barrier_weight * (np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2)
                        shortfall = shortfall + barrier
                        if any_vacant:
                            vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                            vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                            shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                    total_cost += w_comf * shortfall.sum(axis=1)
                    cold_path[:,h,:] = np.maximum(0.,real_low-x_next)
                    hot_path[:,h,:] = np.maximum(0.,x_next-real_high)
                    x, free = x_next, free_next
                    continue

                ret_h = x @ w_a
                cool_mode = (dem_h.min(axis=1) < -0.04) & (dem_h.max(axis=1) < 0.15)
                sat_s = np.where(cool_mode, 285.0, 305.0)
                econ = cool_mode & (outside < ret_h - 1.0)
                recirc_s = np.where(
                    econ,
                    np.clip((285.0 - outside) / np.maximum(0.5, ret_h - outside), 0.0, max_recirc),
                    max_recirc,
                )
                mix_h = recirc_s * ret_h + (1.0 - recirc_s) * outside
                sup_h = np.minimum(sat_s, mix_h)[:, None]

                heat_f = np.maximum(0.0, dem_h) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, in_lo))
                cool_f = np.maximum(0.0, -dem_h) / np.maximum(1.0, np.minimum(x, in_hi) - sup_h)
                flow_h = np.minimum(1.60, np.maximum(heat_f, cool_f) * inv_air)
                peak_s = np.maximum(min_peak, flow_h.max(axis=1))
                air_s = (self.AIR * peak_s[:, None]) * np.maximum(min_damper, flow_h / peak_s[:, None])
                air_s[~run_s] = 0.0

                reh_h = np.clip(lower_h - air_s * (sup_h - in_lo), 0.0, air_s * (self.DISCHARGE - sup_h))
                valve_s = np.minimum(1.0, reh_h / (self.WATER * np.maximum(1.0, 350.0 - sup_h)))
                valve_s[~run_s] = 0.0

            total_air = air_s.sum(axis=1)
            valid &= total_air <= max_air_kw_k

            ret_actual = (ret_h if h else x @ w_a) + ret_off
            mixed = recirc_s * ret_actual + (1.0 - recirc_s) * outside
            supply = np.minimum(sat_s, mixed)
            supply_col = supply[:, None]

            any_valve = bool(np.any(valve_s > 1e-6))
            if any_valve:
                reheat_kw = np.minimum(
                    valve_s * (self.WATER * np.maximum(0.0, (first_tank if h==0 else 350.) - supply_col)),
                    air_s * np.maximum(0.0, self.DISCHARGE - supply_col),
                )
                reheat_kw[~run_s] = 0.0
                intercept = air_s * supply_col + reheat_kw
                gas_kw = reheat_kw.sum(axis=1)
                v_max = valve_s.max(axis=1)
                pump_kw = np.where(
                    v_max > 1e-6,
                    valve_s.sum(axis=1) * pump_coeff * (np.maximum(1e-3, v_max) ** 2),
                    0.0,
                )
            else:
                intercept = air_s * supply_col
                gas_kw = 0.0
                pump_kw = 0.0

            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)

            if h == 0 and forecast_risk:
                # A normal running action must clear the warning under both
                # return-air and drift perturbations, with a cold tank check.
                tank = 350.0 if self.instant_boiler is True else np.minimum(350.0, self.ctx_tank)
                safe_heat = np.minimum(valve_s * self.WATER * np.maximum(0., tank - supply_col),
                                       air_s * np.maximum(0., self.DISCHARGE - supply_col))
                cold = (free + drift_off + g * (air_s * supply_col + safe_heat)) / (1.0 + g * air_s)
                tolerance = np.where(vacant, self.vacant_limit - 0.2, 0.5)
                valid &= run_s & np.all(
                    (cold >= real_low - tolerance) & (x_next <= real_high + tolerance), axis=1
                )

            fan_kw = total_air * (fan_coeff * (peak_s ** 2) * (2.0 - recirc_s))
            chill_kw = total_air * (np.maximum(0.0, mixed - supply) / self.COOL_COP)
            elec_step = w_elec[h] * (fan_kw + chill_kw + pump_kw)
            gas_step = w_gas[h] * gas_kw
            resource[:,0] += elec_step
            resource[:,1] += gas_step
            step_loss = elec_step + gas_step

            if occ[h]:
                cold_path[:,h,:] = np.maximum(0.,real_low-x_next)
                hot_path[:,h,:] = np.maximum(0.,x_next-real_high)
                dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                if any_vacant:
                    dev_occ = dev * occ_mask
                else:
                    dev_occ = dev
                shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                if self.tail_safe:
                    # Sharp pre-cliff barrier past 2.5 K + steep quadratic fence on vacant rooms past 3.5 K.
                    shortfall = shortfall + self.tail_barrier_weight * (
                        np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2
                    )
                    if any_vacant:
                        vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                        vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                        shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                step_loss += w_comf * shortfall.sum(axis=1)
                if h == 0:
                    if self.tail_safe and any_vacant:
                        vac_excess = np.maximum(0.0, np.maximum(real_low - self.vacant_limit - x_next, x_next - (real_high + self.vacant_limit))) * (1.0 - occ_mask)
                        first_true_dev = np.maximum(dev_occ, vac_excess).max(axis=1)
                    else:
                        first_true_dev = dev_occ.max(axis=1)

            total_cost += step_loss
            x, free = x_next, free_next

        if term_scale > 0.0 and occ[self.horizon]:
            x_end = x.reshape(n_cand, 2, n_z)
            free_end = free.reshape(n_cand, 2, n_z)
            d_th = (x_end - x_end[0:1]) * inv_g[None, :, :]
            drift_end = free_end - x_end
            is_warm = (drift_end > 0.005) | ((outside > real_high - 1.5) & (drift_end >= -0.005))
            is_cold = (drift_end < -0.005) | ((outside < real_low - 1.5) & (drift_end <= 0.005))

            ret_nom = float(np.dot(weights_area, current))
            mix_nom = 0.70 * ret_nom + 0.30 * outside
            inv_eta_heat = max(1.0, (self.DISCHARGE - mix_nom) / max(1.0, self.DISCHARGE - real_low))
            inv_eta_cool = max(0.0, (mix_nom - 285.0) / max(1.0, real_high - 285.0))
            if outside < ret_nom - 1.0:
                mix_econ = min(mix_nom, max(285.0, outside))
                inv_eta_cool = max(0.0, (mix_econ - 285.0) / max(1.0, real_high - 285.0))

            c_cool = term_scale * (term_elec / self.COOL_COP) * inv_eta_cool
            c_heat = term_scale * term_gas * inv_eta_heat
            disc = self.terminal_discount
            cool_term = np.where(d_th >= 0.0, d_th * c_cool, d_th * (c_cool * disc))
            heat_term = np.where(d_th <= 0.0, (-d_th) * c_heat, (-d_th) * (c_heat * disc))
            term = np.where(is_warm, cool_term, np.where(is_cold, heat_term, 0.0))
            if any_vacant:
                term *= occ_mask[None, :, :]
            total_cost += term.sum(axis=2).reshape(n_rows)

        cost_mat = total_cost.reshape(n_cand, 2)
        valid_cand = valid.reshape(n_cand, 2).all(axis=1)
        worst_cost = np.max(cost_mat, axis=1)
        first_td = np.max(first_true_dev.reshape(n_cand, 2), axis=1)
        if self.tail_safe:
            # Tightens step-0 allowance linearly to 0.0 K once any zone is >= 1.0 K out of band.
            allow_extra = self.max_step0_dev * float(np.clip((1.0 - first_td[0]) / 0.75, 0.0, 1.0))
        else:
            allow_extra = self.max_step0_dev
        valid_cand &= first_td <= first_td[0] + allow_extra
        return (np.where(valid_cand, worst_cost, np.inf),
                resource.reshape(n_cand,2,2).max(axis=1),
                cold_path.reshape(n_cand,2,self.horizon,n_z),
                hot_path.reshape(n_cand,2,self.horizon,n_z))


class TransferPolicy(TransferPolicy):
    """Native V72 occupancy + V74 active-service marginal selection."""
    pass


V74_VACANCY_ENABLED=True
V74_VACANCY_MODE="physical"
V74_CORROBORATION_THRESHOLD=None
"""Experimental service-admission guard. No modification of occupancy predictions.

The V73 native vacancy proposal is an inference, not permission to widen
comfort targets. Recheck causal occupancy corroboration and reserve in the
thermal model before each such permission. The model's coasting envelope does
not certify min-ventilation or shared plant effects; actual closed-loop testing
is required. Source contains no simulator labels or room/climate identities.
"""


def v74_coast_support(measured, current, idle, memory, sigma, low, high, n):
    """Two-step unforced thermal excursion screen using native uncertainty."""
    data = [np.asarray(x, dtype=float) for x in (measured,current,idle,memory,sigma)]
    if not all(x.shape==(n,) for x in data) or not (
            math.isfinite(low) and math.isfinite(high) and low < high):
        return np.zeros(n,dtype=bool)
    m,c,i,mem,sig = data
    valid = np.logical_and.reduce([np.isfinite(x) for x in data])
    valid &= (mem>=0.)&(mem<=1.)&(sig>=0.)
    # _advance with no air or intercept gives (temp=idle, free=idle+mem*(idle-current)).
    coast = i + mem*(i-c)
    # 2 sigma is a declared engineering guard, NOT a calibrated probability
    # bound. Require safe measured, pending, action, and next-step central estimates.
    mn = np.minimum.reduce([m,c,i,coast])-2*sig
    mx = np.maximum.reduce([m,c,i,coast])+2*sig
    return valid & (mn>=low) & (mx<=high)


def v74_probability_support(pred, people, tick, n, threshold):
    """Frozen FIT corroboration rule, separate from reliability score."""
    out=np.zeros(n,dtype=bool)
    if threshold is None:
        return out
    if not (isinstance(pred,dict) and pred.get('supported')
            and math.isfinite(threshold) and 0 <= threshold <= 1
            and math.isfinite(people) and people > 0
            and abs(people-round(people)) <= 1e-5
            and isinstance(tick,(int,np.integer))):
        return out
    p=np.asarray(pred.get('vacancy_now'),dtype=float)
    a=np.asarray(pred.get('vacancy_action'),dtype=float)
    cp=pred.get('count_prediction')
    if not isinstance(cp,dict) or not cp.get('supported'):
        return out
    cur=cp.get('current')
    if (not isinstance(cur,dict) or cur.get('observed_aggregate')!=int(round(people))
            or tuple(cur.get('interval_minutes',()))!=(-5,0)
            or cp.get('observed_slot')!=(tick-1)%288):
        return out
    count=_v73_validate_count_distribution(cur,n)
    if count is None or count.shape[1]!=int(round(people))+1:
        return out
    expected=count@np.arange(count.shape[1])
    if abs(float(expected.sum())-people)>1.e-4:
        return out
    if p.shape!=(n,) or a.shape!=(n,):
        return out
    valid=np.isfinite(p)&np.isfinite(a)&(p>=0.)&(p<=1.)&(a>=0.)&(a<=1.)
    return valid & (np.minimum(np.minimum(p,a),count[:,0])>=threshold)


def v74_projection(original,thermal,previous,corroborated):
    """Require two adjacent safe thermal states; never expand native proposals."""
    n=len(original)
    if any(np.asarray(x).shape!=(n,) for x in (thermal,previous,corroborated)):
        return np.zeros(n,dtype=bool)
    return (np.asarray(original,bool)&np.asarray(thermal,bool)&np.asarray(previous,bool)
            &np.asarray(corroborated,bool))


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v74_last_coast_tick=None
        self._v74_last_safe_coast=None
        self._v74_vacancy_diag={}

    def apply(self,b,obs,nominal):
        self._v74_vacancy_diag={}
        return super().apply(b,obs,nominal)

    def _v72_predict_vacant(self,b,now,soon,people,empty,eod_off,n_z):
        raw=super()._v72_predict_vacant(b,now,soon,people,empty,eod_off,n_z)
        if not V74_VACANCY_ENABLED:
            return raw
        prev=getattr(self,'_v74_last_safe_coast',None)
        last=getattr(self,'_v74_last_coast_tick',None)
        tick=self._v72_call_tick
        # Invalid/unsupported state clears the permission history, never
        # restores original vacancy permission under an exception.
        safe=prob=np.zeros(n_z,dtype=bool)
        try:
            if (self._v72_ready and self._v72_room_valid is not None
                    and self._v72_room_valid.shape==(n_z,)
                    and getattr(b,'_v73_complete_mapping',False)
                    and not getattr(self,'_v73_planner_blocked',True)
                    and now and not empty and not eod_off and people > 0
                    and isinstance(tick,(int,np.integer))):
                r=self.response
                ct=r._v72_predict_contract
                safe=v74_coast_support(r.last,ct['cur'],ct['idle'],r.memory,r.sigma,
                                      *b.comfort,n_z)&self._v72_room_valid
                if V74_VACANCY_MODE=='physical':
                    # Diagnostic comparator only, no learned probability admission.
                    prob=np.ones(n_z,dtype=bool)
                else:
                    prob=v74_probability_support(self._v72_prediction,float(people),tick,n_z,V74_CORROBORATION_THRESHOLD)
            if (prev is None or not isinstance(last,(int,np.integer))
                    or not isinstance(tick,(int,np.integer))
                    or (tick-last)%(7*288)!=1):
                prev=np.zeros(n_z,dtype=bool)
            selected=v74_projection(raw,safe,prev,prob)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):
            safe=prob=selected=np.zeros(n_z,dtype=bool)
            prev=safe
        self._v74_last_coast_tick=tick
        self._v74_last_safe_coast=safe.copy()
        q=self._v72_last
        q['v74_original_vacant']=raw.copy()
        q['vacant']=selected.copy()
        if np.any(raw!=selected):
            q['reason']='v74_risk_veto'
        self._v74_vacancy_diag={
            'proposed_room_ticks':int(raw.sum()),
            'admitted_room_ticks':int(selected.sum()),
            'vetoed_room_ticks':int(np.sum(raw&~selected)),
            'thermal_veto_room_ticks':int(np.sum(raw&~(safe&prev))),
            'probability_veto_room_ticks':int(np.sum(raw&~prob))}
        return selected


class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v74_vacancy_statistics={}

    def get_action(self,obs):
        action=super().get_action(obs)
        for k,v in getattr(self.actor,'_v74_vacancy_diag',{}).items():
            self.v74_vacancy_statistics[k]=self.v74_vacancy_statistics.get(k,0)+int(v)
        return action


DAYRX={'features': ['temperature', 'measured_delta', 'native_current_delta', 'native_idle_delta', 'slab_delta', 'slab_flux', 'outdoor_delta', 'env_flux', 'observed_power', 'thermal_memory', 'prediction_sigma'], 'models': {'2': {'w': [-0.00011392657362444118, 0.15011978264853362, 0.5758071833558496, 0.7207253505040203, -0.008360626664062122, 1.8146899731760113, 0.00033091284686611065, 1.3887835168815574, -0.13790674383634147, 0.040729952318163634, -1.457770089831763], 'bias': -0.017863701540595772, 'lo': -0.020636095115246462, 'hi': 0.026057178690010948}, '3': {'w': [-0.000228785192105912, 0.19985479987509586, 0.4782123614650106, 1.3135760984580866, -0.015382218583993265, 2.9764169763878585, 0.0004258438682658405, 2.579131591793382, -0.08577583311417787, 0.06135790798232641, -1.9899515773991825], 'bias': -0.0272316688218964, 'lo': -0.0348159158537393, 'hi': 0.03852792687152774}, '4': {'w': [-0.0003684936565400181, 0.25788516682983215, 0.3092205617245152, 1.9219368102173489, -0.02332743411446824, 4.186926672667981, 0.0004714021017111019, 3.957302644796525, 0.1741772151399677, 0.08102882665339506, -2.355780022597734], 'bias': -0.03641670864173508, 'lo': -0.0504389800168171, 'hi': 0.050538393518176954}, '5': {'w': [-0.0005301298864589842, 0.17241357017057454, 0.6913776449940173, 1.9560616985371277, -0.03200314764040366, 5.532219535039044, 0.0004859355534267231, 5.555162477687025, 0.5151832965095549, 0.09852527189183154, -2.523889578242424], 'bias': -0.04518104396348129, 'lo': -0.067231892181058, 'hi': 0.06334789250394376}, '6': {'w': [-0.0006905719846269532, 0.16287601243933053, 0.7567869135400486, 2.26327048997892, -0.04072272351251401, 6.9041849699915465, 0.0004917434276706346, 7.207225591560805, 0.6410236416406806, 0.11660852259677078, -2.6537492897533976], 'bias': -0.054389726290237105, 'lo': -0.0849354635504648, 'hi': 0.39984853577294804}, '7': {'w': [-0.0008533165167544153, 0.15226245724478182, 0.818341240213236, 2.5605838194806716, -0.049393442888751984, 8.312130569352473, 0.0004933275994417672, 8.914176849933174, 0.7606083960409461, 0.13451815668440786, -2.7637329288543415], 'bias': -0.06354054336218902, 'lo': -0.10322864238502717, 'hi': 0.6104138872969007}, '8': {'w': [-0.0010167989203809168, 0.14152091535041222, 0.8773450479087807, 2.8499960489104574, -0.05793972485876786, 9.750652272988168, 0.0004945881772262952, 10.660754014270998, 0.8758414607338004, 0.1522997431495948, -2.8676206926992416], 'bias': -0.07261958388532451, 'lo': -0.12219270748095508, 'hi': 0.7380304526615102}, '9': {'w': [-0.0011801338883862039, 0.13120844320000058, 0.9345254186565515, 3.1324635037213824, -0.06632492253668461, 11.216906626616094, 0.0004976393098116066, 12.437978273050021, 0.9877117771938946, 0.16997257264512391, -2.9726452760815634], 'bias': -0.08161824428975648, 'lo': -0.1409569062934929, 'hi': 0.8366009228744457}, '10': {'w': [-0.0013427767998982708, 0.12165038127068502, 0.9903360942458284, 3.408417428707474, -0.074531700218468, 12.709900888429015, 0.0005036454800487279, 14.240371712691276, 1.0967292438783356, 0.1875448165333742, -3.082738959498207], 'bias': -0.09053114058938048, 'lo': -0.16085566077892074, 'hi': 0.924143482877649}, '11': {'w': [-0.0015044285167299706, 0.11304733347648824, 1.0450589772668153, 3.6780641046247378, -0.0825528242183612, 14.230456045814595, 0.0005132060945162939, 16.06458148831317, 1.2031730611446716, 0.20502254212356713, -3.200109453528958], 'bias': -0.09935704061025123, 'lo': -0.17988002014196108, 'hi': 1.0077517104530032}, '12': {'w': [-0.0016647890149872582, 0.10552369740974231, 1.0988601024127158, 3.9415976381971403, -0.09038452022586044, 15.780505069546795, 0.0005267493132814908, 17.908157072636033, 1.3072220198987432, 0.22241233198491353, -3.3259918728392455], 'bias': -0.10809779694624778, 'lo': -0.20038512982975712, 'hi': 1.0918092358116818}, '13': {'w': [-0.0018236646978368502, 0.09915748595206886, 1.1518926016889832, 4.199145089636461, -0.09802413269366102, 17.367755034919206, 0.00054445730688606, 19.770131063026597, 1.4090036348529504, 0.23971830639324473, -3.4611732625952087], 'bias': -0.11675416217935349, 'lo': -0.22079603914032575, 'hi': 1.178142779243665}}}
DAYRX_POST=True
# V74 separate causal recovery timing experiment.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._dayrx_tick=None
        self._dayrx_runs=[]
        self._dayrx_seen=False
        self._dayrx_length=0
        self._dayrx_first=None
    def _dayrx_obs(self, people):
        t=self._v72_call_tick
        if not isinstance(t,(int,np.integer)) or not v72_valid_total(people) or self._dayrx_tick==t:
            # The sequential V72 observer discards temporal evidence at an
            # invalid or duplicate clock. The independent first-arrival
            # bank must do the same, including conflicting headcount input.
            self._dayrx_tick=None;self._dayrx_runs=[];self._dayrx_length=0
            self._dayrx_seen=False;self._dayrx_first=None;return
        t=int(t);slot=t%288
        if self._dayrx_tick is None or (t-self._dayrx_tick)%2016!=1:
            self._dayrx_runs=[];self._dayrx_length=0;self._dayrx_first=None;self._dayrx_seen=False
        elif slot==0:
            if self._dayrx_length==288:
                self._dayrx_runs=(self._dayrx_runs+[(self._dayrx_tick//288,self._dayrx_first)])[-16:]
            self._dayrx_length=0;self._dayrx_seen=False;self._dayrx_first=None
        self._dayrx_length+=1
        self._dayrx_tick=t
        if people>0 and not self._dayrx_seen:
            self._dayrx_first=slot;self._dayrx_seen=True
    def _dayrx_coast(self,outside,current,idle,sl,h):
        h=int(np.clip(h,2,13));r=self.response;T=r.last[sl]
        X=np.stack((T-295.,r.last_delta[sl],current-T,idle-current,r.slab_temp[sl]-T,r.slab_coupling[sl]*(r.slab_temp[sl]-T),
                    outside-T,r.ua_env[sl]*(outside-T),r.last_power[sl],r.memory[sl],r.sigma[sl]),axis=-1)
        if not np.isfinite(X).all():return None
        m=DAYRX['models'][str(h)]
        center=T+X@np.asarray(m['w'])+m['bias']
        lower,upper=center+m['lo'],center+m['hi']
        if (lower.shape!=T.shape or upper.shape!=T.shape or not np.isfinite(lower).all()
                or not np.isfinite(upper).all() or np.any(lower>upper)):
            return None
        return lower,upper
    def _dayrx_build(self,baseline,outside,cur,idle,sl,h):
        lo,hi=baseline.comfort
        ci=self._dayrx_coast(outside,cur,idle,sl,h)
        if ci is None:return None
        cold=np.maximum(0.,lo-ci[1]);hot=np.maximum(0.,ci[0]-hi)
        heat_air=self.AIR*1.10
        tank=self.ctx_tank
        if not np.isfinite(tank) or not 310.<=tank<=350.:return None
        mix=.7*np.mean(cur)+.3*outside
        air=np.clip(self.WATER*max(5.,tank-mix)/max(1.,self.DISCHARGE-mix),self.AIR*.7,heat_air)
        q=np.minimum(air*np.maximum(1.,self.DISCHARGE-cur),self.WATER*max(5.,tank-mix)+air*(mix-cur))
        g=self.response.gain[sl]
        rh=np.maximum(.25,.55*g*np.maximum(.5,q)/(1.+g*air)-np.maximum(0.,cur-idle))
        rc=np.maximum(.25,.55*g*heat_air*np.maximum(1.,cur-285.)/(1.+g*heat_air)-np.maximum(0.,idle-cur))
        # Reserve one sampled step for the pipeline and one for forecast error.
        hleft=max(1,h-2)
        heat=(cold>0)&(np.ceil(cold/rh)>=hleft)
        cool=(hot>0)&(np.ceil(hot/rc)>=hleft)
        # Native safety and idle routes remain active. Never heat/cool through the comfort edge.
        a=np.where(heat,np.minimum(lo,idle+cold/hleft),-np.inf)
        b=np.where(cool,np.maximum(hi,idle-hot/hleft),np.inf)
        return a,b,ci,heat|cool
    def apply(self,b,obs,nominal):
        self._dayrx_failed=False
        return super().apply(b,obs,nominal)
    def _dayrx_ready(self,baseline):
        return (not getattr(self,'_dayrx_failed',False)
                and getattr(baseline,'_v73_complete_mapping',False)
                and isinstance(self._v72_call_tick,(int,np.integer)) and self._v72_ready
                and not self._v73_planner_blocked and self.ctx_people==0
                and not self.holiday_mode and not self.ctx_eod_off
                and not getattr(self,'deep_weekend_setback',False))
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        native=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        try:
            if not self._dayrx_ready(baseline) or (native is not None and native[2]):return native
            lo,hi=baseline.comfort
            h=int(np.clip(13-self.pre_steps,1,13))
            if h<3:return native
            if native is not None:
                v=(native[0]<lo-.5)&(native[1]>hi+.5)
                if self.tail_safe and any(self._emergency_risk(current,idle,~v,lo,hi,False)):return native
            self._v73_note('rx_pre_evaluated')
            solution=self._dayrx_build(baseline,outside,current,idle,sl,h)
            if solution is None:return native
            a,b,(cl,ch),use=solution
            if native is None and np.any(use):
                # Inactive rooms retain a no-demand band around their ambient projection.
                self._v73_note('rx_pre_advance')
                return np.maximum(np.minimum(lo,idle),a),np.minimum(np.maximum(hi,idle),b),False
            if native is not None:
                ci2=self._dayrx_coast(outside,current,idle,sl,min(13,h+1))
                if ci2 is not None and np.all(cl>=lo) and np.all(ch<=hi) and np.all(ci2[0]>=lo) and np.all(ci2[1]<=hi):
                    self._v73_note('rx_pre_coast')
                    return None
            return native
        except Exception:
            self._dayrx_failed=True
            self._v73_note('rx_optional_failure')
            return native
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        low,high=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        try:
            self._dayrx_obs(people)
            if not DAYRX_POST or not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return low,high
            t=self._dayrx_tick;slot=t%288
            ds=[v for d,v in self._dayrx_runs if (d<5)==(t//288<5)][-5:]
            if any(x is None for x in ds) or t//288>=5:return low,high
            # Shared prior is learned on non-evaluation climate. Shrink toward recorded building first positive clocks.
            pop=np.asarray(DAYRX_PRIOR,dtype=float)+float(baseline.morning)*12.
            hist=np.asarray(ds,dtype=float)
            blend=np.concatenate((hist,pop if len(ds)<2 else np.quantile(pop,[.5])))
            early,late=np.quantile(blend,[.25,.75])
            spread=max(1.,late-early)
            if slot>late-2.+spread:return low,high
            h=max(1,int(np.ceil(early-2.-slot)))
            if h>12:return low,high
            a,z=low.copy(),high.copy();n=0
            for u,outside in zip(baseline.ahus,self.ctx_outdoor):
                sl=self.slices[id(u)]
                ans=self._dayrx_build(baseline,outside,current[sl],idle[sl],sl,h)
                if ans is None:continue
                aa,zz,_,_=ans
                aa=np.maximum(a[sl],aa);zz=np.minimum(z[sl],zz)
                if np.any(aa>zz):continue
                n+=np.count_nonzero((a[sl]!=aa)|(z[sl]!=zz));a[sl]=aa;z[sl]=zz
            self._v73_note('rx_post_evaluated')
            if n:self._v73_note('rx_post_target_rooms',n)
            return a,z
        except Exception:
            self._dayrx_failed=True
            self._v73_note('rx_optional_failure')
            return (low, high)

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _dayrx_slack(self):
        if self._dayrx_seen or self._dayrx_tick is None:return None
        slot=self._dayrx_tick%288
        if self._dayrx_length!=slot+1:return None
        ds=[v for d,v in self._dayrx_runs if (d<5)==(self._dayrx_tick//288<5)][-5:]
        if len(ds)<2 or any(x is None for x in ds):return None
        return float(min(ds)-2-np.max(np.abs(np.diff(ds)))-slot)
    def _dayrx_allow_coast(self,baseline,outside,cur,idle,sl,delay):
        if delay is None or delay<3:return False
        lo,hi=baseline.comfort
        # The same 1.5/2K active emergency boundaries as the parent. Tightest hot threshold used.
        ok=(cur>lo-2)&(cur<hi+1.5)&(idle>lo-2)&(idle<hi+1.5)
        if not ok.all():return False
        roomCI=self._dayrx_coast(outside,cur,idle,sl,int(min(6,delay-1)))
        if roomCI is None:return False
        l,u=roomCI
        if np.any(l<lo-2) or np.any(u>hi+1.5):return False
        # Shared-flow limit and bounded slow recovery from parent's active thermal model. 
        # Use the lower native rate floor (.25 K/step) rather than assuming high capacity.
        # Save two steps for measurement/actuation lag. For short delays evaluate only one-step coasting.
        room_slack=max(0.,delay-min(6,delay-1)-2.)
        return bool(np.all(np.maximum(lo-l,u-hi) < .25*room_slack))
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        rec=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        try:
            if (rec is not None and not rec[2] and self._dayrx_ready(baseline)
                    and self._dayrx_allow_coast(baseline,outside,current,idle,sl,self._dayrx_slack())):
                self._v73_note('rx_shift_pre');return None
            return rec
        except Exception:
            self._dayrx_failed=True
            self._v73_note('rx_optional_failure')
            return rec
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        a,b=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        parent_a,parent_b=a,b
        try:
            if not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return a,b
            delay=self._dayrx_slack()
            if delay is None:return a,b
            a,b=a.copy(),b.copy();n=0
            for u,outside in zip(baseline.ahus,self.ctx_outdoor):
                sl=self.slices[id(u)]
                if self._dayrx_allow_coast(baseline,outside,current[sl],idle[sl],sl,delay):
                    aa=np.minimum(a[sl],idle[sl]);bb=np.maximum(b[sl],idle[sl])
                    n+=int(np.sum((aa!=a[sl])|(bb!=b[sl])));a[sl]=aa;b[sl]=bb
            if n:self._v73_note('rx_shift_post_rooms',n)
            return a,b
        except Exception:
            self._dayrx_failed=True
            self._v73_note('rx_optional_failure')
            return parent_a,parent_b

DAYRX_PRIOR=[6.0, 18.0, 23.0]


"""Whole-day room-count reservations (causal research extension to V72).
V72 supplies its current posterior, action-bin vacancy, and the original +60
distribution. Historical inputs are completed original room-count posteriors,
not simulator room-occupancy labels. No future headcount or weather is used."""


def day_count_mixture(hist,n,observed_slot,start,stop,head):
    """Distribution for each room over each remaining requested same-day bin.
    V72's matching cost uses its frozen room/building trajectory distances at
    2/6 h and cumulative day prefix plus a lag/recency prior. This extension
    uses the observed prefix INCLUDING the latest reading and renormalizes at
    each target slot over complete historical days with a valid shifted bin.
    A predictor for lead=12 so constructed need not exactly equal native V72;
    the selector still consults the unmodified V72 +60 head explicitly.
    """
    if not (0<=observed_slot<start<stop<=288 and hist._group in (0,1)
            and not hist._future_disabled_day):return None
    valid_days={id(d[0]) for d in hist._completed[hist._group] if np.all(d[2])}
    if len(valid_days)<3:return None
    source=hist._candidates
    active=[j for j,(d,off,_) in enumerate(source) if id(d[0]) in valid_days
            and 0<=observed_slot+off<288 and d[2][observed_slot+off]]
    if not active:return None
    K=max(source[j][0][0].shape[2] for j in active)
    H=stop-start
    if n<1 or K<1 or H*n*K*8*3>V72_TRAJECTORY_SCRATCH_BYTES:return None
    # Use AT MOST one donor directly in memory, never D*H*R*K.
    sums=[hist._ratio(a)[active,:] for a in (hist._sum24,hist._sum72,hist._sum_all)]
    d24,d72,day=sums;den=hist._sum72[active,:,1]
    err=den/(den+3.)*(.2*d24+.5*d72+.3*day)
    donor_h=np.array([source[j][0][1][observed_slot+source[j][1]] for j in active])
    diff=((head-donor_h)/(1.+.5*(head+donor_h)))**2
    adj=err[:,-1]+.35*diff
    penalty=np.array([source[j][2] for j in active])
    logits=-6.*(.65*err[:,:n]+.35*adj[:,None])+penalty[:,None]
    if not np.isfinite(logits).all():return None
    w=np.exp(logits-logits.max(axis=0))
    total=np.zeros((H,n),dtype=float)
    prob=np.zeros((H,n,K),dtype=float)
    for k,j in enumerate(active):
        (p,_,_),ofs,_=source[j]
        first=max(start,-ofs);last=min(stop,288-ofs)
        if last<=first:continue
        L=slice(first-start,last-start)
        P=p[first+ofs:last+ofs]
        if P.shape[1]!=n:return None
        total[L]+=w[k]
        prob[L,:,:P.shape[2]]+=P*w[k][None,:,None]
    if np.any(total<=0.) or not np.isfinite(total).all():return None
    # Posterior storage is fp32. Normalize count mass for every time/room.
    if not np.allclose(prob.sum(-1),total,rtol=3.e-6,atol=1.e-7):return None
    prob/=prob.sum(-1,keepdims=True)
    if np.any((prob<-1e-10)|(prob>1.+1e-10)) or not np.isfinite(prob).all():return None
    return prob





# V75 day-mixture fast path. The only caller uses at most the first 13 bins.
V75_DAY_PREFIX_ENABLED = True

import weakref as _v75_weakref
_v75_checked_day_arrays = {}

def _v75_prefix_eligible(p,h,valid,n):
    # Only ordinary owned read-only storage from completed trajectory days.
    # Cache by identity with weakrefs, never reuse a check for a new array.
    if not (type(p) is np.ndarray and p.dtype == np.float32
            and p.ndim == 3 and p.shape[:2] == (288,n)
            and p.shape[2] >= 1 and p.flags.owndata and not p.flags.writeable
            and type(h) is np.ndarray and h.shape == (288,)
            and h.dtype == np.int32 and h.flags.owndata and not h.flags.writeable
            and type(valid) is np.ndarray and valid.shape == (288,)
            and valid.dtype == np.bool_ and valid.flags.owndata and not valid.flags.writeable
            and valid.all()):
        return False
    old = _v75_checked_day_arrays.get(id(p))
    if old is not None and old[0]() is p and old[1]() is h and old[2]() is valid:
        return old[3]
    # FP64 check supplies strict margin to legacy mixture's 3e-6 rtol.
    # Any canonical row outside this sufficient (not necessary) condition
    # falls back to the full legacy path, not an altered result.
    ok = bool(np.isfinite(p).all() and (p >= 0).all()
              and np.max(np.abs(p.sum(axis=-1,dtype=float)-1.)) <= 1.e-6
              and (h >= 0).all())
    if len(_v75_checked_day_arrays) >= 64:
        _v75_checked_day_arrays.clear()
    _v75_checked_day_arrays[id(p)] = (_v75_weakref.ref(p),_v75_weakref.ref(h),
                                     _v75_weakref.ref(valid),ok)
    return ok

def v75_day_count_prefix(hist,n,observed_slot,start,stop,head):
    if not V75_DAY_PREFIX_ENABLED:
        return day_count_mixture(hist,n,observed_slot,start,stop,head)
    try:
        # Positive weights and strict normalized-donor validation imply the
        # omitted row mass checks. All legacy coverage checks remain.
        if (0 <= observed_slot < start < stop <= 288
                and hist._group in (0,1) and not hist._future_disabled_day
                and np.isfinite(head)):
            result = _v75_day_count_prefix_impl(hist,n,observed_slot,start,stop,head)
            if result is not None:
                return result
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError):
        pass
    return day_count_mixture(hist,n,observed_slot,start,stop,head)

def _v75_day_count_prefix_impl(hist,n,observed_slot,start,stop,head):
    """Distribution for each room over each remaining requested same-day bin.
    V72's matching cost uses its frozen room/building trajectory distances at
    2/6 h and cumulative day prefix plus a lag/recency prior. This extension
    uses the observed prefix INCLUDING the latest reading and renormalizes at
    each target slot over complete historical days with a valid shifted bin.
    A predictor for lead=12 so constructed need not exactly equal native V72;
    the selector still consults the unmodified V72 +60 head explicitly.
    """
    if not (0<=observed_slot<start<stop<=288 and hist._group in (0,1)
            and not hist._future_disabled_day):return None
    valid_days={id(d[0]) for d in hist._completed[hist._group] if np.all(d[2])}
    if len(valid_days)<3:return None
    source=hist._candidates
    active=[j for j,(d,off,_) in enumerate(source) if id(d[0]) in valid_days
            and 0<=observed_slot+off<288 and d[2][observed_slot+off]]
    if not active:return None
    if any(not _v75_prefix_eligible(*source[j][0],n) for j in active):return None
    K=max(source[j][0][0].shape[2] for j in active)
    H=stop-start
    if n<1 or K<1 or H*n*K*8*3>V72_TRAJECTORY_SCRATCH_BYTES:return None
    # Use AT MOST one donor directly in memory, never D*H*R*K.
    sums=[hist._ratio(a)[active,:] for a in (hist._sum24,hist._sum72,hist._sum_all)]
    d24,d72,day=sums;den=hist._sum72[active,:,1]
    err=den/(den+3.)*(.2*d24+.5*d72+.3*day)
    donor_h=np.array([source[j][0][1][observed_slot+source[j][1]] for j in active])
    diff=((head-donor_h)/(1.+.5*(head+donor_h)))**2
    adj=err[:,-1]+.35*diff
    penalty=np.array([source[j][2] for j in active])
    logits=-6.*(.65*err[:,:n]+.35*adj[:,None])+penalty[:,None]
    if not np.isfinite(logits).all():return None
    w=np.exp(logits-logits.max(axis=0))
    if np.any((w>0)&(w<1.e-200)):return None
    total=np.zeros((H,n),dtype=float)
    Pfx=min(13,H)
    prob=np.zeros((Pfx,n,K),dtype=float)
    for k,j in enumerate(active):
        (p,_,_),ofs,_=source[j]
        first=max(start,-ofs);last=min(stop,288-ofs)
        if last<=first:continue
        L=slice(first-start,last-start)
        total[L]+=w[k]
        last=min(last,start+Pfx)
        if last<=first:continue
        P=p[first+ofs:last+ofs]
        if P.shape[1]!=n:return None
        prob[first-start:last-start,:,:P.shape[2]]+=P*w[k][None,:,None]
    if np.any(total<=0.) or not np.isfinite(total).all():return None
    # Posterior storage is fp32. Normalize count mass for every time/room.
    if not np.allclose(prob.sum(-1),total[:Pfx],rtol=3.e-6,atol=1.e-7):return None
    prob/=prob.sum(-1,keepdims=True)
    if np.any((prob<-1e-10)|(prob>1.+1e-10)) or not np.isfinite(prob).all():return None
    return prob




def event_aligned_role(history,obs_slot,H,n):
    # Previous matching days only. Use ALL three posterior bins after first
    # positive public headcount on each day, not the unreliable single bin.
    starts=[];weights=[]
    for p,head,valid in history[-10:]:
        if (p.shape[:2]!=(288,n) or head.shape!=(288,) or valid.shape!=(288,) or not valid.all()):continue
        pos=np.flatnonzero(head>0)
        if not len(pos) or pos[0]+3>288:continue
        f=int(pos[0]);y=p[f:f+3]@np.arange(p.shape[2],dtype=float)
        mu=y.mean(axis=0)
        if not np.isfinite(mu).all() or mu.sum()<=0.:continue
        starts.append(f);weights.append(mu)
    if len(starts)<3:return None
    mu=np.mean(weights,axis=0)
    # Room expected share rather than binary whitelist; one prior uniform
    # day worth of mass retains backup coverage for rarer first rooms.
    share=(len(starts)*mu/mu.sum()+1./n)/(len(starts)+1.)
    # Public headcount at the decision describes the interval ending now.
    # Action interval starts a slot later than the decision. A donor already
    # contradicted by observed zero is downweighted smoothly, not dropped.
    starts=np.asarray(starts,dtype=float)
    scale=max(2.,float(np.percentile(starts,75)-np.percentile(starts,25))/1.349)
    relevance=np.exp(-np.minimum(12.,np.maximum(0.,obs_slot-starts)/scale))
    targets=np.arange(obs_slot+2,obs_slot+2+H)
    # Empirical smoothed first-arrival CDF; predictive, not a guarantee.
    z=np.clip((targets[:,None]-starts[None,:])/scale,-30.,30.)
    cdf=(1./(1.+np.exp(-z)))@relevance/relevance.sum()
    return cdf[:,None]*share[None,:]

def room_first_arrival_cdf(history,start,horizon,n):
    """Lower probability envelope P(room has opened by each historical slot).
    For any temporally dependent occupancy sequence:
    P(any occupied bin by t) >= max_{j<=t} P(occupied bin j). Use a trailing
    three-bin smooth posterior to avoid a single spurious high estimate; the
    maximum of such averages stays a lower bound if marginals are calibrated.
    Average previous complete matching days, not the current day's future.
    Consequently this describes a historical model, not ground-truth coverage.
    """
    profiles=[]
    for p,head,valid in history[-10:]:
        if not (p.shape[:2]==(288,n) and valid.all()):continue
        pos=np.flatnonzero(head>0)
        if not len(pos):profiles.append(np.zeros((horizon,n)));continue
        # Aggregate zero is a factual prior-day constraint. Leading zeros
        # supply padding only; no circular wrap across midnight.
        mass=np.where(head[:,None]>0,1.-p[:,:,0],0.)
        x=np.pad(mass,((2,0),(0,0)),constant_values=0.)
        avg=(x[:-2]+x[1:-1]+x[2:])/3.
        cdf=np.maximum.accumulate(avg,axis=0)[start:start+horizon]
        if cdf.shape!=(horizon,n) or not np.isfinite(cdf).all():return None
        profiles.append(cdf)
    return np.mean(profiles,axis=0) if len(profiles)>=3 else None

def physical_recovery_capacity(actor,b,current,idle):
    """Conservative available K/5 min, estimated from V71 room gains, shared
    AHU capacity, tank, supply bounds and net passive drift. No simulator state."""
    cold=np.zeros_like(current);hot=np.zeros_like(current)
    for j,u in enumerate(b.ahus):
        sl=actor.slices[id(u)];cur=current[sl];gain=actor.response.gain[sl]
        outside=actor.ctx_outdoor[j];tank=actor.ctx_tank
        if not (np.isfinite(tank) and 310<=tank<=350 and np.isfinite(outside)):return None
        mix=.7*np.mean(cur)+.3*outside
        # Local water/reheat and supply-air ceiling, deliberately derated.
        air=actor.AIR*1.10
        airh=np.minimum(air,actor.WATER*max(0.,tank-mix)/max(1.,actor.DISCHARGE-mix))
        qh=np.minimum(airh*np.maximum(0.,actor.DISCHARGE-cur),
            np.maximum(0.,actor.WATER*max(0.,tank-mix)+airh*(mix-cur)))
        qc=air*np.maximum(0.,cur-min(285.,mix))
        drift=idle[sl]-cur
        cold[sl]=np.maximum(.05,.55*gain*qh/(1.+gain*airh)-np.maximum(0.,-drift))
        hot[sl]=np.maximum(.05,.55*gain*qc/(1.+gain*air)-np.maximum(0.,drift))
    return cold,hot

def _firstroom_protect(q,c,i,m,s,lo,hi,role,roomcdf,cap):
    """Deadline glide path from a *graded* first-occupancy risk over all rooms.
    We never infer that rooms ranked low will be empty or switch their heat
    off. Pure positive reserve when the native controller is in standby."""
    H=min(13,q.shape[0])
    occ=1.-q[:H,:,0]
    count=q[:H]@np.arange(q.shape[2],dtype=float)
    # Proxy of expected person/room exposure. Occupancy floor gives a surprise
    # singleton meaningful weight, while capped count avoids assuming a large
    # meeting deserves arbitrarily many times as much heating as another space.
    weight=np.clip((occ+np.minimum(1.,count))/2.,0.,1.)
    if role is not None:weight=np.maximum(weight,role)
    # For each possible action-relative time infer native passive shortfall
    # in comfort and recoverable demand necessary to avert it.
    steps=np.arange(H,dtype=float)[:,None]+1.
    drift=i-c
    multiplier=(1.-m[None,:]**steps)/np.maximum(.05,1.-m[None,:])
    coast=c[None,:]+drift[None,:]*multiplier
    error=np.minimum(.75,s[None,:]*np.sqrt(steps))
    cold=np.maximum(0.,lo+error-coast)
    hot=np.maximum(0.,coast+error-hi)
    # A required change per remaining interval; take the most urgent credible
    # weighted deadline. The clipped inner goal never exceeds the true comfort
    # band, unlike speculative mass charging into the opposite temperature edge.
    weighted_heat=weight*cold/steps
    weighted_cool=weight*hot/steps
    if roomcdf is not None and cap is not None:
        # Distinct candidate: act before the earliest credible individualized
        # historical opening slot where native full-service recovery would
        # require ALL remaining time (plus one observation/action lag).
        # No condition can remove native protection or penalize a low-ranked room.
        hr,cr=cap
        heating_eta=np.ceil(cold/hr[None,:])+1
        cooling_eta=np.ceil(hot/cr[None,:])+1
        weighted_heat=np.maximum(weighted_heat,np.where(heating_eta>=steps,roomcdf*cold/steps,0.))
        weighted_cool=np.maximum(weighted_cool,np.where(cooling_eta>=steps,roomcdf*hot/steps,0.))
    heat=np.max(weighted_heat,axis=0)
    cool=np.max(weighted_cool,axis=0)
    heat=np.minimum(heat,np.maximum(0.,lo-i))
    cool=np.minimum(cool,np.maximum(0.,i-hi))
    return heat,cool


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        self._day_first=None
        low,high=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
        intent=self._v73_planning_intent
        if not ((now or soon) and people==0. and not self.ctx_eod_off and intent is not None
                and getattr(b,'_v73_complete_mapping',False)
                and not getattr(self,'_v73_planner_blocked',True)
                and not getattr(self,'_dayrx_failed',False)):
            return low,high
        try:
            n=len(low);h=self._v72_model.model.trajectory_history;S=int(intent['forecast_slot'])+1;s=S-2
            # Must have observed this day continuously from its first interval,
            # and not yet seen positive public headcount. Unseen future is not
            # assumed vacant, and cached current-day profile is never a label.
            if (not h._current_valid[:s+1].all() or np.any(h._current_h[:s+1]>0)):return low,high
            q=v75_day_count_prefix(h,n,s,S,288,0.)
            if q is None:return low,high
            lo,hi=map(float,b.comfort);r=self.response
            arr=(current,idle,r.memory,r.gain,r.sigma)
            if (not all(x.shape==(n,) and np.isfinite(x).all() for x in arr) or hi-lo<=.4
                or np.any((r.memory<0)|(r.memory>=1)|(r.sigma<0)|(r.gain<=0))):return low,high
            role=event_aligned_role(h._completed[h._group],s,min(13,len(q)),n)
            cdf=room_first_arrival_cdf(h._completed[h._group],S,min(13,len(q)),n)
            cap=physical_recovery_capacity(self,b,current,idle)
            heat,cool=_firstroom_protect(q,current,idle,r.memory,r.sigma,lo,hi,role,cdf,cap)
            # Ignore less than one native .06 kW dispatch quantum. Guard BOTH
            # directions: no accidental extra service for an idle/uncertain room.
            ah=heat>r.gain*.06;ac=cool>r.gain*.06
            self._day_first=(ah,ac,np.where(ah,idle+heat,-np.inf),np.where(ac,idle-cool,np.inf))
            self._v73_note('day_first_eligible_window')
            self._v73_note('day_first_thermal_opportunity_rooms',int((ah|ac).sum()))
            if not now:return low,high
            aa=np.where(ah,np.maximum(low,idle+heat),low)
            zz=np.where(ac,np.minimum(high,idle-cool),high)
            if np.any(aa>zz):return low,high
            self._v73_note('day_first_active_changes',int(((aa!=low)|(zz!=high)).sum()))
            return aa,zz
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError):
            self._v73_note('day_first_invalid');self._day_first=None;return low,high

    def _pre_recovery_targets(self,outside,current,idle,sl,b):
        old=super()._pre_recovery_targets(outside,current,idle,sl,b)
        try:
            plan=getattr(self,'_day_first',None)
            if getattr(self,'_dayrx_failed',False):
                self._day_first=None;return old
            if plan is None or (old is not None and old[2]):return old
            ah,ac,L,U=plan;ah=ah[sl];ac=ac[sl]
            if not np.any(ah|ac):return old
            # New service can only start inside *public* pre-opening and only on a
            # confirmed modeled deficit. All other rooms use zero direct demand
            # when the original pre-opening AHU action was None.
            if old is None:
                lo,hi=b.comfort
                l=np.minimum(np.full_like(idle,lo-4.),idle)
                u=np.maximum(np.full_like(idle,hi+4.),idle)
            else:
                l,u,_=old
            a=np.where(ah,np.maximum(l,L[sl]),l)
            z=np.where(ac,np.minimum(u,U[sl]),u)
            if np.any(a>z):return old
            self._v73_note('day_first_pre_changes',int(((a!=l)|(z!=u)).sum()))
            return a,z,False
        except Exception:
            self._v73_note('day_first_invalid')
            self._day_first=None
            return old

class TransferPolicy(TransferPolicy):
    pass


"""V75 bounded exact-model diagnostic for dense resource rejection.

Uses the same frozen learned transition weights and full 0..N count support,
but evaluates each room's temporary joint tensor independently. No HVAC
permission is derived from this fallback; its output is in a separate field.
The original 256 MiB / two-billion estimated-work ceilings remain unchanged.
"""
from types import SimpleNamespace

V75_STREAM_ENABLED = True
# Research-only diagnostic is opt-in: a sustained 60 ms/step is costly
# when its output cannot authorize HVAC. Native fallback remains enabled.
V75_STREAM_DIAGNOSTIC_ENABLED = False


def v75_stream_transition(prior, N0, N1, context, model, likelihood=None):
    """Same factorized fixed-lag transition; bounded roomwise intermediates.

    Recompute one room at a time for the signed-event conditioning pass and
    the present-count conditioning pass. The latter is still conditioned on
    the actual public aggregate; never impose per-room population caps.
    """
    R, N0, N1 = len(prior), int(N0), int(N1)
    if N1 == 0:
        return np.ones((R, 1)), True
    q0 = np.asarray(prior, float)
    if q0.shape != (R, N0+1):
        raise ValueError('scaled prior shape mismatch')
    old = np.arange(N0+1)
    d = np.arange(N1+1)[None, :] - old[:, None]
    idx = d + N0
    K = np.maximum(np.abs(d)-1, 0)
    neg, pos, zero = d < 0, d > 0, d == 0
    mg = np.arange(1, N0+1)

    def room_joint(i):
        base = np.broadcast_to(np.asarray(context[i]), (N0+1, context.shape[-1]))
        p, ln, lp = sign_rates(model, state_features(base, old))
        p = p.copy()
        p[0, 0] = 0.
        p /= p.sum(-1, keepdims=True)
        neg_norm = np.ones(N0+1)
        if N0:
            dep = np.exp(np.clip(log_poisson(mg[None, :]-1, ln[:, None]), -700., 0.)) * (mg[None, :] <= old[:, None])
            neg_norm = np.where(old > 0, np.maximum(dep.sum(-1), 1e-300), 1.)
        wneg = np.exp(np.clip(log_poisson(K, ln[:, None]), -700., 0.)) / neg_norm[:, None]
        wpos = np.exp(np.clip(log_poisson(K, lp[:, None]), -700., 0.))
        joint = q0[i, :, None] * (p[:, 0, None]*wneg*neg + p[:, 1, None]*zero + p[:, 2, None]*wpos*pos)
        if likelihood is not None:
            joint *= np.asarray(likelihood)[i, idx]
        return joint

    ev = np.empty((R, N0+N1+1))
    # bincount sums the very same signed diagonals as the dense loop; only
    # floating-point reduction order can differ.
    for i in range(R):
        ev[i] = np.bincount(idx.ravel(), weights=room_joint(i).ravel(), minlength=ev.shape[1])
    conditioned = fast_condition(ev, N1-N0+R*N0) if N0 else None
    scale = np.divide(conditioned, ev, out=np.zeros_like(ev), where=ev>0) if conditioned is not None else None
    present_factor = np.empty((R,N1+1))
    for i in range(R):
        j = room_joint(i)
        if scale is not None:
            j *= scale[i,idx]
        present_factor[i] = j.sum(0)
    present = fast_condition(present_factor,N1)
    if present is None:
        return initial_dist(R,N1), False
    return present, True


def v75_stream_future(prior, context, model):
    """Evaluate the unchanged learned future summary on one room at a time."""
    R = len(prior)
    p0, mu, joint = (np.empty(R) for _ in range(3))
    for i in range(R):
        a,b,c = future_summary(prior[i:i+1],context[i:i+1],model)
        p0[i],mu[i],joint[i] = a[0],b[0],c[0]
    return p0,mu,joint


def v75_stream_envelope(model, R, N, limits=FINAL_RESOURCE_LIMITS):
    """Conservative estimate, not measured RSS or a wall-clock guarantee.

    Keep global conditioning and posterior state in full, but reserve dense
    workspace for one room only. Double the original transition-work budget
    estimate (two roomwise passes), rather than claiming that faster diagonal
    binning gives permission to raise the workload cap.
    """
    if R < 1 or not v72_valid_total(N):
        return False, {'reason':'invalid_public_total_or_geometry'}
    R,N = int(R),int(round(N))
    pairs=[]
    if model.prev_total is not None: pairs.append((int(model.prev_total),N))
    if model.older_total is not None and model.prev_total is not None: pairs.append((int(model.older_total),int(model.prev_total)))
    pairs.append((N,N))
    peak=0; work=0
    for a,b in pairs:
        Q=a+b+1;target=max(0,b-a+R*a)
        # One-room dense transition, full-size signed and present DP, and
        # generous global feature/factor/copy allowance. No R-by-P joint bank.
        peak += transition_work(1,a,b)[0] + 8*(16*(R+1)*(target+1)+16*(R+1)*(b+1)+128*R*(a+b+2)+64*R*Q)
        work += 2*transition_work(R,a,b)[1]
    peak += initial_and_future_work(1,N)[0] + 8*256*R*(N+1) + 4*1024*1024
    work += initial_and_future_work(R,N)[1]
    ready = peak<=limits['estimated_peak_working_bytes'] and work<=limits['estimated_signed_conditioning_work']
    return ready, {'reason':'scaled_diagnostic_supported' if ready else 'scaled_resource_envelope',
                   'estimated_peak_working_bytes':peak, 'estimated_signed_conditioning_work':work}


class V75ScaledDiagnostic(LearnedStateFilter):
    """Independent scale-degraded observer; never computes admission scores."""

    def step_prepared(self,event,event_support,context,N,ok=True):
        if not ok:
            self.reset()
            return None
        N=int(round(N));R=len(event)
        actual_ok=True
        if self.prev_total is None:
            now=initial_dist(R,N)
            self.p_lag=now;self.prev_total=N;self.prev_context=context.copy()
        else:
            if self.older_total is None:
                previous=self.p_lag
            else:
                like=observation_likelihood(self.art['event_model'],event,event_support,self.older_total,self.prev_total,float(self.art['likelihood_strength']))
                previous,k=v75_stream_transition(self.p_lag,self.older_total,self.prev_total,self.older_context,self.art['transition_model'],like)
                actual_ok &= k
            now,k=v75_stream_transition(previous,self.prev_total,N,self.prev_context,self.art['transition_model'])
            actual_ok &= k
            self.p_lag=previous;self.older_total=self.prev_total;self.older_context=self.prev_context.copy();self.prev_total=N;self.prev_context=context.copy()
        pn=now[:,0];mu=now@np.arange(N+1)
        pa,fa,pj=v75_stream_future(now,context,self.art['future_model'])
        valid=bool(actual_ok and np.isfinite(now).all() and np.all(now>=0) and np.allclose(now.sum(1),1.,atol=1.e-7,rtol=0) and abs(float(mu.sum())-N)<=1.e-7*max(1,N))
        if not valid:
            self.reset()
            return None
        return {'posterior':now,'expected_count_now':mu,'raw_p0':pn,'raw_p_action':pa,'raw_p_joint':pj,'expected_count_action':fa,
                'room_evidence_supported':np.asarray(event_support,bool).copy(),'aggregate':N,
                'supported':True,'controller_uses_prediction':False,'admission_authorized':False}


class V75ScalingBackend(V72TrajectoryBackend):
    """V72 dense path unchanged; oversized frames use independent diagnostics.

    Proactively inspect the same steady-history bound: otherwise a large
    stable building alternates between initial predictions and resource
    rejection/reset. Reenter dense only after both current and steady bounds
    are safe, starting a fresh causal observer. No fallback count estimate is
    passed to the V73/V74 planner, nor any learned room vacancy admission.
    """

    def __init__(self, artifact):
        super().__init__(artifact)
        self._scaled = V75ScaledDiagnostic(artifact['base_filter'])
        self._scaled_active=False
        self._scaled_key=None
        self._scaled_tick=None

    def reset(self):
        super().reset()
        self._scaled.reset()
        self._scaled_active=False
        self._scaled_key=None
        self._scaled_tick=None

    def _scaled_result(self,R,resource,diagnostic):
        z=np.zeros(R,float)
        return {'supported':False,'room_supported':np.zeros(R,bool),'admit_vacant':np.zeros(R,bool),
                'p_vacant_now':z.copy(),'p_vacant_action':z.copy(),'p_joint_vacant':z.copy(),
                'p_vacant_now_count_distribution':z.copy(),'admission_score':z.copy(),
                'expected_count_now':z.copy(),'expected_count_action':z.copy(),
                'p_building_occupied_action':None,'p_opening_within_30m':None,
                'opening_applicable':False,'opening_deployment_enabled':False,
                'vacancy_now':z.copy(),'vacancy_action':z.copy(),'threshold':self.threshold,
                'resource_diagnostic':resource,
                'count_prediction':self.model._unsupported_prediction('dense_resource_guard'),
                'v75_scaled_prediction':diagnostic}

    def step(self,X,G,raw_schedule=None,*,room_ids=None,reset=False):
        if not V75_STREAM_ENABLED:
            return super().step(X,G,raw_schedule=raw_schedule,room_ids=room_ids,reset=reset)
        if reset:
            self.reset()
        R=len(X)
        try:
            N=float(G[0])
            valid_total=(np.shape(X)==(R,len(ROOM_FEATURES)) and np.shape(G)==(len(GLOBAL_FEATURES),) and v72_valid_total(N))
        except (ValueError,TypeError,IndexError,OverflowError):
            valid_total=False
        if not valid_total or R<1:
            if self._scaled_active: self.reset()
            return super().step(X,G,raw_schedule=raw_schedule,room_ids=room_ids,reset=False)
        # The exact prior G feature contract: headcount_gateway at index 0,
        # confirmed by GLOBAL_FEATURES. Guard arrays before any dense allocation.
        if GLOBAL_FEATURES[0]!='headcount_gateway':
            raise ValueError('unexpected global feature order')
        current_ready,current_d=resource_envelope(self.model.base,R,N)
        # Check the literal old guard for two preceding stages with stable N.
        # This is an engineering envelope, not a population limit.
        steady=SimpleNamespace(prev_total=int(round(N)),older_total=int(round(N)))
        steady_ready,steady_d=resource_envelope(steady,R,N)
        if current_ready and steady_ready:
            if self._scaled_active:
                self.reset()
            return super().step(X,G,raw_schedule=raw_schedule,room_ids=room_ids,reset=False)
        if not self._scaled_active:
            super().reset()
            self._scaled.reset()
            self._scaled_active=True
        diagnostic={'supported':False,'controller_uses_prediction':False,'admission_authorized':False}
        resource={**(steady_d if not steady_ready else current_d), 'dense_current':current_d,
                  'dense_steady':steady_d,'scaled_diagnostic_only':True}
        if not V75_STREAM_DIAGNOSTIC_ENABLED:
            self._scaled.reset();self._scaled_key=None;self._scaled_tick=None
            diagnostic['reason']='scaled_diagnostic_disabled'
            return self._scaled_result(R,resource,diagnostic)
        try:
            key=self.model._room_key(X,room_ids)
            tick=self.model._public_tick(G,np.isfinite(G))
            if tick is None:
                raise ValueError('invalid scaled clock')
            if (self._scaled_key!=key or self._scaled_tick is None or
                (tick-self._scaled_tick)%(7*288)!=1):
                self._scaled.reset()
            self._scaled_key=key;self._scaled_tick=tick
            ready,diag=v75_stream_envelope(self._scaled,R,N)
            diagnostic['resource_diagnostic']=diag
            if ready:
                e,s,c,total,ok=self._scaled.features.step(X,G,raw_schedule=raw_schedule)
                p=self._scaled.step_prepared(e,s,c,total,ok)
                if p is not None:
                    # Expose only count expectation vectors / raw marginal
                    # zero mass, not a potentially large history or authority.
                    diagnostic.update({k:v.copy() if isinstance(v,np.ndarray) else v for k,v in p.items() if k!='posterior'})
                else:
                    diagnostic['reason']='scaled_conditioning_or_input_unsupported'
            else:
                self._scaled.reset()
        except (ValueError,TypeError,IndexError,KeyError,AttributeError,ArithmeticError,MemoryError) as exc:
            self._scaled.reset();self._scaled_key=None;self._scaled_tick=None
            diagnostic['reason']='scaled_diagnostic_exception'
            diagnostic['error_type']=type(exc).__name__
        return self._scaled_result(R,resource,diagnostic)


# No fallback prediction can authorize HVAC. This is an exact-model
# diagnostic of an otherwise unsupported input, not a fitted new surrogate.
V72Backend = V75ScalingBackend


class TransferPolicy(TransferPolicy):
    def get_scaling_prediction(self):
        """Diagnostic-only scaled fallback output, separate from planner API."""
        last=getattr(self.actor,"_v72_last",None)
        pred=last.get("prediction") if last else None
        return copy.deepcopy(pred.get("v75_scaled_prediction")) if pred else None


"""Optional causal, prior-error-only support for learned occupancy authority.

This is NOT online retraining, a calibrated interval, or proof of occupant
presence. It merely withholds *learned-dependent* control where the preceding
thermal forecast failed its existing physical uncertainty screen. The native
policy remains authoritative; never feed this proxy into the occupancy target
or use it to create synthetic labels.

Embed before the V75 hybrid overlay. Intended call from its learned authority
selector: `learned_supported &= v75_feedback_mask(self, n_z)`; native
proposals and physical/emergency guards must remain independent.
"""

V75_FEEDBACK_GUARD = True


def v75_feedback_support(measured, prior_forecast, prior_sigma, skip_adapt, n):
    if n < 1:
        return np.zeros(max(n, 0), dtype=bool)
    empty = np.zeros(n, dtype=bool)
    if skip_adapt or prior_forecast is None or prior_sigma is None:
        return empty
    try:
        t, p, s = (np.asarray(x, dtype=float) for x in (measured, prior_forecast, prior_sigma))
        if any(x.shape != (n,) for x in (t, p, s)):
            return empty
        finite = np.isfinite(t) & np.isfinite(p) & np.isfinite(s) & (s >= 0.)
        # Match the existing V74 physical envelope; a declared engineering
        # 2-sigma screen, not a coverage probability or an occupant label.
        with np.errstate(over='ignore', invalid='ignore'):
            err = np.abs(t-p)
        return finite & np.isfinite(err) & (err <= 2. * s)
    except (ValueError,TypeError,ArithmeticError,MemoryError):
        return empty


def v75_feedback_mask(actor, n):
    if not V75_FEEDBACK_GUARD:
        return np.ones(n, dtype=bool)
    contract = getattr(getattr(actor,'response',None),'_v72_predict_contract',None)
    value = contract.get('v75_feedback_support') if isinstance(contract,dict) else None
    if not isinstance(value,np.ndarray) or value.dtype != np.bool_ or value.shape != (n,):
        return np.zeros(n,dtype=bool)
    return value.copy()


class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        if not V75_FEEDBACK_GUARD:
            return super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        # The prior prediction/sigma refer to this actual observation. Test
        # before calling parent: it expands sigma and updates gain/history.
        support = v75_feedback_support(temperature,self.prev_current,self.sigma,
                                       skip_adapt,len(self.gain))
        result = super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._v72_predict_contract['v75_feedback_support'] = support
        return result


# V75: native vacancy authority with learned occupancy as an advisory risk screen.
# Exact native matcher extracted from corrected Version 71 (6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456).
# It runs independently on the selected actor's own measured trajectory.
V75_HYBRID_ENABLED = True
V75_ADVISORY_ENABLED = True

class AdaptiveSafeOccupancy:
    """Headcount-consistent room vacancy inference for 1-, 2-, or 3-occupant buildings."""

    def __init__(self, size, room_cap=2, *, headcount_guard=True, adaptive=False):
        self.adaptive = adaptive
        self.size = size
        self.room_cap = max(1, int(room_cap))
        self.headcount_guard = headcount_guard
        self.counts = np.zeros(size, dtype=int)
        self.confidence_err = np.full(size, math.inf, dtype=float)
        self.people = None
        self.drops = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)

    def update(self, people, innovation, stable, room_cap=None):
        if room_cap is not None and room_cap != self.room_cap:
            self.room_cap = max(1, int(room_cap))
        if not math.isfinite(people) or not 0 <= people <= self.room_cap * self.size:
            self.__init__(self.size, self.room_cap, headcount_guard=self.headcount_guard, adaptive=self.adaptive)
            return np.zeros(self.size, dtype=bool)
        if self.people is None or people > self.people:
            self.counts.fill(0)
            self.confidence_err.fill(math.inf)
            self.drops = (0, 0)
        if self.drops[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse + 0.07)
            if self.headcount_guard and not self.adaptive:
                tol = 0.014 if self.room_cap == 1 else 0.016
            else:
                tol = 0.020 if self.room_cap == 1 else 0.024
            possible = self.stable & (error < tol) & (self.counts < self.room_cap)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.drops[0]]]
            self.counts[best] += 1
            for idx in best:
                prev_e = self.confidence_err[idx]
                self.confidence_err[idx] = float(error[idx]) if not math.isfinite(prev_e) else max(prev_e, float(error[idx]))
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        drop = 0 if self.people is None else int(max(0, round(self.people - people)))
        self.people = people
        self.drops = self.drops[1], drop

        vacant = self.counts >= self.room_cap
        if self.headcount_guard and np.any(vacant):
            # Never mark more rooms vacant than total headcount physically allows.
            min_occ_rooms = int(math.ceil(max(0.0, people) / float(self.room_cap)))
            max_vacant = max(0, self.size - min_occ_rooms)
            n_vac = int(np.sum(vacant))
            if n_vac > max_vacant:
                cand = np.flatnonzero(vacant)
                order = np.argsort(self.confidence_err[cand])
                keep = cand[order[:max_vacant]]
                drop_idx = cand[order[max_vacant:]]
                self.counts[drop_idx] = np.minimum(self.counts[drop_idx], self.room_cap - 1)
                vacant = np.zeros(self.size, dtype=bool)
                vacant[keep] = True
        return vacant

def v75_learned_evidence(prediction, room_valid, people, ready, service, n):
    """Distinguish unsupported, valid no-admission, and valid admission.

    Reuse the frozen V72 projection and calibration threshold. A no-admission
    decision is NOT evidence of occupancy. Only two valid interval posteriors
    both favoring occupancy (>50% occupied) provide the optional advisory veto.
    The majority criterion is a logical diagnostic, not a calibrated guarantee.
    """
    unsupported = np.zeros(n, dtype=bool)
    try:
        if not (service and ready and v72_valid_total(people) and people > 0
                and isinstance(prediction, dict) and prediction.get('supported')
                and room_valid is not None):
            return unsupported, unsupported.copy(), unsupported.copy()
        valid = np.asarray(room_valid, dtype=bool)
        score = np.asarray(prediction.get('admission_score'), dtype=float)
        p_now = np.asarray(prediction.get('vacancy_now'), dtype=float)
        p_act = np.asarray(prediction.get('vacancy_action'), dtype=float)
        threshold = float(prediction.get('threshold', math.nan))
        if (not all(x.shape == (n,) for x in (valid, score, p_now, p_act))
                or not math.isfinite(threshold) or not 0. <= threshold <= 1.):
            return unsupported, unsupported.copy(), unsupported.copy()
        valid = valid & np.isfinite(score) & np.isfinite(p_now) & np.isfinite(p_act)
        for x in (score, p_now, p_act):
            valid &= (x >= 0.) & (x <= 1.)
        if prediction.get('room_supported') is not None:
            rs = np.asarray(prediction['room_supported'], dtype=bool)
            if rs.shape != (n,):
                return unsupported, unsupported.copy(), unsupported.copy()
            valid &= rs
        if prediction.get('admit_vacant') is not None:
            projection = np.asarray(prediction['admit_vacant'], dtype=bool)
            if projection.shape != (n,):
                return unsupported, unsupported.copy(), unsupported.copy()
        admitted, reason = project_v72_vacancies(prediction, people, service, ready, valid)
        if reason != 'learned_direct':
            return unsupported, unsupported.copy(), unsupported.copy()
        # Ties or disagreement between interval posteriors are ambiguous.
        occupied_majority = valid & ~admitted & (p_now < .5) & (p_act < .5)
        return valid, admitted, occupied_majority
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError):
        return unsupported, unsupported.copy(), unsupported.copy()


def v75_select_native_vacancies(native, learned_supported, learned_admitted,
                                occupied_majority, known_unsafe_coast):
    """Never expand the native vacancy mask; use learned evidence only to veto.

    Unsupported or ambiguous learned evidence retains valid native proposals.
    A learned posterior alone cannot create a vacancy, and a bare failure to
    cross the frozen vacancy-admission threshold is never an occupied veto.
    """
    n = len(native)
    arrays = [np.asarray(x, dtype=bool) for x in
              (native, learned_supported, learned_admitted,
               occupied_majority, known_unsafe_coast)]
    if not all(x.shape == (n,) for x in arrays):
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    native, support, admit, occupied, unsafe = arrays
    veto = native & support & ~admit & occupied & unsafe
    return native & ~veto, veto


def v75_coast_evidence(actor, baseline, n):
    """Known and safe are separate: missing inputs are not a physical verdict.

    The safe flag uses the exact V74 2-sigma two-step coasting formula and no
    true occupancy or future simulator observations. Its uncertainty bound is
    an engineering heuristic, not a proof of physical safety.
    """
    zero = np.zeros(n, dtype=bool)
    try:
        if not getattr(baseline, '_v73_complete_mapping', False):
            return zero, zero.copy()
        r = actor.response
        ct = r._v72_predict_contract
        data = [np.asarray(x, dtype=float) for x in
                (r.last, ct['cur'], ct['idle'], r.memory, r.sigma)]
        lo, hi = map(float, baseline.comfort)
        if not (all(x.shape == (n,) for x in data)
                and math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            return zero, zero.copy()
        m, c, i, memory, sigma = data
        known = np.logical_and.reduce([np.isfinite(x) for x in data])
        known &= (memory >= 0.) & (memory <= 1.) & (sigma >= 0.)
        # If the thermal history itself is unsupported, it is not evidence
        # of either a safe or unsafe coast.
        if actor._v72_room_valid is None:
            return zero, zero.copy()
        valid = np.asarray(actor._v72_room_valid, dtype=bool)
        if valid.shape != (n,):
            return zero, zero.copy()
        known &= valid
        safe = known & v74_coast_support(m, c, i, memory, sigma, lo, hi, n)
        return known, safe
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError):
        return zero, zero.copy()


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """V75: retain native vacancy authority; use V72 posterior as risk advice."""
    def reset(self):
        super().reset()
        if not V75_HYBRID_ENABLED:
            return
        self._v75_native_tracker = None
        self._v75_native_tick = None
        self._v75_coast_tick = None
        self._v75_coast_known = None
        self._v75_coast_safe = None
        self._v75_vacancy_diag = {}

    def apply(self, b, obs, nominal):
        if V75_HYBRID_ENABLED:
            self._v75_vacancy_diag = {}
        return super().apply(b, obs, nominal)

    def _v75_native_vacancy(self, b, now, people, empty, eod_off, n):
        """Same V71 84-step lifecycle; never freeze native during a learned veto.

        Native evidence is positional and stateful. Additional invalid-frame,
        map and clock checks prevent stale room identity/history from granting
        fallback. They don't depend on learned model resource support.
        """
        zero = np.zeros(n, dtype=bool)
        tick = self._v72_call_tick
        eligible = bool(now and not empty and not eod_off and self.day_steps >= 84)
        if not eligible:
            self._v75_native_tracker = None
            self._v75_native_tick = None
            return zero, 'service_gate'
        try:
            if (not v72_valid_total(people) or people <= 0
                    or not isinstance(tick, (int, np.integer))
                    or not getattr(b, '_v73_complete_mapping', False)
                    or self.baseline is not b):
                raise ValueError('unsupported native frame')
            r = self.response
            innovation = np.asarray(r.innovation, dtype=float)
            raw_stable = np.asarray(r.stable)
            if (innovation.shape != (n,) or not np.isfinite(innovation).all()
                    or raw_stable.shape != (n,) or raw_stable.dtype.kind != 'b'):
                raise ValueError('invalid native response')
            stable = raw_stable.astype(bool, copy=True)
            cap = self._inferred_room_cap()
            prev = self._v75_native_tick
            tracker = self._v75_native_tracker
            if (not isinstance(tracker, AdaptiveSafeOccupancy) or tracker.size != n
                    or not isinstance(prev, (int, np.integer))
                    or (tick - prev) % (7 * 288) != 1):
                tracker = AdaptiveSafeOccupancy(n, room_cap=cap, headcount_guard=self.tail_safe,
                                                adaptive=self.adaptive_materials)
            # Copy observations so mutable response arrays cannot rewrite native
            # historical evidence; rollback deepcopy preserves independent state.
            native = tracker.update(people, innovation.copy(), stable, room_cap=cap)
            self._v75_native_tracker = tracker
            self._v75_native_tick = tick
            native = np.asarray(native, dtype=bool)
            if native.shape != (n,) or native.all():
                raise ValueError('inconsistent native vacancy')
            # The native matcher itself abstains when headcount exceeds its
            # inferred room capacity; report that explicitly.
            reason = 'native_supported' if people <= tracker.room_cap * n else 'native_capacity_unsupported'
            return native, reason
        except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError):
            self._v75_native_tracker = None
            self._v75_native_tick = None
            return zero, 'native_unsupported'

    def _v72_predict_vacant(self, b, now, soon, people, empty, eod_off, n_z):
        # Keep the existing learned call and V74 risk screening fully live,
        # even before the native/V75 authorization gate opens.
        if not V75_HYBRID_ENABLED:
            return super()._v72_predict_vacant(b, now, soon, people, empty, eod_off, n_z)
        try:
            guarded_learned = super()._v72_predict_vacant(b, now, soon, people, empty, eod_off, n_z)
        except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError, MemoryError):
            # Invalid optional model projection cannot take down physical
            # dispatch or authorize vacancy. Native inference has own checks.
            guarded_learned = np.zeros(n_z, dtype=bool)
            self._v72_prediction = None
            self._v74_last_coast_tick = None
            self._v74_last_safe_coast = None
            self._v74_vacancy_diag = {}
            self._v72_last = {
                'service': bool(now and not empty and not eod_off),
                'headcount': float(people), 'ready': bool(self._v72_ready),
                'reason': 'v75_optional_projection_failed', 'learned_supported': False,
                'vacant': guarded_learned.copy(), 'prediction': None,
                'room_feature_valid': np.zeros(n_z, dtype=bool)}
        native, native_reason = self._v75_native_vacancy(b, now, people, empty, eod_off, n_z)
        learned_supported, learned_admitted, occupied = v75_learned_evidence(
            self._v72_prediction, self._v72_room_valid, people, self._v72_ready,
            bool(now and not empty and not eod_off), n_z)
        tick = self._v72_call_tick
        known, safe = v75_coast_evidence(self, b, n_z)
        previous_known = getattr(self, '_v75_coast_known', None)
        previous_safe = getattr(self, '_v75_coast_safe', None)
        last = getattr(self, '_v75_coast_tick', None)
        if (previous_known is None or previous_safe is None
                or previous_known.shape != (n_z,) or previous_safe.shape != (n_z,)
                or not isinstance(last, (int, np.integer))
                or not isinstance(tick, (int, np.integer)) or (tick-last) % (7*288) != 1):
            previous_known = previous_safe = np.zeros(n_z, dtype=bool)
        # One or both contiguous physically known unsafe states are evidence
        # of insufficient reserve. Unknown states are NOT identified as unsafe.
        unsafe = (known & ~safe) | (previous_known & ~previous_safe)
        self._v75_coast_tick = tick
        self._v75_coast_known = known.copy()
        self._v75_coast_safe = safe.copy()
        # A separate causal feedback-consistency check may limit learned
        # influence. It never limits the native model or posterior diagnostics.
        checker = globals().get('v75_feedback_mask')
        if checker is None:
            feedback_ok = np.ones(n_z, dtype=bool)  # isolated hybrid ablation
        else:
            try:
                feedback_ok = np.asarray(checker(self, n_z))
                if feedback_ok.shape != (n_z,) or feedback_ok.dtype.kind != 'b':
                    raise ValueError('invalid feedback support')
            except (TypeError, ValueError, ArithmeticError, IndexError, KeyError, AttributeError, MemoryError):
                feedback_ok = np.zeros(n_z, dtype=bool)
        if V75_ADVISORY_ENABLED:
            selected, veto = v75_select_native_vacancies(native, learned_supported, learned_admitted,
                                                          occupied & feedback_ok, unsafe)
        else:
            selected, veto = native.copy(), np.zeros(n_z, dtype=bool)
        scoring_service = bool(now and not empty and not eod_off and
                               v72_valid_total(people) and people > 0)
        q = self._v72_last
        if isinstance(q, dict):
            q['v75_native_vacant'] = native.copy()
            q['v75_learned_supported'] = learned_supported.copy()
            q['v75_learned_admitted'] = learned_admitted.copy()
            q['v75_learned_occupied_majority'] = occupied.copy()
            q['v75_v74_guarded_learned'] = np.asarray(guarded_learned, dtype=bool).copy()
            q['v75_coast_known'] = known.copy()
            q['v75_coast_known_unsafe'] = unsafe.copy()
            q['v75_feedback_supported'] = feedback_ok.copy()
            q['v75_native_veto'] = veto.copy()
            q['vacant'] = selected.copy()
            q['v75_native_reason'] = native_reason
            q['v75_learned_reason'] = q.get('reason')
            q['reason'] = 'v75_native_advisory'
        self._v75_vacancy_diag = {
            'native_proposed_room_ticks': int(native.sum()),
            'selected_room_ticks': int(selected.sum()),
            'native_fallback_unsupported_room_ticks': int((selected & ~learned_supported).sum()),
            'native_retained_ambiguous_room_ticks': int((selected & learned_supported & ~learned_admitted & ~occupied).sum()),
            'native_retained_agreed_room_ticks': int((selected & learned_admitted).sum()),
            'native_retained_despite_occupied_evidence_room_ticks': int((selected & occupied).sum()),
            'native_vetoed_room_ticks': int(veto.sum()),
            'native_retained_feedback_unsupported_room_ticks': int((selected & occupied & ~feedback_ok & unsafe).sum()),
            'learned_only_disallowed_room_ticks': int((learned_admitted & ~native).sum()),
            'learned_unsupported_room_ticks': int((~learned_supported).sum()) if scoring_service else 0,
            'learned_not_in_service_steps': int(not scoring_service),
            'valid_learned_no_admission_room_ticks': int((learned_supported & ~learned_admitted).sum()) if scoring_service else 0,
            'known_unsafe_coast_room_ticks': int(unsafe.sum()) if scoring_service else 0,
            'native_gate_closed_steps': int(native_reason == 'service_gate'),
            'native_unsupported_steps': int(native_reason in ('native_unsupported', 'native_capacity_unsupported')),
        }
        return selected


class TransferPolicy(TransferPolicy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        if V75_HYBRID_ENABLED:
            self.v75_vacancy_statistics = {}

    def get_action(self, obs):
        if not V75_HYBRID_ENABLED:
            return super().get_action(obs)
        # Prevent a native gateway fallback from counting stale actor diagnostics.
        initial = self.actor
        initial._v75_vacancy_diag = {}
        answer = super().get_action(obs)
        for key, value in getattr(self.actor, '_v75_vacancy_diag', {}).items():
            self.v75_vacancy_statistics[key] = self.v75_vacancy_statistics.get(key, 0) + int(value)
        return answer


V75_MPC_SPEED_ENABLED = True

def _v75_candidate_equal(row, old):
    """Same order and tolerance as np.allclose(rtol=0, atol=1e-10).

    Candidate rows have already passed finite physical bounds; direct
    subtraction also preserves rejection of nonfinite differences.
    """
    if not V75_MPC_SPEED_ENABLED:
        return (np.allclose(row[:3],old[:3],rtol=0.,atol=1e-10)
                and np.allclose(row[3],old[3],rtol=0.,atol=1e-10)
                and np.allclose(row[5],old[5],rtol=0.,atol=1e-10))
    return (abs(row[0]-old[0])<=1e-10 and abs(row[1]-old[1])<=1e-10
            and abs(row[2]-old[2])<=1e-10
            and np.all(np.abs(row[3]-old[3])<=1e-10)
            and np.all(np.abs(row[5]-old[5])<=1e-10))



"""Small causal hot-opening overlay for V76, embedded into the standalone notebook."""


class OpeningHistory77:
    """One trace per observed opening, not one independent event per zone or tick."""
    def __init__(self):
        self.days = [deque(maxlen=5), deque(maxlen=5)]  # weekday / weekend
        self.last = self.arrival = self.record = self.slot = None
        self.day_ok = False
        self.zeros = 0
        self.queue = {}
        self.recent = deque(maxlen=6)
        self.air = None
        self.pending = False
        self.forecast = None
        self.previous_temperature = self.slope = None

    def begin(self, dow, hod, people, measured, weather, morning):
        self.forecast = None
        valid = (dow in range(7) and np.isfinite(hod) and np.isfinite(people)
                 and people >= 0 and np.isfinite(morning) and np.isfinite(measured).all()
                 and abs(hod*12-round(hod*12)) < 1e-3 and weather is not None
                 and weather.shape == measured.shape and np.isfinite(weather).all())
        if not valid:
            self.__init__()  # do not bridge missing public measurements
            return
        slot = round(hod*12) % 288
        key = int(dow)*288 + slot
        if self.last is not None and (key-self.last) % 2016 != 1:
            self.__init__()
        typ = int(dow >= 5)
        if self.last is None or slot == 0:
            # At a normal midnight transfer only completed earlier days to donors.
            if self.record is not None:
                self.days[self.record['typ']].append(self.record)
            self.arrival = self.record = None
            self.recent.clear()
            self.queue.clear()
            self.zeros = 0
            self.day_ok = slot <= round(morning*12)
        # Observed five-minute slope captures recent load/release directly.
        self.slope = (np.zeros_like(measured) if self.previous_temperature is None
                      else np.clip(measured-self.previous_temperature,-2.,2.))
        self.previous_temperature = measured.copy()
        self.slot, self.last = slot, key
        pair = self.queue.pop(key, None)
        if pair is not None:
            scored_slot, expected, context, valid_room, slope = pair
            err = np.clip(measured - expected, -1.5, 1.5)
            self.recent.append((scored_slot, err, context, valid_room, slope))
        # One first *observed* zero-to-positive transition. Do not equate the
        # known comfort schedule, an inferred room count or midnight with arrival.
        if people > 0 and self.arrival is None:
            self.arrival = slot
            if self.day_ok and self.zeros >= 3:
                self.record = {'slot': slot, 'typ': typ, 'samples': {}}
        self.zeros = self.zeros + 1 if people == 0 else 0
        if self.record is not None and slot <= self.arrival+5:
            for scored_slot, err, ctx, ok, slope in self.recent:
                offset = scored_slot - self.arrival
                if -3 <= offset <= 3:
                    self.record['samples'][offset] = (err, ctx, ok, slope)
        donors = self.days[typ]
        if not donors or (self.arrival is not None and self.record is None):
            # Positive at midnight, mid-session start, or insufficient observed
            # vacancy is not a first arrival. Never act on yesterday's opening.
            self.pending = False
            return
        # Median of the last three comparable openings; a real arrival
        # supersedes the forecast immediately. No cross-building state.
        clocks = [d['slot'] for d in list(donors)[-3:]]
        center = self.arrival if self.arrival is not None else int(round(float(np.median(clocks))))
        phase = slot+1-center  # scored interval; its sensor arrives ONE request later
        self.pending = -4 <= phase <= 3
        if not self.pending or (self.arrival is None and np.ptp(clocks) > 6):
            return
        rows = []
        for offset in range(phase, phase+3):
            mass = np.zeros_like(measured)
            signed = np.zeros_like(measured)
            second = np.zeros_like(measured)
            for age, day in enumerate(reversed(donors)):
                sample = day['samples'].get(offset)
                if sample is None:
                    continue
                err, out, supported, slope = sample
                # Nearby weather and recent days contribute more, not an arbitrary
                # weather-station ID. Shrink sparse data toward native (zero bias).
                w = .75**age * np.exp(-np.abs(weather-out)/4.-np.abs(self.slope-slope)/.5) * supported
                mass += w; signed += w*err; second += w*err*err
            mean = signed / np.maximum(mass, 1e-12)
            spread = np.sqrt(np.maximum(0., second/np.maximum(mass,1e-12)-mean*mean))
            # Conservative positive bias only. No room is declared vacant.
            rows.append(np.clip((mean-spread)*(mass/(1.+mass)), 0., .6))
        if any(np.any(a > 0.) for a in rows):
            self.forecast = np.stack(rows)

    def commit(self, idle, gain, air, intercept, valves, outdoor):
        if self.last is None or outdoor is None:
            return
        # At k, predict the post-action room temperature for the actually
        # issued command. Compare with public request k+2, not with k+1.
        # Log recent snippets even if an unexpected early opening has no prior.
        # Outside the early-occupancy collection interval no forecast is stored.
        if self.arrival is None or self.slot <= self.arrival+3:
            expected = (idle+gain*intercept)/(1.+gain*air)
            valid_room = (valves == 0.) & np.isfinite(expected)
            self.queue[(self.last+2)%2016] = (self.slot+1, expected, outdoor.copy(), valid_room, self.slope)
        self.air = air.copy() if self.pending else None


def v77_choose(current, idle, gain, memory, sigma, ret, outside,
               sat, recirc, peak, native_d, prev_air, bias, active,
               band, min_d, air_scale, max_flow, w_elec, fan_eff, air_cp, cop, urgency=None):
    """Compare native with a few quantized local cooling allocations at fixed AHU settings."""
    if bias is None or not np.any(active) or not np.all(np.isfinite(bias)):
        return None
    lo, hi = band
    mixed = recirc*ret + (1.-recirc)*outside
    supply = min(sat, mixed)
    scale = peak * air_scale
    native = native_d*scale
    if (scale<=0 or gain.min()<=0 or np.any(native_d<min_d-1e-6) or np.any(native_d>1)
            or not np.all(np.isfinite([ret,outside,sat,recirc,peak,w_elec,fan_eff,air_cp,cop,max_flow]))
            or min(fan_eff,air_cp,cop,max_flow)<=0 or w_elec<0):
        return None
    # Candidate rollouts share the *same* native follow-up command. These are
    # counterfactual estimates, never labels. Bias is an independently measured
    # error at the corresponding stage; don't recursively integrate it.
    def trajectory(first):
        x, free = current, idle
        out = []
        for h in range(3):
            a = first if h == 0 else native
            t = (free+gain*a*supply)/(1.+gain*a)
            out.append(t)
            free, x = free+memory*(t-x), t
        return np.stack(out)
    if urgency is not None and (urgency.shape != active.shape or not np.isfinite(urgency).all()
                                or np.any((urgency<0.)|(urgency>1.))):
        return None
    # Native planner urgency is an advisory signal, not a room-occupancy
    # label. Even a low-urgency active room retains half the comfort weight;
    # every room keeps the pointwise hot/cold protections below.
    role_weight = 1. if urgency is None else .5+.5*urgency[active]
    ref = trajectory(native)
    margin = np.minimum(.2,np.maximum(0.,sigma))
    risk = np.maximum(0.,ref+bias+margin-hi)
    supported = active & np.any((risk>0)&(bias>0), axis=0)
    if not np.any(supported) or supply >= min(hi, float(current[supported].min())):
        return None
    # Invert the dry-coil equation for additional cooling only where the
    # learned signed miss gives evidence. Do not enable AHUs or request heat.
    gap = np.maximum(0., np.max(np.where(bias>0.,risk,0.),axis=0))
    requested = np.divide(gap, gain*np.maximum(1.,hi-supply))
    add = np.minimum(np.maximum(0.,scale-native), np.where(supported, requested, 0.))
    add = np.minimum(add,.25*scale)
    donors = np.where(active & ~supported,
                      np.maximum(0.,native-min_d*scale),0.)
    menus = [('shift',add),('shift_half',.5*add)]
    if prev_air is not None and prev_air.shape == native.shape:
        hold = np.minimum(add, np.maximum(0.,prev_air-native))
        menus += [('hold',hold),('taper',.5*hold)]
    def cold(t):
        return np.maximum(0.,lo-(t-margin))
    def hot(t):
        return np.maximum(0.,t+margin+bias-hi)
    base_cold=cold(ref)
    base_hot=hot(ref)
    # Marginal fan/chiller electrical cost, unchanged controls/fuel. Preserve
    # native range + competition AHU/room bounds; penalize added airflow.
    kw_per_air = 200.*peak**2*(2.-recirc)/(1000.*fan_eff*air_cp) + max(0.,mixed-supply)/cop
    elec_per_air = w_elec * kw_per_air
    base_kwh = native.sum() * kw_per_air / 12.
    # Diagnostics are optional and must never be required by the hosted
    # inference process. Missing globals are the normal non-audited policy.
    audit = globals().get('V77_AUDIT')
    if callable(audit):
        audit('native',base_kwh,float(base_hot[:,active].max()))
    best = None
    best_delta = 0.
    for label, inc in menus:
        if np.max(inc) <= 1e-12:
            continue
        take = donors * min(1.,inc.sum()/donors.sum()) if donors.sum()>0. else 0.
        desired = native+inc-take
        # Round before comparison, exactly as gateway continuous_action.
        q = (np.asarray(2.*np.clip(desired/scale,min_d,1.)-1.,dtype=np.float32).astype(float)+1.)*.5
        a = q*scale
        if np.sum(a)>max_flow+1e-7 or np.any(np.abs(q-native_d)>.250001):
            continue
        t = trajectory(a)
        # No modelled cold-side regression in ANY room, and no new adverse
        # hot deviation in donor/non-target rooms. No permission from vacancy.
        ch, hh = cold(t), hot(t)
        if callable(audit):
            audit(label,a.sum()*kw_per_air/12.,float(hh[:,active].max()))
        if (np.any(ch>base_cold+1e-8) or np.any(hh[:,~supported]>base_hot[:,~supported]+1e-8)
                or np.any(t[:,supported] < lo)):
            continue
        # Same reward units as V76's local comfort proxy (not measured loss).
        delta = float(.6/(5.*max(1,int(active.sum()))) *
                      ((hh[:,active]-base_hot[:,active])*role_weight).sum()
                      + elec_per_air*(a.sum()-native.sum()))
        if delta < best_delta-1e-9 and hh[:,supported].max()<base_hot[:,supported].max()-1e-6:
            best_delta, best = delta, (label, q, a, supply)
    return best


def v77_meter_weight(actor, request_slot):
    """Use the start of the scored interval (k+1), not the request hour (k)."""
    slot = (request_slot+1) % (7*288)
    hour = np.array([(slot%288)//12], dtype=int)
    return float(actor._elec_gas_weights(hour, slot//288 < 5)[0][0])


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v77_history = OpeningHistory77()

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        result = super().dispatch(unit, outside, current, demand, lower, low, high,
                                  continuous, discrete, flush_only=flush_only)
        h = self._v77_history
        if (h.forecast is None or flush_only or not discrete[unit['run']] or
                self.ctx_eod_off or self.ctx_empty or self.holiday_mode or not self.mpc_enabled or
                getattr(self,'_v73_planner_blocked',True) or getattr(self,'_dayrx_failed',False) or
                not getattr(self.baseline,'_v73_complete_mapping',False) or
                not (self.ctx_soon or self.ctx_now) or np.any(result[2]!=0.)):
            return result
        sl = self.slices.get(id(unit))
        if sl is None:
            return result
        gain = self.response.gain[sl]
        idle = low-gain*lower
        lo, hi = self.baseline.comfort
        active = ~((low<lo-.5)&(high>hi+.5))
        if (np.any(demand>0.) or not np.any(active) or
                any(self._emergency_risk(current,idle,active,lo,hi,True))):
            return result
        d = np.array([(float(continuous[z['damper']])+1.)*.5 for z in unit['zones']])
        peak = math.sqrt(max(0.,5.*(float(continuous[unit['pressure']])+1.)))
        sat = 295.+10.*float(continuous[unit['supply']])
        limits = self._running_limits()
        recirc = min(limits.max_recirc if limits else .7,(1.+float(continuous[unit['recirc']]))*.5)
        area = self.areas[id(unit)]
        ret = float(np.dot(area,current))
        supply = min(sat,recirc*ret+(1.-recirc)*outside)
        if (not np.allclose(result[0],self.AIR*peak*d,rtol=2e-6,atol=2e-6)
                or not np.allclose(result[1],result[0]*supply,rtol=2e-6,atol=2e-6)):
            return result
        cap = self.MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None:
            cap = self.hvac_id.get_ahu_max_flow(self._ahu_index(unit), emergency=False)
        previous = None if h.air is None else h.air[sl]
        intent = getattr(self,'_v73_planning_intent',None)
        urgency = None if not intent or 'urgency' not in intent else intent['urgency'][sl]
        choice = v77_choose(current,idle,gain,self.response.memory[sl],self.response.sigma[sl],
                            ret,outside,sat,recirc,peak,d,previous,h.forecast[:,sl],active,
                            (lo,hi),limits.min_damper if limits else .10,self.AIR,cap*self.AIR_RHO_CP,
                            v77_meter_weight(self,h.last),
                            self.FAN_EFF,self.AIR_RHO_CP,self.COOL_COP,urgency)
        if choice is None:
            return result
        label, q, air, supply = choice
        self._v73_note('v77_'+label)
        if globals().get('V77_SHADOW',False) is True:
            return result
        for z, value in zip(unit['zones'],q):
            continuous[z['damper']] = 2.*value-1.
        return air, air*supply, result[2]


V77_AUDIT = None  # Optional paired proxy diagnostics; never used as control input.
V77_SHADOW = False  # Diagnostics only: still evaluates alternatives, never applies them.

# --- v80_passive.py ---
# Explicit experimental activation; disabled is exact V78 behavior. A diagnostic
# callback can independently evaluate the proposal without committing commands.
V80_PASSIVE_ENABLED = False
V80_PASSIVE_AUDIT = None

def _v80_primary_note(actor, unit, label, **data):
    audit=globals().get('V80_PASSIVE_AUDIT')
    if callable(audit):
        sl=actor.slices.get(id(unit))
        audit('primary_'+label,dict(ahu_slice_start=None if sl is None else sl.start,**data))


def _v80_passive_note(actor, label, **data):
    audit = globals().get('V80_PASSIVE_AUDIT')
    if callable(audit):
        audit(label, data)
    if globals().get('V80_PASSIVE_ENABLED', False) is True:
        actor._v73_note('v80_passive_' + label)

def _v80_passive_compare(actor, unit, outside, current, demand, lower, low, high,
                         continuous, native, sl):
    """Compare final native running command against immediate OFF, native continuation.

    Only ordinary in-service dry cooling with complete mapping, uncertainty
    support and no safety/planner veto. Every served room must be safe over
    the current/pending and two-step unforced envelope; no vacancy permission.
    """
    r = actor.response
    lo, hi = map(float, actor.baseline.comfort)
    n = len(current)
    gain = r.gain[sl]
    sigma = r.sigma[sl]
    memory = r.memory[sl]
    idle = low-gain*lower
    if not (math.isfinite(outside) and math.isfinite(actor.ctx_tank) and
            310. <= actor.ctx_tank <= 350. and hi > lo and
            all(np.shape(x)==(n,) and np.isfinite(x).all()
                for x in (current,idle,gain,sigma,memory,r.last[sl],demand,low,high,*native)) and
            np.all(gain>0.) and np.all(sigma>=0.) and np.all(low<=high)):
        _v80_passive_note(actor,'invalid_input'); return False
    if np.any(native[2]!=0.) or np.any(demand>0.):
        _v80_passive_note(actor,'not_dry_cooling'); return False
    if any(actor._emergency_risk(current,idle,np.ones(n,dtype=bool),lo,hi,True)):
        _v80_passive_note(actor,'native_emergency'); return False
    if not np.all(v74_coast_support(r.last[sl],current,idle,memory,sigma,lo,hi,n)):
        _v80_passive_note(actor,'coast_envelope_reject'); return False
    limits = actor._running_limits()
    area = actor.areas[id(unit)]
    sat = 295.+10.*float(continuous[unit['supply']])
    recirc = min(.7,limits.max_recirc if limits else .7,
                 (1.+float(continuous[unit['recirc']]))*.5)
    peak = math.sqrt(max(0.,5.*(1.+float(continuous[unit['pressure']]))))
    damp = np.array([(1.+float(continuous[z['damper']]))*.5 for z in unit['zones']])
    mixed = recirc*float(np.dot(area,current))+(1.-recirc)*outside
    supply = min(sat,mixed)
    air, intercept, valve = native
    if (peak<=0. or not np.isfinite(area).all() or not np.isfinite(damp).all()
            or np.any(air<=0.) or not np.allclose(air,actor.AIR*peak*damp,rtol=2e-6,atol=2e-6)
            or not np.allclose(intercept,air*supply,rtol=2e-6,atol=2e-6)):
        _v80_passive_note(actor,'native_physics_mismatch'); return False
    # Keep native target bands and occupied schedule unchanged. By requiring
    # all rooms safe even if admitted vacant, the OFF option cannot exploit an
    # uncertain room occupancy prediction.
    vacant=(low<lo-.5)&(high>hi+.5)
    safe_margin=np.clip(actor.base_margin+actor.sigma_mult*sigma,.015,.095)
    we,wg,occ,te,tg,ts=actor._step_weights(actor.horizon,actor.ctx_now,actor.ctx_soon)
    zeros=np.zeros(n,dtype=float)
    scores,resources,cold,hot=actor._v74_rollout_score(
        np.array([True,False]),np.array([sat,305.]),np.array([recirc,.7]),
        np.array([peak,1.]),np.stack((air,zeros)),np.stack((valve,zeros)),outside,
        area,current,idle,gain,memory,lo,hi,low,high,safe_margin,vacant,
        we,wg,occ,te,tg,ts,sl,False)
    if not all(np.isfinite(a).all() for a in (scores,resources,cold,hot)):
        _v80_passive_note(actor,'score_nonfinite'); return False
    if (np.any(resources[1]>resources[0]+1e-12) or
        np.any(cold[1]>cold[0]+1e-10) or np.any(hot[1]>hot[0]+1e-10)):
        _v80_passive_note(actor,'native_guard_reject'); return False
    if not scores[1] < scores[0]*(1.-actor.min_gain_frac)-1e-8:
        _v80_passive_note(actor,'gain_reject',native=float(scores[0]),off=float(scores[1])); return False
    _v80_passive_note(actor,'qualified',native=float(scores[0]),off=float(scores[1]))
    return True


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,
                                continuous,discrete,flush_only=flush_only)
        enabled=globals().get('V80_PASSIVE_ENABLED',False) is True
        audit=globals().get('V80_PASSIVE_AUDIT')
        if not enabled and not callable(audit):
            return result
        sl=self.slices.get(id(unit))
        if (sl is None or flush_only or not self.coast_enabled or not self.mpc_enabled or
            not self.ctx_now or self.ctx_empty or self.ctx_eod_off or self.holiday_mode or
            getattr(self,'_v73_planner_blocked',True) or getattr(self,'_dayrx_failed',False) or
            not getattr(self.baseline,'_v73_complete_mapping',False) or
            getattr(self,'_v73_planning_intent',None) is None or
            getattr(getattr(self,'_v77_history',None),'forecast',None) is not None):
            _v80_passive_note(self,'context_veto'); return result
        if not discrete[unit['run']]:
            _v80_passive_note(self,'already_off'); return result
        try:
            choice=_v80_passive_compare(self,unit,outside,current,demand,lower,low,high,
                                         continuous,result,sl)
        except Exception:
            _v80_passive_note(self,'comparison_exception'); return result
        if not choice or not enabled:
            return result
        # Same transaction as native idle: set AHU bit and normalized
        # continuous fields, return zero flow/intercept/valves for the
        # shared pending thermal response and parent water transaction.
        discrete[unit['run']]=0
        continuous[unit['pressure']]=-1.
        continuous[unit['supply']]=1.
        continuous[unit['recirc']]=1.
        for zone in unit['zones']:
            continuous[zone['damper']]=-1.
        _v80_passive_note(self,'selected')
        zeros=np.zeros_like(current)
        return zeros,zeros.copy(),zeros.copy()

V80_MINSERVICE_ENABLED = True
V80_MINSERVICE_AUDIT = None
"""Experimental minimum thermal service candidates with native scoring unchanged."""

def minservice_rows(actor, outside, returning, current, idle, gain, low, high,
                    real_low, real_high, demand, lower, vacant, safe_margin,
                    run0,sat0,recirc0,peak0,dampers,air0,valve0,limits):
    """Minimize first-step dry cooling at both native return/drift corners.

    Keep native candidate families, native rollout and all first-step guards.
    Target both legal and the controller's existing uncertainty margin, and
    reuse the available SAT/recirculation menu rather than tune to one climate.
    Every candidate is projected, re-decoded and evaluated for actual command
    geometry before being supplied to the unchanged scorer.
    """
    if not getattr(actor,'ctx_now',False) or getattr(actor,'ctx_empty',False) or getattr(actor,'ctx_eod_off',False):
        return [],'context'
    if getattr(actor,'holiday_mode',False) or not np.any(~vacant):
        return [],'context'
    arrays=(current,idle,gain,low,high,demand,lower,safe_margin)
    if not all(np.shape(x)==np.shape(current) and np.isfinite(x).all() for x in arrays) or np.any(gain<=0) or not math.isfinite(outside) or not math.isfinite(returning):
        return [],'invalid'
    if np.any(demand>1e-10) or not np.any(demand<0) or not bool(run0[0]) or np.any(valve0[0]>1e-10):
        return [],'not_dry'
    # Existing legal equipment limits; retain native normal-dispatch peak bound.
    pmin=limits.min_peak if limits is not None else 1.0
    dmin=limits.min_damper if limits is not None else .10
    rmax=min(.70,limits.max_recirc if limits is not None else .70)
    ac=actor.AIR
    maxvol=actor.MAX_FLOW_M3_S
    if actor.adaptive_hvac and actor.hvac_id is not None and actor._cur_ahu_idx is not None:
        maxvol=actor.hvac_id.get_ahu_max_flow(actor._cur_ahu_idx,emergency=False)
    cap=maxvol*actor.AIR_RHO_CP
    if not (0<pmin<=1.60 and 0<=dmin<=1 and 0<=rmax<=1 and ac>0 and cap>0):return [],'limits'
    pairs=sorted({(float(s),float(r)) for on,s,r in zip(run0,sat0,recirc0) if on})
    rows=[];fails={}
    def fail(reason):fails[reason]=fails.get(reason,0)+1
    for use_margin in (False,True):
        L=np.where(vacant,low,real_low+(safe_margin if use_margin else 0.))
        U=np.where(vacant,high,real_high-(safe_margin if use_margin else 0.))
        if np.any(L>=U):continue
        for sat,r in pairs:
            # Legal float32 command reconstruction, not just continuous optimizer values.
            sat=295.+10.*float(np.float32((sat-295.)/10.))
            r=min(rmax,(1.+float(np.float32(2.*min(r,rmax)-1.)))*.5)
            Sc=min(sat,r*(returning-.25)+(1.-r)*outside)
            Sh=min(sat,r*(returning+.25)+(1.-r)*outside)
            S=min(sat,r*returning+(1.-r)*outside)
            # Strict dry cooling only. If a candidate supply cannot cool any room
            # needing reduction, or would require heat, abstain.
            gap=U-Sh
            if np.any((idle+.02>U)&(gap<=0.)) or np.any(idle-.02<L):
                fail('temperature_infeasible');continue
            required=np.maximum(0.,idle+.02-U)/(gain*np.maximum(gap,1e-12))
            p_req=max(pmin,float(np.max(required))/ac)
            if not math.isfinite(p_req) or p_req>1.60:fail('peak');continue
            p32=np.float32(.2*p_req*p_req-1.)
            p=math.sqrt(max(0.,5.*(float(p32)+1.)))
            if p<p_req:
                p32=np.nextafter(p32,np.float32(np.inf));p=math.sqrt(max(0.,5.*(float(p32)+1.)))
            if p>1.60+1e-7:fail('peak');continue
            reqd=np.maximum(dmin,required/(ac*p))
            if np.any(reqd>1.+1e-10):fail('damper');continue
            d32=(2.*np.minimum(1.,reqd)-1.).astype(np.float32)
            d=(d32.astype(float)+1.)*.5
            below=d<reqd
            d32[below]=np.nextafter(d32[below],np.float32(np.inf))
            d=(d32.astype(float)+1.)*.5
            air=ac*p*d
            # Only physically admissible rows, no cap/command clipping.
            if np.any(d<dmin-1e-10) or np.any(d>1.) or air.sum()>cap:
                fail('capacity');continue
            # Match both native perturbations. Permit numerical roundoff only.
            tc=(idle-.02+gain*air*Sc)/(1+gain*air)
            th=(idle+.02+gain*air*Sh)/(1+gain*air)
            if np.any(tc<L-2e-6) or np.any(th>U+2e-6):
                fail('floor_or_corner');continue
            # Native projection would compute reheat against original lower/low.
            # Exclude rows that require any new water service.
            if np.any(lower-air*(S-low)>1e-8):
                fail('would_reheat');continue
            if any(on and abs(sat-s0)<1e-6 and abs(r-r0)<1e-6 and abs(p-p0)<1e-6 and np.allclose(air,a0,rtol=0,atol=2e-7) and np.all(v0==0) for on,s0,r0,p0,a0,v0 in zip(run0,sat0,recirc0,peak0,air0,valve0)):
                fail('duplicate_native');continue
            nominal_power=(air.sum()*(200./(1000.*actor.FAN_EFF*actor.AIR_RHO_CP))*(p*p)*(2.-r) + air.sum()*max(0.,r*returning+(1.-r)*outside-S)/actor.COOL_COP)
            rows.append((nominal_power,sat,r,p,d,air,np.zeros_like(air),'v80_minservice_margin' if use_margin else 'v80_minservice_legal'))
    # Select one best minimum service per target, not a Cartesian product.
    picks=[]
    for label in ('v80_minservice_margin','v80_minservice_legal'):
        options=sorted((q for q in rows if q[-1]==label),key=lambda q:q[0])
        if not options:continue
        row=options[0][1:]
        if any(abs(row[0]-old[0])<1e-7 and abs(row[1]-old[1])<1e-7 and abs(row[2]-old[2])<1e-7 and np.allclose(row[4],old[4],rtol=0,atol=2e-7) for old in picks):
            continue
        picks.append(row)
    return picks,fails

"""Private dry-cooling opening plan; no hidden observations or score inputs.

Compare the same first action alternatives with a common constant-flow
continuation calculated from room gains, memory, drift, equipment limits
and the earliest supported opening deadline. Shadow only by default.
"""

V80_MORNING_ENABLED = True
V80_MORNING_AUDIT = None

def _morning_note(reason, **kw):
    hook=globals().get('V80_MORNING_AUDIT')
    if callable(hook): hook(reason,kw)

def _morning_project(a, air, pmin, dmin, cap):
    """Quantize actual pressure/damper commands, preserving requested minima."""
    if not np.any(air>1e-10):
        return (False,pmin,np.zeros_like(air),np.zeros_like(air))
    peak=max(pmin,float(np.max(air))/a.AIR)
    if peak>1.60: return None
    p32=np.float32(.2*peak**2-1.)
    p=math.sqrt(max(0.,5.*(1+float(p32))))
    if p<peak: p32=np.nextafter(p32,np.float32(np.inf));p=math.sqrt(max(0.,5.*(1+float(p32))))
    d=np.maximum(dmin,air/(a.AIR*p))
    if np.any(d>1.):return None
    d32=(2*d-1).astype(np.float32)
    d_actual=(1+d32.astype(float))*.5
    d32[d_actual<d]=np.nextafter(d32[d_actual<d],np.float32(np.inf))
    d=(1+d32.astype(float))*.5
    actual=a.AIR*p*d
    if np.any(d>1.) or p>1.60+1e-7 or actual.sum()>cap:return None
    return True,p,d,actual

def _morning_predict(x,f,g,m,air,supply,steps):
    for _ in range(steps):
        t=(f+g*air*supply)/(1.+g*air)
        f=f+m*(t-x);x=t
    return x,f

def _morning_constant(a,x,f,g,m,sc,sh,L,U,steps,pmin,dmin,cap):
    # Find componentwise minimum constant air for the warm corner's deadline.
    lo=np.zeros_like(g);hi=np.full_like(g,a.AIR*1.60)
    if np.any(_morning_predict(x[1],f[1],g,m,hi,sh,steps)[0]>U):return None
    for _ in range(15):
        mid=(lo+hi)*.5
        over=_morning_predict(x[1],f[1],g,m,mid,sh,steps)[0]>U
        lo=np.where(over,mid,lo);hi=np.where(over,hi,mid)
    # Exact zero demand remains OFF, rather than a spurious tiny positive flow.
    coast=_morning_predict(x[1],f[1],g,m,np.zeros_like(g),sh,steps)[0]
    row=_morning_project(a,np.where(coast<=U,0.,hi),pmin,dmin,cap)
    if row is None:return None
    _,_,_,air=row
    for j,S in enumerate((sc,sh)):
        T,F=x[j].copy(),f[j].copy()
        for _ in range(steps):
            T,F=_morning_predict(T,F,g,m,air,S,1)
            if np.any(T<L-2e-6):return None
        if np.any(T>U+2e-6):return None
    return row

def _morning_plan(a, current,idle,g,m,weights, outside,lo,hi,margin,deadline,
                  native_sat,native_rec,native_peak,native_d,native_air, w_elec,pmin,dmin,rcap,cap,bias=None,allow_defer=True):
    """Forecast alternatives: native now, minimum uniform service, defer one.
    Constant observed weather, native drift/memory corners. All room deadlines
    share the conservative first-building-arrival deadline. No vacancy inferred.
    """
    L=lo+margin;U=hi-margin-(0. if bias is None else bias)
    if deadline<2 or deadline>12 or np.any(L>=U):return None,'deadline'
    if np.any(idle-.02<L):return None,'cold_risk'
    X=np.stack([current,current]);F=np.stack([idle-.02,idle+.02])
    # Conservative supply range across the entire recovery path. Room model
    # supplies are upper bounded by the current/comfort envelope.
    ret_c=min(float(weights@current),float(weights@L))-.25
    coast_x=current.copy();coast_f=idle+.02
    ret_h=max(float(weights@current),float(weights@U))
    for _ in range(deadline):
        coast_x,coast_f=_morning_predict(coast_x,coast_f,g,m,np.zeros_like(g),0.,1)
        ret_h=max(ret_h,float(weights@coast_x))
    ret_h+=.25
    def supply(s,r):return min(s,r*ret_c+(1-r)*outside),min(s,r*ret_h+(1-r)*outside)
    def step_cost(x, row,sat,r,w):
        on,p,_,air=row
        if not on:return 0.
        mixed=r*float(weights@x)+(1-r)*outside
        return float(w)*float(air.sum())*(200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)*p*p*(2-r)+max(0.,mixed-sat)/a.COOL_COP)
    def eval_seq(first,sat,r,tail_sat,tail_r):
        sc,sh=supply(sat,r);tc,th=supply(tail_sat,tail_r)
        x,f=_morning_predict(X,F,g,m,first[3],np.array([sc,sh])[:,None],1)
        if np.any(x<L-2e-6):return None
        tail=_morning_constant(a,x,f,g,m,tc,th,L,U,deadline-1,pmin,dmin,cap)
        if tail is None:return None
        cost=step_cost(current,first,sat,r,w_elec[0])
        for h in range(1,deadline):
            cost+=step_cost(x[1],tail,tail_sat,tail_r,w_elec[h])
            x,f=_morning_predict(x,f,g,m,tail[3],np.array([tc,th])[:,None],1)
        return (cost,float(np.max(x[1]-U)),first,sat,r,tail)
    nr=(True,native_peak,native_d,native_air)
    pairs=[]
    for s,r in ((native_sat,native_rec),(native_sat,0.),(native_sat,rcap)):
        r=(1+float(np.float32(2*r-1)))*.5
        if r>rcap+1e-8:continue
        if (s,r) not in pairs:pairs.append((s,r))
    ref=[q for s,r in pairs if (q:=eval_seq(nr,native_sat,native_rec,s,r)) is not None]
    if not ref:return None,'native_unqualified'
    ref=min(ref,key=lambda q:q[0])
    options=[]
    for s,r in pairs:
        sc,sh=supply(s,r)
        row=_morning_constant(a,X,F,g,m,sc,sh,L,U,deadline,pmin,dmin,cap)
        if row is not None:
            v=eval_seq(row,s,r,s,r)
            if v is not None:options.append(('uniform',v))
        off=(False,pmin,np.zeros_like(g),np.zeros_like(g))
        v=eval_seq(off,305.,rcap,s,r)
        if allow_defer and v is not None:options.append(('defer',v))
    if not options:return None,'no_alternative'
    name,best=min(options,key=lambda q:q[1][0])
    # Require the established native gain hurdle and nonnegative cost.
    if not (0<=best[0]<ref[0]*(1.-a.min_gain_frac)-1e-8):return None,'gain'
    return (name,best,ref),'qualified'


def _morning_primary(actor,unit,outside,current,idle,gain,mem,low,high,real_low,real_high,
                     demand,lower,vacant,safe_margin,run0,sat0,recirc0,peak0,dampers,air0,valve0,best_idx,
                     costs,forecast_risk):
    """Same native menu and emergency path, before the existing V77 overlay."""
    if actor.ctx_now or not actor.ctx_soon:return None
    if actor.ctx_people!=0. or actor.ctx_empty or actor.ctx_eod_off or actor.holiday_mode or not actor.mpc_enabled:
        _morning_note('context_veto');return None
    if getattr(actor,'_v73_planner_blocked',True) or getattr(actor,'_dayrx_failed',False) or not getattr(actor.baseline,'_v73_complete_mapping',False):
        _morning_note('planner_veto');return None
    if forecast_risk or not np.isfinite(costs[best_idx]):
        _morning_note('native_safety_veto');return None
    if not run0[best_idx]:
        _morning_note('already_off');return None
    if np.any(demand>0.) or np.any(valve0[best_idx]>0.):
        _morning_note('mixed_veto');return None
    sl=actor.slices[id(unit)]
    h=getattr(actor,'_v77_history',None)
    sig=actor.response.sigma[sl]
    if (not all(np.isfinite(q).all() for q in (gain,mem,sig,current,idle))
        or np.any(gain<=0.) or np.any(mem<0.) or np.any(mem>=1.) or np.any(sig<0.)):
        _morning_note('invalid');return None
    slot=round(actor.ctx_hod*12)
    deadline=round(actor.baseline.morning*12)
    if h is not None:
        for day in h.days[int(not actor.ctx_weekday)]:
            deadline=min(deadline,int(day['slot'])-1)
    steps=deadline-slot
    if steps<2 or steps>12:
        _morning_note('deadline',steps=steps);return None
    limit=actor._running_limits();pmin=limit.min_peak if limit else 1.;dmin=limit.min_damper if limit else .1;rcap=min(.7,limit.max_recirc if limit else .7)
    cap=actor.MAX_FLOW_M3_S
    if actor.adaptive_hvac and actor.hvac_id is not None:cap=actor.hvac_id.get_ahu_max_flow(actor._ahu_index(unit),emergency=False)
    cap*=actor.AIR_RHO_CP
    d=np.asarray(dampers[best_idx])
    sat=float(sat0[best_idx]);r=float(recirc0[best_idx])
    w=actor.areas[id(unit)]
    projection=_morning_project(actor,np.asarray(air0[best_idx]),pmin,dmin,cap)
    if projection is None:_morning_note('native_projection');return None
    _,pp,dd,aa=projection
    if not np.allclose(aa,air0[best_idx],rtol=2e-6,atol=2e-6):
        _morning_note('native_projection');return None
    # Keep the native original V77 correction, and protect the modeled
    # deadline with its positive rebound envelope instead of deleting it.
    forecast=getattr(h,'forecast',None)
    bias=np.max(forecast[:,sl],axis=0) if forecast is not None else np.zeros_like(gain)
    slots=(slot+np.arange(1,steps+1))%288
    elec,_=actor._elec_gas_weights(slots//12,actor.ctx_weekday)
    rule,why=_morning_plan(actor,current,idle,gain,mem,w,outside,real_low,real_high,safe_margin,
                            steps,sat,r,pp,dd,aa,elec,pmin,dmin,rcap,cap,bias=bias,allow_defer=forecast is None)
    if rule is None:_morning_note(why,steps=steps,rebound=forecast is not None);return None
    name,best,ref=rule;c,dev,row,s,r,_=best;on,p,d,air=row
    _morning_note('qualified',kind=name,steps=steps,base_cost=ref[0],new_cost=c,base_deadline_margin=ref[1],new_deadline_margin=dev,
                 native_air=float(aa.sum()),new_air=float(air.sum()),native_sat=sat,new_sat=s,rebound=forecast is not None)
    return bool(on),s,r,p,d,air,np.zeros_like(air),'v80_morning_'+name



# --- V81 online transition memory ---
"""Online room transition knowledge base. Only gateway-visible data and emitted actions.

The physical model remains the extrapolator. Interpolate its errors on supported
dry-cooling/coast examples, with independent prequential admission. No new
occupancy authorization, heating model, simulator access or reward feedback.
"""

V81_EXPERIENCE_ENABLED = True
V81_EXPERIENCE_CONTROL = True

class V81Experience:
    """One bounded archive per policy/building; speculative actor snapshots share
    a read-only reference. Only the outer policy wrapper writes after dispatch.
    Feature units: K, K, K, K, persons, K/kW, dimensionless, kW/K, kW.
    """
    F = 9
    K = 8
    BANK = 128
    EVAL_MIN = 16
    # Regularization scales, not fixed building physics or comfort targets.
    SCALE_FLOOR = np.array([.25,.5,.025,.025,.25,.025,.025,.01,.05],np.float32)

    def __init__(self,n,nc,nd,capacity=8640,bank=None,nobs=0):
        self.n = int(n)
        self.bank = int(self.BANK if bank is None else bank)
        # up to 48 MiB for complete room records + building action vectors
        self.capacity = min(int(capacity), 48*1024**2//(4*(self.n*(self.F+3)+nc+nd+nobs+3)))
        if self.capacity < self.K+2 or self.bank < self.K:
            raise ValueError('experience capacity')
        self.rows = np.zeros((self.capacity,self.n,self.F+3),np.float32)
        self.cmd = np.zeros((self.capacity,nc),np.float32)
        self.discrete = np.zeros((self.capacity,nd),np.int32)
        self.keys = np.full(self.capacity,-1,np.int32)
        self.observations = np.zeros((self.capacity,nobs),np.float32)
        self.index = np.full((2,self.n,self.bank),-1,np.int32)
        self.ptr = np.zeros((2,self.n),np.int64)
        self.eval_n = np.zeros((2,self.n),np.int64)
        self.err_native = np.zeros((2,self.n))
        self.err_local = np.zeros((2,self.n))
        self.pending = {}
        self.last = None
        self.writes = 0

    def __deepcopy__(self,memo):
        # Actor snapshot/rollback is read-only with respect to the archive.
        memo[id(self)] = self
        return self

    def break_sequence(self):
        self.pending.clear()
        self.last = None

    def observe(self,key,temperature,people,now):
        """Open decision k; only a contiguous k-2 prediction gets a label."""
        if self.last is not None and (key-self.last)%2016 != 1:
            self.break_sequence()
        self.last = key
        for p in self.pending.values():
            p['stable'] &= (p['people']==people and p['now']==now)
        p = self.pending.pop(key,None)
        if p is None:return
        x,pred,local,support,mode = (p[k] for k in ('x','pred','local','support','mode'))
        valid = np.isfinite(temperature) & np.isfinite(pred) & np.isfinite(x).all(axis=1)
        res = np.asarray(temperature)-pred
        # Evaluate the prediction made BEFORE the target became observable.
        scored = valid & support & p['stable'] & (mode>=0)
        for typ in (0,1):
            i = np.flatnonzero(scored & (mode==typ))
            q = np.minimum(self.eval_n[typ,i]+1,128)
            alpha = 1./q
            self.err_native[typ,i] += alpha*(np.abs(res[i])-self.err_native[typ,i])
            self.err_local[typ,i] += alpha*(np.abs(res[i]-local[i])-self.err_local[typ,i])
            self.eval_n[typ,i] += 1
        j = self.writes % self.capacity
        # A ring overwrite invalidates all references to that slot.
        if self.writes >= self.capacity:self.index[self.index==j] = -1
        self.rows[j,:,:self.F] = x
        self.rows[j,:,self.F] = pred
        self.rows[j,:,self.F+1] = temperature
        self.rows[j,:,self.F+2] = p['measured']
        self.cmd[j] = p['c'];self.discrete[j] = p['d'];self.keys[j] = p['key']
        self.observations[j] = p['obs']
        self.writes += 1
        # Record all valid transitions, but only stable dry/off samples enter
        # the prediction index. No heating correction from an unverified tank.
        for typ in (0,1):
            ids = np.flatnonzero(valid & p['stable'] & (mode==typ))
            if len(ids):
                recent=self.bank//2
                slot=self.ptr[typ,ids]%recent
                evicted=self.index[typ,ids,slot].copy()
                old_seen=self.ptr[typ,ids]-recent+1
                # Move evicted recent examples into a deterministic reservoir
                # of earlier days. No historic row appears in both halves.
                old=np.maximum(1,old_seen)
                h=(old*1103515245+(ids+1)*2654435761+typ*48271)&0x7fffffff
                choice=np.where(old_seen<=self.bank-recent,old_seen-1,h%old)
                save=(evicted>=0)&(old_seen>0)&(choice<self.bank-recent)
                self.index[typ,ids[save],recent+choice[save]]=evicted[save]
                self.index[typ,ids,slot]=j
                self.ptr[typ,ids]+=1

    def enqueue(self,key,x,pred,mode,measured,c,d,people,now,obs=None):
        if self.last != key:return
        obs=np.empty(0,np.float32) if obs is None else np.asarray(obs,np.float32)
        if obs.shape!=(self.observations.shape[1],):return
        delta,support = self.interpolate(x[None,:,:],mode[None,:],np.arange(self.n))
        self.pending[(key+2)%2016]=dict(x=x.copy(), pred=pred.copy(),
            local=delta[0].copy(),support=support[0].copy(),mode=mode.copy(),
            measured=measured.copy(),c=c.copy(),d=d.copy(),people=people,
            now=now,stable=True,key=key,obs=obs.copy())

    def interpolate(self,x,mode,ids):
        """Local constant kernel regression (interpolation of physical residual).
        Samples include a recent ring and a deterministic reservoir of older
        examples of the same room and action family; scales are learned.
        Outside observed feature support, return the native prediction.
        """
        x=np.asarray(x,dtype=np.float32);mode=np.asarray(mode);ids=np.asarray(ids,dtype=int)
        nrow,nroom,_=x.shape
        out=np.zeros((nrow,nroom),float);ok=np.zeros_like(out,dtype=bool)
        if self.writes<self.K:return out,ok
        for typ in (0,1):
            if not np.any(mode==typ):continue
            bank=self.index[typ,ids]
            valid=bank>=0
            if not np.any(valid.sum(1)>=self.K):continue
            data=self.rows[np.maximum(0,bank),ids[:,None]]
            a=data[:,:,:self.F]
            y=np.where(valid,data[:,:,self.F+1]-data[:,:,self.F],0.)
            count=valid.sum(1).clip(min=1)
            mean=np.where(valid[:,:,None],a,0.).sum(1)/count[:,None]
            var=np.where(valid[:,:,None],(a-mean[:,None])**2,0.).sum(1)/count[:,None]
            scale=np.maximum(np.sqrt(var),self.SCALE_FLOOR)
            low=np.where(valid[:,:,None],a,np.inf).min(1)
            high=np.where(valid[:,:,None],a,-np.inf).max(1)
            # Do not extrapolate using an arbitrary nearest observation.
            within=((x>=low[None]-.25*scale[None])&(x<=high[None]+.25*scale[None])).all(2)
            dist=np.zeros((nrow,nroom,self.bank),np.float32)
            for f in range(self.F):
                dist+=((x[:,:,f,None]-a[None,:,:,f])/scale[None,:,None,f])**2
            dist/=self.F
            dist=np.where(valid[None],dist,np.inf)
            ix=np.argpartition(dist,self.K-1,axis=2)[:,:,:self.K]
            dd=np.take_along_axis(dist,ix,axis=2)
            yy=np.take_along_axis(np.broadcast_to(y,(nrow,)+y.shape),ix,axis=2)
            supported=(mode==typ)&within&np.isfinite(x).all(2)&(dd.max(2)<=1.)
            w=np.exp(-dd);w=np.where(np.isfinite(w),w,0.)
            mass=w.sum(2)
            d=np.divide((w*yy).sum(2),mass,out=np.zeros_like(mass),where=mass>0)
            # Conservative shrink toward physics as distance grows. No
            # arbitrary learned change outside measured local residual range.
            d*=np.minimum(1.,mass/self.K)
            out=np.where(supported,d,out)
            ok|=supported
        return out,ok

    def rank_delta(self,x,mode,ids,eligible):
        d,ok=self.interpolate(x,mode,ids)
        eligible=np.asarray(eligible,bool)
        if eligible.sum()<2:return None
        # Every compared eligible candidate must have evidence for a given
        # room, so unsupported actions are not unfairly penalized or favored.
        trust=(self.eval_n[:,ids]>=self.EVAL_MIN)&(self.err_local[:,ids]<self.err_native[:,ids])
        trusted=(mode>=0)&trust[np.clip(mode,0,1),np.arange(len(ids))[None,:]]
        common=np.all((trusted & ok)[eligible],axis=0)
        if not common.any():return None
        # The local prediction is allowed only after it has beaten uncorrected
        # physics on its own completed forecasts (not fitted training error).
        d[:,~common]=0.
        d[~eligible]=0.
        if not np.isfinite(d).all() or not np.any(d):return None
        return d


def _v81_context(actor,current,idle,outside,sl):
    r=actor.response
    count=np.full(len(current), actor.ctx_people/max(1,actor.total_zones))
    p=getattr(actor,'_v72_prediction',None)
    if isinstance(p,dict) and p.get('supported',False):
        q=p.get('expected_count_action',p.get('count_action'))
        if q is not None and np.shape(q)==(actor.total_zones,) and np.isfinite(q).all():
            count=np.asarray(q,dtype=float)[sl]
    return np.stack((current,np.broadcast_to(outside,np.shape(current))-current,
                     idle-current,r.last_delta[sl],count,r.gain[sl],r.memory[sl]),axis=-1)

def _v81_features(context,air,intercept,current):
    c=np.broadcast_to(context,air.shape+(context.shape[-1],))
    return np.concatenate((c,air[...,None],(intercept-air*current)[...,None]),axis=-1)

def _v81_rank_delta(actor,current,idle,outside,sl,returning,run,sat,recirc,air,valve,cost,forecast_risk):
    db=getattr(actor,'_v81_experience',None)
    if (not globals().get('V81_EXPERIENCE_ENABLED',True) or not globals().get('V81_EXPERIENCE_CONTROL',True) or db is None or
            not actor.ctx_now or actor.ctx_empty or actor.ctx_eod_off or actor.holiday_mode or
            forecast_risk or getattr(actor,'_v73_planner_blocked',True) or
            getattr(actor,'_dayrx_failed',False) or not np.any(np.isfinite(cost))):
        return None
    if not np.any(db.eval_n[:,sl]>=db.EVAL_MIN):return None
    eligible=np.isfinite(cost)
    # Do not compare heating/mixed alternatives with a dry-only learned model.
    if np.any(valve[eligible]>1e-8) or np.any(air[~run]!=0.):return None
    supply=np.minimum(sat,recirc*returning+(1.-recirc)*outside)
    intercept=air*supply[:,None]
    net=intercept-air*current
    if np.any(net[eligible]>1e-8):return None
    mode=np.where(air>0.,1,0)
    x=_v81_features(_v81_context(actor,current,idle,outside,sl),air,intercept,current)
    return db.rank_delta(x,mode,np.arange(sl.start,sl.stop),eligible)


def _v81_public_frame(actor,b,obs):
    if not getattr(b,'_v73_complete_mapping',False):return None
    hod,dow=actor._decode_time(b,obs)
    if dow not in range(7) or not np.isfinite(hod) or abs(hod*12-round(hod*12))>1.e-3:return None
    zones=[z for u in b.ahus for z in u['zones']]
    temperature=np.array([b._value(obs,z['temperature'])*b.zone_std+b.zone_mean for z in zones])
    people=b._value(obs,b.fields.get('num_occupants'))
    now=b._value(obs,b.fields.get('comfort_mode_now'))
    if (not np.isfinite(temperature).all() or np.any((temperature<240)|(temperature>340)) or
            not np.isfinite(people) or people<0 or not np.isfinite(now)):
        return None
    return (int(dow)*288+round(hod*12)%288,temperature,float(people),bool(now>=.5))


def _v81_record(db,actor,b,frame,action,obs):
    key,measured,people,now=frame
    r=actor.response
    if (r is None or not getattr(actor,'_v72_called',False) or actor._v72_call_tick!=key or
            r.last.shape!=measured.shape or not np.allclose(r.last,measured,rtol=0,atol=1.e-6)):
        return
    q=r._v72_predict_contract
    cur=np.asarray(q['cur']);idle=np.asarray(q['idle'])
    air=np.asarray(r.pending[1]);intercept=np.asarray(r.pending[0])
    c=np.asarray(action['continuous_action'],np.float32);d=np.asarray(action['discrete_action'],np.int32)
    if not (all(np.isfinite(v).all() and v.shape==measured.shape for v in (cur,idle,air,intercept,r.gain))
            and np.isfinite(c).all() and np.all(abs(c)<=1) and np.all((d==0)|(d==1))):return
    ctx=np.empty((db.n,7));mode=np.full(db.n,-1,np.int8)
    for i,u in enumerate(b.ahus):
        sl=actor.slices[id(u)]
        outside=actor.ctx_outdoor[i]
        ctx[sl]=_v81_context(actor,cur[sl],idle[sl],outside,sl)
        # Match the final quantized command, never the speculative V71 action.
        pk=math.sqrt(max(0.,5.*(1.+float(c[u['pressure']]))))
        damper=np.array([(1.+float(c[z['damper']]))*.5 for z in u['zones']])
        flow=actor.AIR*pk*damper if d[u['run']] else np.zeros(len(damper))
        # If hardware/projection does not agree with the native model, retain
        # the record but exclude its residual from dry/off training.
        if not np.allclose(flow,air[sl],rtol=2e-6,atol=2e-6):continue
        no_heat=(not d[b.water_run]) or all(c[z['valve']]<=-1.+1e-7 for z in u['zones'])
        limits=actor._running_limits()
        cap=min(.70,limits.max_recirc if limits is not None else .70)
        recirc=min(cap,(1.+float(c[u['recirc']]))*.5)
        sat=295.+10.*float(c[u['supply']])
        supply=min(sat,recirc*float(actor.areas[id(u)]@cur[sl])+(1.-recirc)*outside)
        dry_intercept=flow*supply
        if no_heat and np.allclose(intercept[sl],dry_intercept,rtol=2e-6,atol=2e-6) and np.all(intercept[sl]-air[sl]*cur[sl]<=1e-7):
            mode[sl]=np.where(air[sl]>0.,1,0)
    x=_v81_features(ctx,air,intercept,cur)
    pred=(idle+r.gain*intercept)/(1.+r.gain*air)
    db.enqueue(key,x,pred,mode,measured,c,d,people,now,obs)


class TransferPolicy(TransferPolicy):
    """Own the building knowledge base outside tank transaction snapshots."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v81_experience=None

    def get_action(self,obs):
        if not globals().get('V81_EXPERIENCE_ENABLED',True):return super().get_action(obs)
        initial=self.actor;b=self.baseline;db=self.v81_experience;frame=None
        try:
            frame=_v81_public_frame(initial,b,obs)
            if frame is not None:
                if db is None:
                    db=self.v81_experience=V81Experience(len(frame[1]),b.n_continuous,b.n_discrete,nobs=len(obs))
                if len(frame[1])!=db.n:raise ValueError('mapping changed')
                db.observe(*frame)
            elif db is not None:db.break_sequence()
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError):
            if db is not None:db.break_sequence()
            frame=None
        initial._v81_experience=db if frame is not None else None
        try:
            action=super().get_action(obs)
        finally:
            self.actor._v81_experience=None
            initial._v81_experience=None
        if frame is not None:
            try:_v81_record(db,self.actor,b,frame,action,obs)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError):
                db.break_sequence()
        return action


"""Shared legal command projection for the adaptive service planner."""
import collections

V82_COUNTER=collections.Counter()




def _v82_quant_row(a,air_req,sat,r,low,lower,returning,outside,limits,cap,label,requested_damper=None,requested_pressure=None):
    if not np.isfinite(air_req).all() or np.any(air_req<0):return None
    dmin=limits.min_damper if limits else .10
    pmin=limits.min_peak if limits else 1.
    rmax=min(.7,limits.max_recirc if limits else .7)
    if pmin>1.6:return None
    sat=295.+10.*float(np.float32((np.clip(sat,285.,305.)-295.)/10.))
    r=min(rmax,(1.+float(np.float32(2.*np.clip(r,0,rmax)-1.)))*.5)
    p_req=max(pmin,float(np.max(air_req))/a.AIR)
    if requested_pressure is not None:p_req=max(p_req,float(requested_pressure))
    if p_req>1.6:return None
    p32=np.float32(.2*p_req*p_req-1.)
    p=math.sqrt(max(0.,5.*(1+float(p32))))
    if p<p_req:p32=np.nextafter(p32,np.float32(np.inf));p=math.sqrt(max(0.,5.*(1+float(p32))))
    d_req=np.maximum(dmin,air_req/(a.AIR*p))
    if requested_damper is not None:d_req=np.maximum(d_req,requested_damper)
    if np.any(d_req>1+1e-9):return None
    d32=(2.*np.minimum(1.,d_req)-1.).astype(np.float32);d=(d32.astype(float)+1.)*.5
    under=d<d_req
    d32[under]=np.nextafter(d32[under],np.float32(np.inf));d=(d32.astype(float)+1.)*.5
    air=a.AIR*p*d;S=min(sat,r*returning+(1-r)*outside)
    if p>1.6+1e-7 or np.any(d<dmin-1e-8) or np.any(d>1) or air.sum()>cap:return None
    # Preserve dry feasibility and water plant invariant.
    if np.any(lower-air*(S-low)>1e-8):return None
    return (sat,r,p,d,air,np.zeros_like(air),label)






"""Optional occupancy-weighted loss scorer for guarded dry candidates.

Exact temperature-deviation function, ratio-of-expected-count approximation;
native validity and additional protective fences retained independently.
"""



"""Analytical marginal-energy/expected-discomfort candidate generator.

Per-room air conductance a (kW/K), implicit temperature:
    T(a)=(F+g*a*S)/(1+g*a)
For an above-band room, mild expected regret (weight v=.6*w/5):
    marginal avoided regret = v*g*(F-S)/(1+g*a)^2
Energy+carbon slope w_elec*(fan coefficient+cooling coefficient).
Stationarity a*=(sqrt(v*g*(F-S)/slope)-1)/g, clipped to legal
airflow and to the comfort-boundary service. Candidate generation only:
original native hard feasibility, full horizon and safety still select.
"""


"""Common future-feedback policy in the score: optimize dry thermal service
while retaining economical previous SAT and solving the analytical marginal
flow at each forecast step. All first-action hard guards remain native.
This is a forecast policy, not a simulator or teacher replay.
"""


"""Research dry-cooling receding-horizon planner.
Purely causal public state, calibrated model optional. Native first-action
validity and operational safety stay independent. No simulator lookahead.
"""
V83_CONFIG={}
def _v83_cfg(k,default):return globals().get('V83_CONFIG',{}).get(k,default)
def _v83_soft_flow(F,g,S,lo,hi,w,sigma,price,amin,amax,*,risk=1.):
    """Solve roomwise marginal energy vs expected hot/cold discomfort.
    Uncertainty uses a logistic approximation to normal-CDF error.
    Strictly monotone for the cooling domain; bracketed vector bisection.
    """
    F,g,S,lo,hi,w,sigma,price,amin,amax=np.broadcast_arrays(F,g,S,lo,hi,w,sigma,price,amin,amax)
    a=np.where(F>S,amin,amax);b=np.where(F>S,amax,amin)
    l=np.minimum(a,b);u=np.maximum(a,b);sig=np.maximum(.003,sigma)
    for _ in range(10):
        ar=(l+u)*.5
        T=(F+g*ar*S)/(1.+g*ar)
        p_hot=1./(1.+np.exp(np.clip(-1.7*(T-hi)/sig,-40.,40.)))
        p_cold=1./(1.+np.exp(np.clip(-1.7*(lo-T)/sig,-40.,40.)))
        deriv=price-risk*(.6/5.)*w*g*np.maximum(F-S,0.)*(p_hot-p_cold)/(1.+g*ar)**2
        # Derivative increases as airflow increases (except thermally
        # nonsensical case, for which minimum airflow is cost-minimal).
        l=np.where(deriv<0.,ar,l);u=np.where(deriv<0.,u,ar)
    return np.where(F>S,np.clip((l+u)*.5,amin,amax),amin)

def _v83_occ_weights(a,sl,horizon,active):
    n=a.total_zones
    p=getattr(a,'_v72_prediction',None)
    base=np.ones(n,float)
    if isinstance(p,dict) and p.get('supported'):
        v=np.asarray(p.get('expected_count_action'),float)
        if v.shape==(n,) and np.isfinite(v).all() and (v>=0).all() and v.sum()>1.e-6:base=v
    count=getattr(a,'_v83_count_forecast',None)
    if count is not None and np.shape(count)==(n,) and np.isfinite(count).all() and np.all(count>=0.) and count.sum()>1.e-6:
        alpha=float(_v83_cfg('count_blend',.75));base=(1-alpha)*base+alpha*count
    # Positive normalized expected-count mass, not hard vacancy declarations.
    mix=float(_v83_cfg('uniform_blend',.05))
    base=(1-mix)*base/max(base.sum(),1.e-9)+mix/n
    target=base
    if isinstance(p,dict):
        cp=p.get('count_prediction')
        if isinstance(cp,dict) and cp.get('supported'):
            fp=cp.get('future_60min')
            if isinstance(fp,dict) and fp.get('supported'):
                q=np.asarray(fp.get('distribution'),float)
                if q.ndim==2 and q.shape[0]==n and np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(1),1.,atol=2.e-6):
                    mu=q@np.arange(q.shape[1])
                    if mu.sum()>1.e-6:
                        target=(1-mix)*mu/mu.sum()+mix/n
    # During preopening use one-hour prediction without claiming immediate
    # room occupancy. The metadata and native timing gate set scored periods.
    if not a.ctx_now:base=target
    result=[]
    for h in range(horizon):
        z=min(1.,h/12.)
        w=(1-z)*base+z*target
        result.append(w[sl])
    return np.asarray(result)

def _v83_cost(T,air,S,R,P,ret,out,lo,hi,w,price,sigma,fan_coef,cop):
    # Expected official continuous discomfort using deterministic quadrature
    # of symmetric uncertainty, plus physical electricity/carbon rate.
    err=np.maximum(0.,np.maximum(lo-(T-1.25*sigma),(T-1.25*sigma)-hi))
    err2=np.maximum(0.,np.maximum(lo-T,T-hi))
    err3=np.maximum(0.,np.maximum(lo-(T+1.25*sigma),(T+1.25*sigma)-hi))
    def f(x):return np.where(x<=5.,x/5.,1.+((x-5.)/5.)**2)
    comfort=.6*np.sum(w*(.25*f(err)+.5*f(err2)+.25*f(err3)),axis=-1)
    mixed=R*ret+(1-R)*out
    power=air.sum(-1)*(fan_coef*P*P*(2-R)+np.maximum(0.,mixed-S)/cop)
    return price*power+comfort

def _v83_commands(a,F,g,X,out,lo,hi,w,sig,price,pmin,dmin,rmax,cap,prevsat=None,prevrec=None,full=False):
    """Generate vectorized minimum-service policies per hypothetical state."""
    F=np.asarray(F,float);g=np.broadcast_to(g,F.shape);X=np.asarray(X,float);n,R=F.shape
    ret=X@a._v83_area
    fan_coef=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    rs=[np.full(n,rmax)]
    if full or np.any(out<ret):
        rs.append(np.zeros(n))
    if full and prevrec is not None:rs.append(np.clip(prevrec,0,rmax))
    q=np.maximum(0.,(F-hi)/g)
    best=[]
    for rc in rs:
        mixed=rc*ret+(1.-rc)*out
        Sfull=hi-q/np.maximum(a.AIR*pmin,1e-8)
        warm=np.where(q>0.,Sfull,np.inf).min(axis=1)
        # Exact minimum-flow breakpoint of every room; common SAT.
        # Include physically-derived warm supply settings, fixed legal ends,
        # previous SAT and interpolated feasible settings.
        sgrid=[np.full(n,285.),np.clip(warm,285.,305.),np.clip(mixed,285.,305.)]
        if full:
            sgrid.extend([np.clip(.5*(285.+warm),285.,305.),np.clip(.5*(warm+mixed),285.,305.)])
        if prevsat is not None:sgrid.append(np.clip(prevsat,285.,305.))
        for sat in sgrid:
            S=np.minimum(sat,mixed)
            # pressure required to achieve bandwidth, not a fixed building rule
            need=np.maximum(0.,F-hi)/(g*np.maximum(hi-S[:,None],.1))
            p_required=np.clip(np.max(need,axis=1)/a.AIR,pmin,1.6)
            for pp in ([np.full(n,pmin),p_required] if full else [np.full(n,pmin)]):
                amin=a.AIR*pp[:,None]*dmin;amax=a.AIR*pp[:,None]
                slope=price*(fan_coef*pp**2*(2-rc)+np.maximum(0.,mixed-sat)/a.COOL_COP)
                ar=_v83_soft_flow(F,g,S[:,None],lo,hi,w,sig,slope[:,None],amin,amax,risk=float(_v83_cfg('risk',1.)))
                # Shared cap; maintain legal floor and redistribute excess.
                floor=np.broadcast_to(amin,ar.shape);extra=ar-floor
                alpha=np.clip((cap-floor.sum(1))/np.maximum(extra.sum(1),1e-10),0.,1.)
                ar=floor+alpha[:,None]*extra
                T=(F+g*ar*S[:,None])/(1+g*ar)
                cost=_v83_cost(T,ar,sat,rc,pp,ret,out,lo,hi,w,price,sig,fan_coef,a.COOL_COP)
                # Cold safety: no reheat from dry policy.
                ok=(floor.sum(1)<=cap)&np.all(T>=lo-.05,axis=1)&np.isfinite(cost)
                best.append((np.where(ok,cost,np.inf),sat,rc,pp,ar,T))
    off=np.zeros_like(F)
    cost0=_v83_cost(F,off,np.full(n,305.),np.full(n,rmax),np.full(n,pmin),ret,out,lo,hi,w,price,sig,fan_coef,a.COOL_COP)
    best.append((cost0,np.full(n,305.),np.full(n,rmax),np.full(n,pmin),off,F.copy()))
    return best

def _v83_future_policy(a,F,g,X,out,lo,hi,w,sig,price,pmin,dmin,rmax,cap,prevsat,prevrec):
    rows=_v83_commands(a,F,g,X,out,lo,hi,w,sig,price,pmin,dmin,rmax,cap,prevsat,prevrec,False)
    j=np.argmin(np.stack([r[0]for r in rows]),axis=0);k=np.arange(len(X))
    selected=[np.stack([r[i]for r in rows])[j,k] for i in range(1,6)]
    return selected

def _v83_plan(a,unit,outside,returning,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run,sat,recirc,peak,dampers,air,valve,labels,costs,best,forecast_risk):
    cfg=globals().get('V83_CONFIG',{})
    if not cfg.get('enabled',False):return None
    if forecast_risk or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or a.holiday_mode or a.ctx_eod_off or a.ctx_empty or not (a.ctx_now or a.ctx_soon):return None
    if not run[best] or np.any(valve[best]>1e-8) or np.any(demand>1.e-8):return None
    if not all(np.isfinite(v).all()for v in (current,idle,gain,mem,low,high,safe_margin)) or np.any(gain<=0.):return None
    if not a.ctx_now and not cfg.get('opening',False):return None
    if a.ctx_now and np.any(current<real_low-.2):return None
    R=len(current);sl=a.slices[id(unit)]
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(unit),emergency=False)
    cap=cv*a.AIR_RHO_CP
    a._v83_area=np.asarray(a.areas[id(unit)],float)
    H=int(cfg.get('horizon',12));H=min(18,max(4,H))
    # Schedule and tariffs remain the existing native public timing rules.
    we,wg,occ,te,tg,ts=a._step_weights(H,a.ctx_now,a.ctx_soon)
    # Native _step_weights returns horizon+1 rows.
    weights=_v83_occ_weights(a,sl,H,~vacant)
    sig=np.clip(a.response.sigma[sl],.003,.25)*float(cfg.get('sigma_mult',1.))
    if cfg.get('rom',False):
        db=getattr(a,'_v81_experience',None)
        rom=getattr(db,'rom',None)
        if rom is not None:
            ff=rom.forecast(sl,outside,a.ctx_people/max(1,a.total_zones))
            if ff is not None:
                x1,f1,g1,m1,e1,trust=ff
                blend=.75*trust.astype(float)
                current=(1-blend)*current+blend*x1;idle=(1-blend)*idle+blend*f1
                gain=(1-blend)*gain+blend*g1;mem=(1-blend)*mem+blend*m1
                sig=np.where(trust,np.maximum(.004,e1),sig)
                V82_COUNTER['v83_rom_supported']+=int(trust.sum())
    # Occupancy never changes native legal vacancy permissions. Scoring uses
    # actual comfort thresholds and soft expected count.
    L=np.full(R,real_low);U=np.full(R,real_high)
    # At already-admitted native-vacant rooms, safety fence is widened only
    # by the existing native policy. Objective still reflects comfort risk.
    F=idle[None];g=gain[None];X=current[None]
    ww=weights[0][None] if occ[0] else np.zeros((1,R))
    # Before opening the first stage can be unoccupied; use an arrival-deadline
    # target rather than immediate comfort to generate alternatives.
    if not a.ctx_now:
        if np.any(idle<real_low):return None
        goal=np.maximum(U,np.minimum(idle,high))
        F0=F;ww=weights[min(H-1,max(0,int(np.argmax(occ))))][None]
    else:goal=U
    raw=_v83_commands(a,F,g,X,outside,L,goal,ww,sig,we[0],pmin,dmin,rmax,cap,np.array([sat[best]]),np.array([recirc[best]]),True)
    # Include native current-best, legal other dry candidates, and fresh
    # room-first continuous actions. Native first-step guard remains exact.
    menu=[];seen=set()
    def add(on,S,r,p,d,ar,label):
        k=(bool(on),round(float(S),5),round(float(r),5),round(float(p),5),tuple(np.round(ar,5)))
        if k not in seen:
            seen.add(k);menu.append((bool(on),float(S),float(r),float(p),np.asarray(d,float),np.asarray(ar,float),str(label)))
    add(run[best],sat[best],recirc[best],peak[best],dampers[best],air[best],labels[best])
    for i in np.argsort(costs)[:int(cfg.get('native_menu',7))]:
        if i==best or not np.isfinite(costs[i]) or np.any(valve[i]>1e-8):continue
        S=min(sat[i],recirc[i]*returning+(1-recirc[i])*outside)
        if np.any(air[i]*(S-current)>1e-7):continue
        add(run[i],sat[i],recirc[i],peak[i],dampers[i],air[i],labels[i])
    # Choose low-cost raw candidates with diversity, including off if feasible.
    raw=sorted(raw,key=lambda v:float(v[0][0]))
    for _,S,r,p,ar,_ in raw[:int(cfg.get('new_menu',8))]+[raw[-1]]:
        if np.all(ar==0):
            add(False,305.,rmax,pmin,np.full(R,dmin),np.zeros(R),'v83_off');continue
        q=_v82_quant_row(a,ar[0],S[0],r[0],low,lower,returning,outside,lim,cap,'v83_soft',requested_pressure=p[0])
        if q is not None:
            ss,rr,pp,dd,aa,vv,ll=q;add(True,ss,rr,pp,dd,aa,ll)
    if len(menu)<2:return None
    ons=np.array([v[0]for v in menu]);ss=np.array([v[1]for v in menu]);rr=np.array([v[2]for v in menu]);pp=np.array([v[3]for v in menu]);ar=np.stack([v[5]for v in menu])
    n=len(menu);vv=np.zeros_like(ar)
    # Native validation: use ORIGINAL native state and original bound/demand
    # for the exact first candidate. In a ROM mode these are passed separately.
    ncurrent,nidle,ngain,nmem=a._v83_native_state
    nf=np.repeat(nidle[None],n,axis=0);nc=np.repeat(ncurrent[None],n,axis=0)
    # Reproduce native worst-corner first-step safety relative to baseline
    # selected action (not evaluate future speculative rows with new policy).
    ret0=float(a._v83_area@ncurrent);S0=np.minimum(ss[:,None],rr[:,None]*(ret0+np.array([-.25,.25]))+(1-rr[:,None])*outside)
    t0=(nf[:,None,:]+np.array([-.02,.02])[None,:,None]+ngain*ar[:,None,:]*S0[:,:,None])/(1+ngain*ar[:,None,:])
    # No newly introduced cold excursion; no worse than original bounded
    # worst-room native first-step allowance. Existing native admitted
    # vacancy alone permits expanded thermal fence.
    widen=a.vacant_widen_k if a.tail_safe else 4.
    slo=np.where(vacant,real_low-widen,real_low);shi=np.where(vacant,real_high+widen,real_high)
    dev=np.maximum(0.,np.maximum(slo-t0,t0-shi))
    maxdev=dev.max(axis=(1,2))
    allow=a.max_step0_dev*float(np.clip((1.-maxdev[0])/.75,0.,1.))
    feasible=(ar.sum(1)<=cap+1e-8)&(maxdev<=maxdev[0]+allow+1e-9)&np.all(t0>=np.minimum(t0[0:1],slo)-1e-8,axis=(1,2))
    # Native preopening has a forecast deadline; never let occupied-only
    # relaxation change it. Extra conservative for new cold-start paths.
    if not a.ctx_now:
        feasible &= (ons==bool(ons[0]))
    feasible[0]=True
    # Predict all first actions jointly. Future feedback is a shared room-first
    # controller; no fixed teacher commands. Track actual dynamic temperature.
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);X=np.broadcast_to(current,(n,R)).copy();F=np.broadcast_to(idle,(n,R)).copy()
    total=np.zeros(n);temp=None
    for h in range(H):
        ret=X@a._v83_area
        w=weights[h][None] if occ[h] else np.zeros((1,R))
        if h>0:
            # At vacant periods the controller may coast naturally unless the
            # arrival deadline is within this horizon. No energy during closed tail.
            if not occ[h] and not np.any(occ[h:]):
                break
            if not occ[h]:
                # Schedule-guided preparation via remaining intervals; no
                # all-room hard comfort constraint before first scored step.
                rem=max(1,int(np.argmax(occ[h:]))+1)
                hi=np.maximum(U,F-(np.maximum(0.,F-U))/rem)
                wr=weights[min(H-1,h+rem)][None]
            else:hi=U;wr=w
            ss,rr,pp,ar,temp=_v83_future_policy(a,F,gain,X,outside,L,hi,wr,sig,we[h],pmin,dmin,rmax,cap,ss,rr)
        mix=rr*ret+(1-rr)*outside;S=np.minimum(ss,mix)
        T=(F+gain*ar*S[:,None])/(1+gain*ar)
        loss=_v83_cost(T,ar,ss,rr,pp,ret,outside,L,U,w,we[h],sig,fan,a.COOL_COP)
        total+=loss
        # Native model predicts thermal memory from first step; geometric
        # wall coupling is included when available, same across candidates.
        nextF=F+mem*(T-X)
        if a.response.geometry_control and a.response.wall_forecast is not None and a.response.prev_current is not None:
            try:nextF+=a.response.walls.drift(T,outside,sl,a.response.prev_current)
            except (ValueError,TypeError,AttributeError):pass
        X,F=T,nextF
    # Terminal value of residual thermal service: avoid artificially trading
    # all savings for next callback's recovery, calibrated by physical gain.
    if ts>0 and occ[min(H,len(occ)-1)]:
        d=(X-X[0])/gain
        # Positive remaining hot state costs at least its thermodynamic
        # service; don't reward extra cold unless current load is increasing.
        term=float(cfg.get('terminal',1.))*te/a.COOL_COP
        total += term*np.sum(np.where(F-X>.005,d,np.maximum(0.,d)),axis=1)
    total=np.where(feasible,total,np.inf)
    idx=int(np.argmin(total))
    V82_COUNTER['v83_comparisons']+=1;V82_COUNTER['v83_candidates']+=n;V82_COUNTER['v83_feasible']+=int(feasible.sum())
    if idx==0 or not math.isfinite(total[idx]) or total[idx]>=total[0]-max(1e-8,abs(total[0])*float(cfg.get('gain_frac',.002))):return None
    on,S,r,p,d,ar,label=menu[idx]
    V82_COUNTER['v83_selected_'+label]+=1;V82_COUNTER['v83_predicted_gain']+=float(total[0]-total[idx])
    return (on,S,r,p,d,ar,np.zeros(R),'v83_'+label)


# Count model history advances once using the SELECTED actor's public frame.
from _g8v81_adaptive_hybrid_context import HybridContext
class CountContext(HybridContext):
    def __init__(self,n,rn,gn,model_path):
        super().__init__(n,rn,gn,model_path,globals().get("V84_HEAT_MODEL"),lambda:globals().get("V83_CONFIG",{}),globals().get("V84_ROM_MODEL"))

V83_COUNT_CONTEXT=None
V83_COUNT_MODEL=None
_V83_FEATURES=features_from_actor
def features_from_actor(actor,baseline,observation,now,soon,people,prediction,previous_count,action_history,mapping=None):
    X,G=_V83_FEATURES(actor,baseline,observation,now,soon,people,prediction,previous_count,action_history,mapping)
    ctx=globals().get('V83_COUNT_CONTEXT')
    if ctx is not None:ctx.capture(actor,X,G)
    return X,G
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        result=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        self._v83_count_forecast=None;self._v83_pocc=None;self._v83_horizons=None;self._v83_count_future=None;self._v83_pocc_future=None
        ctx=globals().get('V83_COUNT_CONTEXT')
        if ctx is not None:
            try:
                payload=ctx.prepare(self)
                if payload is not None:
                    self._v83_count_forecast=payload[3];self._v83_pocc=payload[4]
                    self._v83_horizons=payload[5];self._v83_count_future=payload[6];self._v83_pocc_future=payload[7]
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_count_prepare_error']+=1
        if globals().get('V83_CONFIG',{}).get('admit',False):
            try:result=_v83_vacancy_band(self,baseline,now,soon,people,*result,current,idle)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_admit_error']+=1
        return result
class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        model=globals().get('V83_COUNT_MODEL')
        self.v83_count=CountContext(sum(len(u['zones']) for u in self.baseline.ahus),ROOM_FEATURES,GLOBAL_FEATURES,model) if model else None
    def get_action(self,obs):
        global V83_COUNT_CONTEXT
        ctx=self.v83_count
        if ctx is not None:
            try:ctx.begin(_v81_public_frame(self.actor,self.baseline,obs))
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):ctx.reset();V82_COUNTER['v83_count_begin_error']+=1
        V83_COUNT_CONTEXT=ctx
        try:action=super().get_action(obs)
        finally:V83_COUNT_CONTEXT=None
        if ctx is not None:
            try:
                if ctx.commit(self.actor) is not None:V82_COUNTER['v83_count_frames']+=1
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):ctx.reset();V82_COUNTER['v83_count_commit_error']+=1
        return action


"""Research bounded room service substitution using calibrated occupancy.
No hard admission of new vacancies or heating changes. Native emergency and
equipment gates stay; optional relaxed first-step guard is explicitly an
experimental bounded-recovery alternative, not a production safety claim.
"""
def _v83_release(a,unit,outside,returning,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run,sat,recirc,peak,dampers,air,valve,labels,costs,best,forecast_risk):
    cfg=globals().get('V83_CONFIG',{})
    if not cfg.get('release',False) or forecast_risk or not a.ctx_now or a.ctx_empty or a.ctx_eod_off or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a.baseline,'_v73_complete_mapping',False):return None
    if not run[best] or np.any(valve[best]>1e-8) or np.any(demand>1.e-8):return None
    sl=a.slices[id(unit)]
    p=np.asarray(getattr(a,'_v83_pocc',None),float)
    count=np.asarray(getattr(a,'_v83_count_forecast',None),float)
    if p.shape!=(a.total_zones,) or count.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(count).all() or count.sum()<=0:return None
    w=count[sl]/count.sum();prob=p[sl]
    # Score model-based risk, with bounded conservative recovery. No explicit
    # room type or building identifier, no fixed closing hour.
    limit=float(cfg.get('pocc_max',.10))
    eligible=(prob<=limit)&(current>=real_low+.1)&(idle>=real_low)
    confirmed=np.full(len(prob),False)
    if cfg.get('flow_confidence',False):
        gg=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);hp=np.asarray(getattr(a,'_r3_heat_prob',None),float)
        if gg.shape==(a.total_zones,) and cc.shape==gg.shape and hp.shape==gg.shape and getattr(a,'_r3_phase',None)=='close':
            confirmed=(cc[sl]==0)&(gg[sl]>=float(cfg.get('flow_gap_min',8.)))&(hp[sl]<float(cfg.get('flow_heat_max',.4)))
        eligible &= confirmed | (prob<=float(cfg.get('flow_unconfirmed_p',.025)))
        V82_COUNTER['r3_confirmed_vacancy']+=int(confirmed.sum())
    if not np.any(eligible):return None
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(unit),emergency=False)
    cap=cv*a.AIR_RHO_CP
    n=len(current);a0=air[best].copy();s0=sat[best];r0=recirc[best];p0=peak[best]
    minflow=a.AIR*p0*dmin
    eligible &= a0>minflow+1.e-5
    if not eligible.any():return None
    S=min(s0,r0*returning+(1-r0)*outside)
    if np.any(S>current):return None
    nativeT=(idle+gain*a0*S)/(1.+gain*a0)
    # Derive available temperature recovery from the actual AHU legal cap,
    # use a conservative equal share so every released room can recover
    # together. No assumption of specific room count per AHU.
    recovery_air=min(a.AIR*1.6,cap/n)
    cold=min(285.,rmax*returning+(1-rmax)*outside)
    recovered=(idle+gain*recovery_air*cold)/(1.+gain*recovery_air)
    ability=np.maximum(0.,real_high-recovered)
    # Allow bounded excursion only in low predicted occupancy rooms, with
    # one-interval legal recovery reserve; other rooms keep native service.
    hard=float(cfg.get('max_relax_K',.4))
    slack=np.minimum(hard,.65*ability)*(1-prob)
    if cfg.get('flow_confidence',False):
        slack=np.where(confirmed,slack,np.minimum(slack,float(cfg.get('flow_unconfirmed_K',.08))))
    if not cfg.get('relaxed',False):slack[:]=0.
    target=np.maximum(nativeT,real_high+slack-safe_margin)
    # Native forecast uncertainty; never increase cold violation, bound hot
    # at selected room's recoverable target even under hotter drift.
    sig=np.clip(a.response.sigma[sl],.003,.25)
    hotF=idle+np.maximum(.02,sig)
    hotS=min(s0,r0*(returning+.25)+(1-r0)*outside)
    req=np.maximum(0.,(hotF-target)/(gain*np.maximum(target-hotS,.1)))
    ar=np.where(eligible,np.maximum(minflow,np.minimum(a0,req)),a0)
    if not np.any(ar<a0-1e-6):return None
    we,wg,occ,te,tg,ts=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon)
    ew=float(we[0]);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    def energy(S,r,p,flow):return ew*flow.sum()*(fan*p*p*(2-r)+max(0.,r*returning+(1-r)*outside-S)/a.COOL_COP)
    e0=energy(s0,r0,p0,a0)
    # Reoptimize supply/pressure jointly while preserving thermal service
    # of non-released rooms. Reconstruct heat extraction, then compute minimum
    # airflow at another legal SAT; pressure follows bottleneck room.
    desired=(idle+gain*ar*S)/(1.+gain*ar)
    q=np.maximum(0.,(idle-desired)/gain)
    menu=[]
    for r in sorted(set([float(r0),float(rmax)])):
        mix=r*returning+(1-r)*outside
        bound=desired-q/(a.AIR*pmin)
        warm=min(mix,float(np.min(np.where(q>0,bound,np.inf))))
        for s in np.unique(np.clip([s0,285.,warm,mix],285.,305.)):
            su=min(s,mix)
            if np.any((q>0)&(desired<=su)):continue
            needed=q/np.maximum(desired-su,.1)
            row=_v82_quant_row(a,needed,float(s),r,low,lower,returning,outside,lim,cap,'v83_release')
            if row is None:continue
            ss,rr,pp,dd,aa,vv,ll=row
            ssphys=min(ss,rr*returning+(1-rr)*outside)
            tt=(idle+gain*aa*ssphys)/(1+gain*aa)
            # Guard original occupied rooms and original native cold-side.
            hi=np.where(vacant,high,real_high)
            nativehot=(hotF+gain*a0*hotS)/(1+gain*a0)
            hottemp=(hotF+gain*aa*min(ss,rr*(returning+.25)+(1-rr)*outside))/(1+gain*aa)
            if np.any(hottemp>np.where(eligible,np.maximum(nativehot,target+.02),np.maximum(nativehot,hi))+1e-7):continue
            coldtemp=(idle-np.maximum(.02,sig)+gain*aa*min(ss,rr*(returning-.25)+(1-rr)*outside))/(1+gain*aa)
            coldnative=(idle-np.maximum(.02,sig)+gain*a0*min(s0,r0*(returning-.25)+(1-r0)*outside))/(1+gain*a0)
            if np.any(coldtemp<np.minimum(coldnative,real_low)-1e-7):continue
            # Re-evaluate restoration of all affected rooms under the same
            # conservative legal airflow capacity for two steps.
            ff=idle+mem*(hottemp-current)
            back=(ff+gain*recovery_air*cold)/(1+gain*recovery_air)
            ff2=ff+mem*(back-hottemp)
            back2=(ff2+gain*recovery_air*cold)/(1+gain*recovery_air)
            if np.any(eligible & (back2>real_high-safe_margin+1e-7)):continue
            e=energy(ss,rr,pp,aa)
            discomfort=(.6/5.)*np.dot(w,np.maximum(0.,hottemp-real_high)-np.maximum(0.,nativehot-real_high))
            # Incremental retained heat cost discounted by probability of
            # reoccupancy during near future; use learned future distribution.
            prediction=getattr(a,'_v72_prediction',{})
            cp=prediction.get('count_prediction',{}) if isinstance(prediction,dict) else {}
            f=cp.get('future_60min',{}) if isinstance(cp,dict) else {}
            retprob=prob.copy()
            if isinstance(f,dict) and f.get('supported'):
                dis=np.asarray(f.get('distribution'),float)
                if dis.ndim==2 and dis.shape[0]==a.total_zones and np.isfinite(dis).all():retprob=np.maximum(prob,1-dis[sl,0])
            recovery=ew/a.COOL_COP*np.sum(np.maximum(0.,tt-nativeT)/gain*retprob)*float(cfg.get('recovery_weight',1.))
            # No action is committed merely because it predicts lower
            # energy; expected discomfort and future recovery also payable.
            score=e-e0+discomfort+recovery
            if math.isfinite(score):menu.append((score,ss,rr,pp,dd,aa,vv,ll))
    V82_COUNTER['v83_release_eligible']+=int(eligible.sum());V82_COUNTER['v83_release_menu']+=len(menu)
    if not menu:return None
    score,ss,rr,pp,dd,aa,vv,ll=min(menu,key=lambda r:r[0])
    if score>=-max(1e-8,e0*float(cfg.get('gain_frac',.002))):return None
    V82_COUNTER['v83_release_selected']+=1
    V82_COUNTER['v83_release_rooms']+=int(np.sum(aa<a0-1e-6))
    V82_COUNTER['v83_release_proxy_saving']-=float(score)
    return True,ss,rr,pp,dd,aa,vv,ll


"""Research adaptive room target permissions from externally calibrated
current + future occupancy and native physically recoverable room service.
Keep native heating/plant, schedule, emergency thresholds. Explicitly
experimental: does alter native vacancy admission for selected dry rooms.
"""
def _v83_vacancy_band(a,baseline,now,soon,people,low,high,current,idle):
    cfg=globals().get('V83_CONFIG',{})
    if not cfg.get('admit',False) or not now or a.ctx_empty or a.ctx_eod_off or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(baseline,'_v73_complete_mapping',False):return low,high
    R=len(current);p=getattr(a,'_v83_pocc',None);pf=getattr(a,'_v83_pocc_future',None);hs=getattr(a,'_v83_horizons',None)
    if np.shape(p)!=(R,) or not np.isfinite(p).all() or not np.isfinite(people) or people<=0:return low,high
    lo,hi=baseline.comfort
    if np.any(~np.isfinite(current)) or np.any(~np.isfinite(idle)):return low,high
    if cfg.get('require_future',False) and (pf is None or hs is None or len(hs)<2):return low,high
    rel=np.asarray(p,float).copy()
    if pf is not None and hs is not None and len(hs)>1:
        mask=np.asarray(hs)<=int(cfg.get('persistence_steps',4))
        rel=np.maximum(rel,np.max(pf[mask],axis=0))
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    widened=(low<lo-.5)&(high>hi+.5)
    L=np.asarray(low,float).copy();U=np.asarray(high,float).copy()
    extra=np.zeros(R);qual=np.zeros(R,bool)
    for i,u in enumerate(baseline.ahus):
        sl=a.slices.get(id(u))
        if sl is None:continue
        g=a.response.gain[sl];m=a.response.memory[sl];sig=np.clip(a.response.sigma[sl],.003,.25)
        o=a.ctx_outdoor[i];t=current[sl];f=idle[sl]
        # Never change a unit with any anticipated heating requirement.
        if o<lo or np.any(f<lo+.03) or np.any(t<lo+.03):continue
        C=a.MAX_FLOW_M3_S
        if a.adaptive_hvac and a.hvac_id is not None:C=a.hvac_id.get_ahu_max_flow(i,emergency=False)
        ar=min(a.AIR*1.6,C*a.AIR_RHO_CP/len(g))
        ret=float(a.areas[id(u)]@t);S=min(285.,rmax*ret+(1-rmax)*o)
        # Conservative inverse recovery: with equal simultaneous legal share,
        # recover a warmed room in two steps even under native uncertainty.
        upper=np.minimum(float(cfg.get('widen_K',1.25)),np.maximum(0.,g*ar*np.maximum(0.,hi-S)/(1+g*ar))*.8)
        x=np.maximum(t,hi+upper);ff=f+(x-t)+np.maximum(.02,sig)
        for _ in range(2):
            new=(ff+g*ar*S)/(1+g*ar);ff=ff+m*(new-x);x=new
        safe=(x<=hi-np.maximum(.02,sig))&(upper>.51)&np.isfinite(x)
        # New vacancy is limited to warm rooms with current and persistent
        # low calibrated occupancy risk, not identified by fixed room id/time.
        q=(rel[sl]<=float(cfg.get('pocc_max',.10)))&safe&(~widened[sl])&(t<=hi+upper)&(f<=hi+upper+.1)
        extra[sl]=upper;qual[sl]=q
    if not np.any(qual):return low,high
    # Positive observed building occupancy cannot justify releasing all rooms.
    if np.all(qual|widened):
        ids=np.flatnonzero(qual)
        if len(ids):qual[ids[np.argmax(p[ids])]]=False
    L[qual]=lo-extra[qual];U[qual]=hi+extra[qual]
    V82_COUNTER['v83_vacancy_rooms']+=int(qual.sum());V82_COUNTER['v83_vacancy_frames']+=1
    return L,U


from _g8v81_adaptive_rom_live import OnlineROM
class V83Experience(V81Experience):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.rom=None
    def break_sequence(self):
        if getattr(self,'rom',None) is not None:self.rom.reset()
        super().break_sequence()
    def observe(self,key,temperature,people,now):
        if self.last is not None and (key-self.last)%2016!=1:self.break_sequence()
        if globals().get('V83_CONFIG',{}).get('rom',False):
            p=self.pending.get(key)
            if p is not None:
                if self.rom is None:self.rom=OnlineROM(self.n,np.asarray(p['x'])[:,5])
                self.rom.observe(key,temperature,p,self.pending.get((key+1)%2016),now)
                V82_COUNTER['v83_rom_observations']+=1
                V82_COUNTER['v83_rom_trusted_sum']+=int(self.rom.model.trusted().sum())
        super().observe(key,temperature,people,now)
    def enqueue(self,key,x,pred,mode,measured,c,d,people,now,obs=None):
        if self.rom is not None:
            self.rom.enqueue(key,x,pred,mode)
        return super().enqueue(key,x,pred,mode,measured,c,d,people,now,obs)
V81Experience=V83Experience


"""Dry room service correction driven by independently prequential-qualified
thermal impulse prediction. Original native heating/emergency path stays."""
def _v83_rom_candidate(a,unit,outside,returning,current,idle,gain,mem,low,high,real_low,real_high,demand,lower,vacant,safe_margin,run,sat,recirc,peak,dampers,air,valve,labels,costs,best,forecast_risk):
    cfg=globals().get('V83_CONFIG',{})
    if not cfg.get('rom_candidate',False) or forecast_risk or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not (a.ctx_now or a.ctx_soon):return None
    if not run[best] or np.any(valve[best]>1.e-8) or np.any(demand>1.e-8):return None
    db=getattr(a,'_v81_experience',None);rom=getattr(db,'rom',None)
    if rom is None:return None
    sl=a.slices[id(unit)]
    p=rom.forecast(sl,outside,a.ctx_people/max(1,a.total_zones))
    if p is None:return None
    x,F,g,m,e,tr=p
    if not tr.any():return None
    # Use measured adaptive uncertainty to blend, not a fixed building gain.
    strength=np.where(tr,np.clip(1.-e/np.maximum(a.response.sigma[sl],.003),.2,.9),0.)
    strength=np.minimum(float(cfg.get('rom_blend',.9)),strength)
    F=(1-strength)*idle+strength*F;g=(1-strength)*gain+strength*g
    S=min(sat[best],recirc[best]*returning+(1-recirc[best])*outside);a0=air[best].copy()
    if np.any(S>current) or np.any(F<real_low):return None
    n=len(current);lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(unit),emergency=False)
    cap=cv*a.AIR_RHO_CP
    Tnative=(idle+gain*a0*S)/(1+gain*a0)
    T0=(F+g*a0*S)/(1+g*a0)
    # Match the native desired thermal service, using more accurate current
    # physical state. Optional marginal economic comfort cap for occupied.
    goal=Tnative.copy()
    if a.ctx_now and cfg.get('rom_edge',False):
        goal=np.where(vacant,Tnative,np.maximum(Tnative,real_high-np.maximum(.015,e)))
    # Don't allow a previously cold room to overheat. No heating correction.
    goal=np.maximum(real_low+.02,goal)
    q=np.maximum(0.,(F-goal)/g)
    we,wg,occ,te,tg,ts=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon)
    ew=float(we[0]);w=_v83_occ_weights(a,sl,a.horizon,~vacant)[0]
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    def ec(s,r,p,ar):return ew*ar.sum()*(fan*p*p*(2-r)+max(0.,r*returning+(1-r)*outside-s)/a.COOL_COP)
    e0=ec(sat[best],recirc[best],peak[best],a0)
    menu=[]
    rlist=[recirc[best]]
    if cfg.get('rom_grid',True):rlist.append(rmax)
    for r in sorted(set(rlist)):
        mix=r*returning+(1-r)*outside
        bound=goal-q/(a.AIR*pmin)
        warm=min(mix,float(np.min(np.where(q>0,bound,np.inf))))
        sgrid=[sat[best]]
        if cfg.get('rom_grid',True):sgrid.extend([285.,warm,mix])
        for s in np.unique(np.clip(sgrid,285.,305.)):
            su=min(s,mix)
            if np.any((q>0)&(goal<=su)):continue
            needed=q/np.maximum(goal-su,.1)
            # Untrusted rooms must receive equivalent native thermal service
            # when shared supply changes.
            native_q=np.maximum(0.,a0*(Tnative-S))
            needed=np.where(tr,needed,native_q/np.maximum(Tnative-su,.1))
            row=_v82_quant_row(a,needed,float(s),r,low,lower,returning,outside,lim,cap,'v83_rom')
            if row is None:continue
            ss,rr,pp,dd,aa,vv,ll=row
            actS=min(ss,rr*returning+(1-rr)*outside);T=(F+g*aa*actS)/(1+g*aa);nt=(idle+gain*aa*actS)/(1+gain*aa)
            # Native no-new severe deviation guard, allow only its bounded
            # first-step tolerance; current-risk bypass remains upstream.
            nd=np.maximum(0.,np.maximum(real_low-Tnative,Tnative-real_high))
            ddv=np.maximum(0.,np.maximum(real_low-nt,nt-real_high))
            allow=a.max_step0_dev*float(np.clip((1.-nd.max())/.75,0.,1.))
            if np.any((~vacant)&(ddv>nd+allow+1e-8)) or np.any(nt<np.minimum(real_low,Tnative)-1.e-7):continue
            energy=ec(ss,rr,pp,aa)
            if a.ctx_now:
                risk0=np.maximum(0.,T0+e-real_high);risk=np.maximum(0.,T+e-real_high)
                loss=energy-e0+.6/5.*np.dot(w,risk-risk0)
                # Penalize retained heat expected recovery, with marginal
                # thermal value, rather than treating one-step energy alone.
                loss+=float(cfg.get('rom_term',.5))*ew/a.COOL_COP*np.sum(np.maximum(0.,T-T0)/g)
            else:
                # Before opening, primarily match native readiness target;
                # improvement must fall within native robust envelope.
                err=np.maximum(0.,T-goal);err0=np.maximum(0.,T0-goal)
                loss=energy-e0+.6/5.*np.mean(err-err0)
            if math.isfinite(loss):menu.append((loss,ss,rr,pp,dd,aa,vv,ll))
    V82_COUNTER['v83_rom_candidate_menu']+=len(menu);V82_COUNTER['v83_rom_candidate_trust']+=int(tr.sum())
    if not menu:return None
    loss,ss,rr,pp,dd,aa,vv,ll=min(menu,key=lambda r:r[0])
    if loss>=-max(1e-8,e0*float(cfg.get('gain_frac',.002))):return None
    V82_COUNTER['v83_rom_candidate_selected']+=1
    return True,ss,rr,pp,dd,aa,vv,ll


"""Research opening trajectory planner: choose legal start time, duty pattern,
shared SAT and room service under a common deadline and uncertainty envelope.
No future observations, actual scores, or room identities. Dry warm-up only.
"""
def _v83_open_search(a,x0,F0,g,m,w,out,lo,hi,margin,deadline,elec,pmin,dmin,rmax,cap,base,relax=None,rom_error=None):
    R=len(x0);H=int(deadline);cfg=globals().get('V83_CONFIG',{})
    if H<1 or H>14:return None
    target=hi-margin+(np.zeros(R) if relax is None else relax)
    L=np.full(R,lo)+margin
    # Native two corners; online measured-error scale is optional. Do not
    # extrapolate beyond a reasonable first-step thermal uncertainty.
    unc=np.maximum(.02,np.minimum(.18,margin if rom_error is None else rom_error))
    X=np.stack([x0,x0]);F=np.stack([F0-unc,F0+unc])
    ret_c=min(float(w@x0),float(w@L))-.25
    xx=x0.copy();ff=F[1].copy();ret_h=float(w@x0)
    for _ in range(H):
        nx=ff;ff=ff+m*(nx-xx);xx=nx;ret_h=max(ret_h,float(w@xx))
    ret_h=max(ret_h,float(w@target))+.25
    # Candidate profiles are derived from remaining time: OFF until d,
    # uniform low service, ramp toward deadline, and intermittent pulses.
    # Pressure is shared; floor and capacity cannot be violated.
    pairs=[];times=np.arange(H)
    pvals=sorted(set([pmin,min(1.6,max(pmin,1.3)),1.6]))
    # Include the native supply, legal bounds, and a physically-derived warm
    # supply breakpoint. Recirculation can use cool ambient air when useful.
    native_on,native_s,native_r,native_p,native_a=base
    approx_req=np.maximum(0.,F0-target)/(g*np.maximum(1.,H*.6))
    warm=min(305.,float(np.min(np.where(approx_req>0,target-approx_req/(a.AIR*pmin),np.inf))))
    svals=np.unique(np.clip([285.,native_s,warm,min(305.,rmax*ret_h+(1-rmax)*out)],285.,305.))
    rvals=[rmax]
    if out<ret_h:rvals.append(0.)
    # First action from native, optimized tail with exactly same common family.
    for r in rvals:
      for s in svals:
       for p in pvals:
        for d in range(H):
         mask=times>=d
         patterns=[mask.astype(float)]
         if H-d>=3:
            patterns.append(np.where(mask,(times-d+1)/max(1,H-d),0.))
            patterns.append((mask&((H-1-times)%2==0)).astype(float))
         for z in patterns:
            pairs.append((s,r,p,z,False))
       if native_on and H>1:
        # Fixed native first action, remaining optimized on/off patterns.
        for p in pvals[:2]:
         for d in range(1,H):
          for z in [np.where(times>=d,1.,0.),np.where(times>=d,(times-d+1)/max(1,H-d),0.)]:
           pairs.append((s,r,p,z,True))
    # Add all-coast trajectory and explicit native-first+coast.
    pairs.append((305.,rmax,pmin,np.zeros(H),False))
    if native_on:pairs.append((305.,rmax,pmin,np.zeros(H),True))
    N=len(pairs)
    S=np.asarray([q[0]for q in pairs]);rc=np.asarray([q[1]for q in pairs]);P=np.asarray([q[2]for q in pairs]);pat=np.stack([q[3]for q in pairs])
    fixed=np.asarray([q[4]for q in pairs]);amin=a.AIR*P*dmin;amax=a.AIR*P
    supplies=np.stack([np.minimum(S,rc*ret_c+(1-rc)*out),np.minimum(S,rc*ret_h+(1-rc)*out)],axis=1)
    native_sup=np.minimum(native_s,native_r*np.array([ret_c,ret_h])+(1-native_r)*out)
    gg=g[None,None,:];mm=m[None,None,:]
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    def eval_amp(amp,collect=False):
        xx=np.broadcast_to(X[None],(N,2,R)).copy();ff=np.broadcast_to(F[None],(N,2,R)).copy()
        cost=np.zeros(N);valid=np.ones(N,bool);fir=None
        for h in range(H):
            flow=np.where(pat[:,h,None]>0,np.maximum(amin[:,None],amax[:,None]*amp*pat[:,h,None]),0.)
            s=S;rr=rc;pp=P;sup=supplies
            if h==0 and fixed.any():
                flow=np.where(fixed[:,None],native_a[None],flow)
                s=np.where(fixed,native_s,S);rr=np.where(fixed,native_r,rc);pp=np.where(fixed,native_p,P)
                sup=np.where(fixed[:,None],native_sup[None],supplies)
            if h==0:fir=flow.copy()
            valid&=flow.sum(1)<=cap+1e-8
            T=(ff+gg*flow[:,None,:]*sup[:,:,None])/(1+gg*flow[:,None,:])
            if collect:
                ret=xx[:,1,:]@w;mix=rr*ret+(1-rr)*out
                cost+=elec[h]*flow.sum(1)*(fan*pp**2*(2-rr)+np.maximum(0.,mix-s)/a.COOL_COP)
                valid &= np.all(T[:,0,:]>=L-1e-7,axis=1)
            ff=ff+mm*(T-xx);xx=T
        return xx,cost,valid,fir
    # Optimize amplitude independently per room for terminal hot target
    # under the same shared AHU profile. Then check shared flow cap, cold
    # path and quantization. No independent room pressure command.
    l=np.zeros((N,R));u=np.ones((N,R))
    for _ in range(12):
        md=(l+u)*.5
        T,_,_,_=eval_amp(md)
        h=T[:,1,:]>target
        l=np.where(h,md,l);u=np.where(h,u,md)
    T,c,valid,first=eval_amp(u,True)
    terminal_ok=np.all(T[:,1,:]<=target+1.e-5,axis=1)
    valid&=terminal_ok&np.isfinite(c)
    # Strictly compare common-deadline plans, including native first action.
    # If native action is OFF, every delay>0 is a matching reference.
    if native_on:reference=fixed
    else:reference=~fixed&np.all(first<=1.e-10,axis=1)
    good=valid&reference
    if not valid.any():return None
    i=int(np.argmin(np.where(valid,c,np.inf)))
    ref_cost=float(np.min(c[good]))if good.any()else np.inf
    if good.any() and c[i]>=ref_cost-max(1.e-8,ref_cost*float(cfg.get('open_gain',.002))):return None
    if not good.any() and not cfg.get('open_rescue',False):return None
    if fixed[i]:return None
    on=bool(np.any(first[i]>1.e-10));row=(on,float(S[i]),float(rc[i]),float(P[i]),first[i],float(c[i]),ref_cost)
    return row

def _v83_open_apply(a,unit,outside,current,idle,air,intercept,valves,continuous,discrete,sl):
    cfg=globals().get('V83_CONFIG',{})
    if not cfg.get('open_direct',False) or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a.baseline,'_v73_complete_mapping',False):return air,intercept,valves
    if np.any(valves>1e-10):return air,intercept,valves
    lo,hi=a.baseline.comfort
    if outside<lo or np.any(current<lo+.15) or np.any(idle<lo+.15):return air,intercept,valves
    if not all(np.isfinite(v).all()for v in (current,idle,air,intercept)):return air,intercept,valves
    r=a.response;g=r.gain[sl].copy();m=r.memory[sl].copy();sig=np.clip(r.sigma[sl],.003,.25)
    cur=current.copy();free=idle.copy()
    # Optional causal ROM supported from factual prior observations only.
    prior=getattr(a,'_v81_experience',None);rom=getattr(prior,'rom',None)
    romerr=None
    if rom is not None and cfg.get('open_rom',False):
        pred=rom.forecast(sl,outside,0.)
        if pred is not None:
            xx,ff,gg,mm,ee,trust=pred
            blend=np.where(trust,np.clip(1.-ee/np.maximum(sig,.003),.2,.9),0.)*float(cfg.get('open_rom_blend',1.))
            cur=(1-blend)*cur+blend*xx;free=(1-blend)*free+blend*ff;g=(1-blend)*g+blend*gg;m=(1-blend)*m+blend*mm
            romerr=np.where(trust,np.maximum(.015,ee),sig)
            V82_COUNTER['v83_open_rom_rooms']+=int(trust.sum())
    # Native physical safety and the building's observed first-arrival history.
    if any(a._emergency_risk(current,idle,np.ones(len(current),bool),lo,hi,False)):return air,intercept,valves
    if not np.isfinite(a.ctx_hod):return air,intercept,valves
    slot=int(round(a.ctx_hod*12));deadline=int(round(a.baseline.morning*12))
    h=getattr(a,'_v77_history',None)
    if h is not None:
        for day in h.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
    N=deadline-slot
    if not 1<=N<=12:return air,intercept,valves
    # Same native rebound envelope, protect against an earlier arrival.
    forecast=getattr(h,'forecast',None)
    bias=np.max(forecast[:,sl],axis=0) if forecast is not None else np.zeros(len(current))
    margin=np.clip(a.base_margin+a.sigma_mult*sig,.015,.095)+np.maximum(0.,bias)
    margin=np.minimum(.75,margin)
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(unit),emergency=False)
    cap=cv*a.AIR_RHO_CP;area=a.areas[id(unit)]
    on=bool(discrete[unit['run']]);s=295.+10.*float(continuous[unit['supply']]);r0=min(rmax,(1.+float(continuous[unit['recirc']]))*.5);p=math.sqrt(max(0.,5.*(1+float(continuous[unit['pressure']]))))if on else pmin
    if on and np.any(air>0):
        S=min(s,r0*float(area@current)+(1-r0)*outside)
        if np.any(S>current) or not np.allclose(intercept,air*S,rtol=2e-6,atol=2e-6):return air,intercept,valves
    relax=None
    if cfg.get('open_occupancy',False):
        probs=getattr(a,'_v83_pocc_future',None);hs=getattr(a,'_v83_horizons',None)
        if probs is not None and hs is not None and len(hs)>1:
            # At first controllable arrival + next two intervals, use predicted
            # room-readiness risk. The uncertain first-day model may not
            # entirely omit any room: cap relaxation by one-step recovery.
            k=np.searchsorted(hs,max(0,N-1));k=min(k,len(hs)-1);j=min(k+1,len(hs)-1)
            pr=np.maximum(probs[k,sl],probs[j,sl])
            relative=pr/max(.1,float(np.max(pr)))
            ar=min(a.AIR*1.6,cap/len(g))
            ability=np.maximum(0.,g*ar*np.maximum(0.,hi-285.)/(1+g*ar))
            relax=np.minimum(float(cfg.get('open_relax',.30)),.6*ability)*np.clip(1-relative,0.,1.)
    # Native first as reference; cost uses the actual public tariff window.
    slots=(slot+np.arange(1,N+1))%288;elec,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
    V82_COUNTER['v83_open_calls']+=1
    rule=_v83_open_search(a,cur,free,g,m,area,outside,lo,hi,margin,N,elec,pmin,dmin,rmax,cap,(on,s,r0,p,air),relax,romerr)
    if rule is None:return air,intercept,valves
    new_on,ss,rr,pp,req,cost,ref=rule
    if not new_on:
        if not on:return air,intercept,valves
        # Native saturation/short deadline may not be deferred without an
        # independently predicted feasible full robust recovery path.
        discrete[unit['run']]=0
        continuous[unit['supply']]=1.;continuous[unit['pressure']]=-1.;continuous[unit['recirc']]=1.
        for z in unit['zones']:continuous[z['damper']]=-1.
        V82_COUNTER['v83_open_off']+=1
        return np.zeros_like(air),np.zeros_like(air),np.zeros_like(valves)
    # Quantize physical command, recalculate actual airflow and verify cap.
    row=_v82_quant_row(a,req,ss,rr,np.full_like(g,lo),np.full_like(g,-1.e6),float(area@current),outside,lim,cap,'v83_open',requested_pressure=pp)
    if row is None:return air,intercept,valves
    ss,rr,pp,dd,aa,vv,_=row;S=min(ss,rr*float(area@current)+(1-rr)*outside)
    # Original model independent cold guard after quantization. Preserve
    # existing hard thermal warning path; no steam or pump changes.
    nextT=(idle-.02+r.gain[sl]*aa*min(ss,rr*(float(area@current)-.25)+(1-rr)*outside))/(1+r.gain[sl]*aa)
    if np.any(nextT<lo+.01):return air,intercept,valves
    discrete[unit['run']]=1;continuous[unit['pressure']]=np.clip(.2*pp**2-1,-1,1);continuous[unit['recirc']]=2*rr-1;continuous[unit['supply']]=(ss-295.)/10.
    for z,o in zip(unit['zones'],dd):continuous[z['damper']]=2*o-1
    V82_COUNTER['v83_open_run']+=1
    if math.isfinite(ref):V82_COUNTER['v83_open_proxy_gain']+=float(ref-cost)
    return aa,aa*S,np.zeros_like(valves)


from _g8v81_adaptive_opening_prior_runtime import OpeningPriorContext
V83_PRIOR_CONTEXT=None
V83_PRIOR_MODEL=None
_V83_PRIOR_FEATURES=features_from_actor
def features_from_actor(actor,baseline,observation,now,soon,people,prediction,previous_count,action_history,mapping=None):
    X,G=_V83_PRIOR_FEATURES(actor,baseline,observation,now,soon,people,prediction,previous_count,action_history,mapping)
    ctx=globals().get('V83_PRIOR_CONTEXT')
    if ctx is not None:ctx.capture(actor,X,G)
    return X,G
def _v83_apply_prior(a,b):
    cfg=globals().get('V83_CONFIG',{});a._v83_open_prior=None
    ctx=globals().get('V83_PRIOR_CONTEXT')
    if ctx is None or not cfg.get('prior',False) or a.holiday_mode or a.ctx_eod_off:return
    q=ctx.predict(a,b)
    if q is None:return
    a._v83_open_prior=q.copy()
    V82_COUNTER['v83_prior_frames']+=1
    if cfg.get('prior_v77',True):
        hist=a._v77_history
        positive=np.maximum(0.,q)*float(cfg.get('prior_blend',1.))
        # History from the actual building remains available. Prior gets
        # lower weight as multiple completed opening observations accumulate.
        if hist.forecast is not None:
            donors=len(hist.days[int(not a.ctx_weekday)])
            beta=1./(1.+donors)
            positive=(1-beta)*hist.forecast+beta*positive
        if np.any(positive>.005):
            hist.forecast=np.clip(positive,0.,.6);hist.pending=True
class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        path=globals().get('V83_PRIOR_MODEL')
        self.v83_prior=OpeningPriorContext(path,ROOM_FEATURES,GLOBAL_FEATURES)if path else None
    def get_action(self,obs):
        global V83_PRIOR_CONTEXT
        ctx=self.v83_prior
        if ctx is not None:ctx.begin()
        V83_PRIOR_CONTEXT=ctx
        try:return super().get_action(obs)
        finally:V83_PRIOR_CONTEXT=None


"""Dry signed rebound correction at final selected command. Compare
same native 3-step continuation and expected actual comfort cost.
Cross-building prior + live measured correction, not hidden occupancy.
"""
def _v83_signed_open(a,u,out,current,demand,lower,low,high,c,d,base,flush_only):
    cfg=globals().get('V83_CONFIG',{})
    bias=getattr(a,'_v83_open_prior',None)
    if not cfg.get('signed_open',False) or bias is None or flush_only or not d[u['run']] or np.any(base[2]>1.e-8) or np.any(demand>1.e-8) or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not (a.ctx_now or a.ctx_soon):return base
    sl=a.slices.get(id(u))
    if sl is None:return base
    lo,hi=a.baseline.comfort;r=a.response;g=r.gain[sl];m=r.memory[sl];f=low-g*lower;sig=np.clip(r.sigma[sl],.003,.25)
    vac=(low<lo-.5)&(high>hi+.5)
    if not np.any(~vac) or any(a._emergency_risk(current,f,~vac,lo,hi,a.ctx_now)):return base
    # Positive and negative systematic forecast errors learned independently.
    b=bias[:,sl]*float(cfg.get('signed_scale',1.))
    if np.max(abs(b))<.015:return base
    area=a.areas[id(u)];ret=float(area@current)
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    cap=cv*a.AIR_RHO_CP
    a0=base[0];s0=295+10*float(c[u['supply']]);r0=min(rmax,(1+float(c[u['recirc']]))*.5);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))
    mix=r0*ret+(1-r0)*out;S=min(s0,mix)
    if np.any(S>current) or not np.allclose(base[1],a0*S,rtol=2e-6,atol=2e-6):return base
    # Same continuation after first command, corrected at each horizon stage.
    def traj(first,s1=S):
        x=current.copy();free=f.copy();rows=[]
        for h in range(3):
            ar=first if h==0 else a0;ss=s1 if h==0 else S
            t=(free+g*ar*ss)/(1+g*ar);rows.append(t);free=free+m*(t-x);x=t
        return np.stack(rows)
    nt=traj(a0);corr=nt+b
    we,wg,occ,te,tg,ts=a._step_weights(3,a.ctx_now,a.ctx_soon)
    W=_v83_occ_weights(a,sl,3,~vac);W[:,vac]=0.
    # At first opening actual room count may still be zero from sampling lag;
    # normalize uncertain predictions toward uniform within the active rooms.
    if not a.ctx_now:W=np.where(vac[None],0.,np.maximum(W,.25/a.total_zones))
    W*=np.asarray(occ[:3])[:,None]
    # Before opening the next occupied interval can immediately follow;
    # explicit first occupancy forecast can add readiness risk within horizon.
    if not a.ctx_now and not W.any():return base
    # Margin derived from model accuracy, less than native rebound miss.
    sigma=np.maximum(.008,np.minimum(.10,sig*.65));fan=200/(1000*a.FAN_EFF*a.AIR_RHO_CP);ew=float(we[0])
    def ec(s,rc,pk,ar):return ew*ar.sum()*(fan*pk*pk*(2-rc)+max(0.,rc*ret+(1-rc)*out-s)/a.COOL_COP)
    def discomfort(T):
        e=np.maximum(0.,np.maximum(lo-(T-sigma),T+sigma-hi))
        return .6*np.sum(W*np.where(e<=5.,e/5.,1.+((e-5.)/5.)**2))
    E0=ec(s0,r0,p0,a0);D0=discomfort(corr)
    # Optimize signed corrections to native selected action. Inverse mapping
    # for first interval, then adjust by delayed thermal sensitivity when
    # subsequent scored intervals predict a larger rebound.
    target=np.where(vac,nt[0],np.minimum(hi-sigma,np.maximum(lo+sigma,nt[0])))
    if not a.ctx_now:target=nt[0].copy()
    fcor=f+b[0]*(1+g*a0)
    # If current corrected estimate already colder than native desired
    # comfort, release that excess service by using signed bias.
    req=np.maximum(0.,(fcor-target)/(g*np.maximum(target-S,.1)))
    req=np.where(vac,a0,req)
    # Avoid adding all-room extra cooling if not yet scored; instead correct
    # only active room risks at the next scored interval.
    future=np.maximum(0.,corr+sigma-hi)*np.asarray(occ[:3])[:,None]
    # First action response propagated through native thermal memory.
    sensitivity=np.stack([g*(1/(1+g*a0)),g*m/(1+g*a0),g*m*m/(1+g*a0)])
    gain_req=np.max(future/np.maximum(sensitivity,.02),axis=0)
    thermal_q=np.maximum(0.,a0*(nt[0]-S))
    add= gain_req/np.maximum(hi-S,1.)
    proposals=[req, .5*(req+a0), a0+np.minimum(.25*a.AIR*p0,add), np.maximum(a0,req), np.minimum(a0,req)]
    # Uniform building-independent risk trade-off; no new vacancy authorization.
    menu=[]
    for ar0 in proposals:
        for sat in [s0]+([285.,float(np.clip(ret-.5,285,305))]if cfg.get('signed_sat',False)else []):
            sup=min(sat,mix)
            # Convert equivalent room heat for new shared SAT.
            eq=np.maximum(0.,ar0*(nt[0]-S))/np.maximum(nt[0]-sup,.1)
            if np.any((ar0>0)&(nt[0]<=sup)):continue
            row=_v82_quant_row(a,eq,float(sat),r0,low,lower,ret,out,lim,cap,'v83_signed_open',requested_pressure=pmin)
            if row is None:continue
            ss,rr,p,dd,ar,vv,ll=row;ssphys=min(ss,rr*ret+(1-rr)*out)
            T=traj(ar,ssphys);C=T+b
            # Preserve native cold safety with independent uncorrected guard.
            if np.any(T<np.minimum(nt,lo)-1.e-7):continue
            # Native-admitted vacant rooms cannot be newly overcooled.
            if np.any(vac[None]&(T<nt-.02)):continue
            # Do not worsen already forecast severe temperature excursions.
            dev0=np.maximum(0.,np.maximum(lo-corr,corr-hi));dev=np.maximum(0.,np.maximum(lo-C,C-hi))
            if np.any((~vac)[None]&(dev>dev0+max(.12,float(a.max_step0_dev)))):continue
            en=ec(ss,rr,p,ar);dis=discomfort(C)
            # Negative error after opening can remove over-service, while
            # positive error before/at opening can justify extra cooling.
            loss=en-E0+dis-D0
            if math.isfinite(loss):menu.append((loss,ss,rr,p,dd,ar,vv,ll))
    V82_COUNTER['v83_signed_open_calls']+=1;V82_COUNTER['v83_signed_open_menu']+=len(menu)
    if not menu:return base
    loss,ss,rr,p,dd,ar,vv,ll=min(menu,key=lambda v:v[0])
    if loss>=-max(1e-8,E0*.001):return base
    c[u['pressure']]=np.clip(.2*p*p-1.,-1.,1.);c[u['supply']]=(ss-295.)/10.;c[u['recirc']]=2*rr-1.
    for z,o in zip(u['zones'],dd):c[z['damper']]=2*o-1.
    V82_COUNTER['v83_signed_open_selected']+=1;V82_COUNTER['v83_signed_open_proxy_gain']-=float(loss)
    return ar,ar*min(ss,rr*ret+(1-rr)*out),vv
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if globals().get('V83_CONFIG',{}).get('signed_open',False):
            try:return _v83_signed_open(self,unit,outside,current,demand,lower,low,high,continuous,discrete,result,flush_only)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_signed_open_error']+=1
        return result


"""Use externally trained signed thermal error as a causal FREE temperature
correction before action generation. Native uncorrected safety check first;
record original predictor errors for online learning."""
def _v83_state_idle(a,u,out,current,idle,low,high,sl):
    cfg=globals().get('V83_CONFIG',{});b=getattr(a,'_v83_open_prior',None)
    if not cfg.get('prior_state',False) or b is None or a.holiday_mode or a.ctx_eod_off or a.ctx_empty or not (a.ctx_now or a.ctx_soon) or not getattr(a,'mpc_enabled',False) or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a.baseline,'_v73_complete_mapping',False):return idle,None
    lo,hi=a.baseline.comfort
    if not math.isfinite(out) or not np.isfinite(np.r_[current,idle,low,high]).all() or out<lo or np.any(current<lo+.03) or np.any(idle<lo+.03):return idle,None
    active=~((low<lo-.5)&(high>hi+.5))
    if any(a._emergency_risk(current,idle,active,lo,hi,a.ctx_now)):return idle,None
    r=a.response;g=r.gain[sl]
    # Convert the learned measured endpoint residual to an unforced/free
    # temperature correction with estimated next air. Original predictor
    # state itself is never reset or overwritten.
    p=getattr(r,'pending',None)
    ar=np.asarray(p[1],float)[sl]if isinstance(p,(tuple,list))and len(p)==2 else np.zeros(len(idle))
    z=np.asarray(b[0,sl],float)
    if cfg.get('positive_only',False):z=np.maximum(0.,z)
    z*=float(cfg.get('state_scale',1.))
    z=np.clip(z,-.35,.65)
    c=np.clip(z*(1.+g*ar),-.45,.85)
    if not np.isfinite(c).all() or np.max(abs(c))<.005:return idle,None
    # Native-admitted vacancy remains unchanged: no extra cooling merely
    # because generic prior predicts a hot vacant room.
    c=np.where(active,c,0.)
    V82_COUNTER['v83_state_frames']+=1;V82_COUNTER['v83_state_delta_sum']+=float(np.sum(c))
    return idle+c,c

def _v83_adjust_history(a,sl,c):
    hist=a._v77_history
    if c is None or hist.forecast is None:return None
    old=hist.forecast
    q=old.copy();m=a.response.memory[sl]
    # First-step correction is already present in native forecast. Remove
    # only its approximate propagated positive effect from previous V77
    # rebound bias. Preserve unaccounted historical future correction.
    corr=np.maximum(0.,c)
    for h in range(len(q)):
        q[h,sl]=np.maximum(0.,q[h,sl]-corr*m**h)
    hist.forecast=q
    return old

"""General AHU coasting option, based on room passive thermal response,
room occupancy distribution, recoverability, and estimated energy avoided.
No fixed room/day identity. Research guard; never alters heating/plant."""
def _v83_coast(a,u,o,t,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u))
 if not cfg.get('coast',False) or sl is None or flush or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or not a.ctx_now or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not getattr(a,'mpc_enabled',False) or not getattr(a.baseline,'_v73_complete_mapping',False) or not d[u['run']] or np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
 lo,hi=a.baseline.comfort;r=a.response;g=r.gain[sl];m=r.memory[sl];F=low-g*lower
 if not math.isfinite(o) or not np.isfinite(np.r_[t,F,g,m]).all() or np.any(g<=0) or np.any(t<lo+.03) or np.any(F<lo+.03) or o<lo:return base
 vac=(low<lo-.5)&(high>hi+.5)
 if any(a._emergency_risk(t,F,~vac,lo,hi,True)):return base
 # Zero service is permissible only under a public thermal forecast.
 p=np.asarray(getattr(a,'_v83_pocc',None),float);mu=np.asarray(getattr(a,'_v83_count_forecast',None),float)
 if p.shape!=(a.total_zones,) or mu.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(mu).all() or mu.sum()<=0:return base
 P=p[sl];W=mu[sl]/mu.sum();sig=np.clip(r.sigma[sl],.003,.25)
 # If all rooms coast inside real comfort, no occupancy guess is needed.
 # Otherwise enforce an explicit uncertain-occupancy expected-loss limit.
 bias=np.maximum(.025,1.5*sig);hot=F+bias;f2=F+m*(hot-t)+bias
 if np.any(hot<lo+.015):return base
 area=a.areas[id(u)];ret=float(area@t);r0=(1+float(c[u['recirc']]))*.5;s0=295+10*float(c[u['supply']]);pk=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));S0=min(s0,r0*ret+(1-r0)*o);air=base[0]
 if np.any(S0>t) or not np.allclose(base[1],air*S0,rtol=2e-6,atol=2e-6):return base
 T0=(F+g*air*S0)/(1+g*air)
 lim=a._running_limits();rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;ar=min(a.AIR*1.6,cap/len(g));cold=min(285.,rmax*ret+(1-rmax)*o)
 back=(f2+g*ar*cold)/(1+g*ar);ff=f2+m*(back-hot);back2=(ff+g*ar*cold)/(1+g*ar)
 # Any extra hot excursion must be recoverable in two legal commands. Do not
 # coast a likely occupied room that is already hot or forecast to be hot.
 danger=hot>hi
 if np.any(danger & ((P>float(cfg.get('coast_pmax',.15)))|(hot>hi+float(cfg.get('coast_max_K',.35)))|(back2>hi-.01))):return base
 if np.any(hot>high+.03) or np.any(f2>high+.15):return base
 we,*_=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon);ew=float(we[0]);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
 cost=ew*air.sum()*(fan*pk**2*(2-r0)+max(0.,r0*ret+(1-r0)*o-s0)/a.COOL_COP)
 dis=.6/5.*np.dot(W,np.maximum(0.,hot-hi)-np.maximum(0.,T0-hi))
 rec=ew/a.COOL_COP*np.sum(np.maximum(0.,hot-T0)/g*np.maximum(P,.15))*float(cfg.get('coast_recovery',.8))
 V82_COUNTER['v83_coast_evaluated']+=1
 if not np.isfinite([cost,dis,rec]).all() or cost<dis+rec+max(cost*.03,1.e-7):return base
 d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
 for z in u['zones']:c[z['damper']]=-1.
 V82_COUNTER['v83_coast_selected']+=1;V82_COUNTER['v83_coast_proxy_gain']+=float(cost-dis-rec)
 return np.zeros_like(air),np.zeros_like(air),np.zeros_like(base[2])
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  base=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('coast',False):
   try:return _v83_coast(self,unit,outside,current,demand,lower,low,high,continuous,discrete,base,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['v83_coast_error']+=1
  return base


"""Adaptive joint AHU/room thermal service optimizer, causal forecast only.
Compare every legal candidate against native first action using an identical
short-horizon continuation. Uncertain room counts carry nonzero risk floor.
"""
_R3_RELEASE=_v83_release
def _r3_service(a,u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u))
 if not cfg.get('opt',False):return _R3_RELEASE(a,u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)
 if sl is None or forecast or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.ctx_now:return None
 if not run[best] or np.any(valve[best]>1e-8) or np.any(dem>1e-8):return None
 if not np.isfinite(np.r_[x,F,g,m]).all() or np.any(x<lo+.03) or np.any(F<lo+.03) or np.any(g<=0):return None
 P=np.asarray(getattr(a,'_v83_pocc',None),float);M=np.asarray(getattr(a,'_v83_count_forecast',None),float)
 if P.shape!=(a.total_zones,) or M.shape!=P.shape or not np.isfinite(P).all() or not np.isfinite(M).all() or M.sum()<=.001:return None
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];n=len(x)
 rb=float(rc[best]);sb=float(sat[best]);pb=float(pk[best]);ab=air[best].copy();S0=min(sb,rb*ret+(1-rb)*o);T0=(F+g*ab*S0)/(1+g*ab)
 if np.any(S0>x) or np.any(ab<=0):return None
 # Expected count weights include calibration risk floor; avoid hard vacancy.
 floor=float(cfg.get('prob_floor',.10))
 raw=np.maximum(M,0.);mm=raw+floor
 W=mm[sl]/max(mm.sum(),1.e-8)
 P1=np.maximum(P[sl],floor)
 # For previously authorized vacant rooms, preserve native widening unless
 # new posterior evidence strongly requires extra service (native controls it).
 W=np.where(vac,W*float(cfg.get('native_vacant_weight',.15)),W)
 future=np.asarray(getattr(a,'_v83_pocc_future',None),float)
 if future.ndim==2 and future.shape[1]==a.total_zones and np.isfinite(future).all():future=np.clip(future[-1,sl],0,1)
 else:future=P1.copy()
 future=np.maximum(P1,future)
 # No exogenous label: later arrivals cannot be ruled out. Recovery charge
 # rises when any return probability is high or upcoming occupancy is rising.
 H=int(cfg.get('horizon',6));H=max(1,min(12,H));we,wg,occ,te,tg,ts=a._step_weights(H,a.ctx_now,a.ctx_soon)
 we=np.asarray(we,float);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
 sig=np.clip(a.response.sigma[sl]*float(cfg.get('sigma_mult',.65)),float(cfg.get('sigma_min',.009)),.18)
 risk=float(cfg.get('risk',1.))
 # Max relax shrinks smoothly with count probability. Never increase risk
 # for near-certain occupancy. Envelope is tied to legal 2-step recovery.
 armax=min(a.AIR*1.6,cap/n)
 recovery=np.maximum(0.,g*armax*np.maximum(0.,hi-285)/(1+g*armax))
 slack=np.minimum(float(cfg.get('relax_K',.45)),float(cfg.get('rec_cap',.5))*recovery)*np.clip((float(cfg.get('prob_cut',.30))-P1)/max(.01,float(cfg.get('prob_cut',.30))),0,1)
 maxhot=np.maximum(T0,hi+slack)
 maxhot=np.where(vac,np.maximum(T0,np.minimum(U,hi+float(cfg.get('native_vacant_K',2.5)))),maxhot)
 mincold=np.minimum(T0,lo)
 U0=np.where(vac,U,hi);L0=np.where(vac,L,lo)
 # Retained thermal value for marginal flow: estimate fraction of removed
 # heat that must be restored in the near future, in actual weighted cost.
 rec_coeff=float(cfg.get('recovery_weight',.40))*we[0]/a.COOL_COP*future
 def price(s,r,p,ret):return fan*p*p*(2-r)+np.maximum(0.,r*ret+(1-r)*o-s)/a.COOL_COP
 def flow_opt(s,r,p,f,wt,weight,coef,hi0=U0,lo0=L0):
  S=min(s,r*ret+(1-r)*o)
  if S>=np.min(x):return None
  # Price of extra flow accounts for future cooling value.
  slope=wt*price(s,r,p,ret)
  maxar=a.AIR*p;minar=maxar*dmin
  floorar=np.maximum(minar,(f-maxhot)/(g*np.maximum(maxhot-S,.1)))
  if np.any(floorar>maxar+1e-8):return None
  low=np.clip(floorar,minar,maxar);high=np.full(n,maxar)
  for _ in range(13):
   ar=(low+high)*.5;T=(f+g*ar*S)/(1+g*ar)
   hot=1/(1+np.exp(np.clip(-1.7*(T-hi0)/sig,-40,40)))
   cold=1/(1+np.exp(np.clip(-1.7*(lo0-T)/sig,-40,40)))
   deriv=slope-(risk*.6/5.*weight*(hot-cold)+coef/g)*g*np.maximum(f-S,0.)/(1+g*ar)**2
   low=np.where(deriv<0,ar,low);high=np.where(deriv<0,high,ar)
  return (low+high)*.5
 # Candidate grid and physical breakpoint temperatures.
 qn=np.maximum(0.,ab*(T0-S0))
 # Preserve native service except selectively relaxed rooms: physical target
 # for all rooms and exact equivalent-service candidate.
 target=np.maximum(T0,np.minimum(hi+slack,np.maximum(hi-sm,F)))
 target=np.where(vac,np.maximum(target,T0),target)
 q=np.maximum(0.,(F-target)/g)
 warm=np.where(q>0,target-q/(a.AIR*pmin),np.inf)
 bp=np.array([np.min(warm),np.min(np.where(q>0,target-q/(a.AIR*pmin*dmin),np.inf))])
 svals=np.unique(np.clip(np.r_[sb,285.,287.,289.,291.,293.,295.,297.,bp,rmax*ret+(1-rmax)*o],285.,305.))
 if cfg.get('grid','dense')=='small':svals=np.unique(np.clip(np.r_[sb,285,289,293,bp],285,305))
 rvals=[rb,rmax]
 if o<ret-1:rvals.append(0.)
 menu=[(sb,rb,pb,ds[best],ab,valve[best],'native')]
 family=cfg.get('family','joint')
 for r in sorted(set(rvals)):
  mix=r*ret+(1-r)*o
  for s in svals:
   S=min(s,mix)
   if S>np.min(x):continue
   def add(req,label,pressure=None):
    if req is None:return
    qrow=_v82_quant_row(a,np.maximum(0,req),float(s),float(r),L,lower,ret,o,lim,cap,label,requested_pressure=pressure)
    if qrow is None:return
    ss,rr,pn,dd,ar,vv,ll=qrow
    T=(F+g*ar*min(ss,rr*ret+(1-rr)*o))/(1+g*ar)
    hotF=F+float(cfg.get('guard_sigma',.5))*sig
    oldhot=(hotF+g*ab*min(sb,rb*(ret+.1)+(1-rb)*o))/(1+g*ab)
    hot=(hotF+g*ar*min(ss,rr*(ret+.1)+(1-rr)*o))/(1+g*ar)
    if np.any(hot>np.maximum(oldhot,maxhot+sig)+1e-7):return
    if np.any(T<mincold-1e-7):return
    if np.any(T>np.maximum(maxhot,T0)+1e-7):return
    menu.append(qrow)
   # AHU-only candidates retain the emitted room damper vector.
   if family in ('ahu','joint'):
    for p in (pmin,pb,min(1.6,max(pmin,1.25)),1.6):
     add(a.AIR*p*np.asarray(ds[best]),'r3_ahu',pressure=p)
   # Room-only candidate retains native SAT, pressure and recirculation.
   if abs(s-sb)<1e-7 and abs(r-rb)<1e-7:
    ar=flow_opt(s,r,pb,F,we[0],W,rec_coeff)
    add(ar,'r3_room',pressure=pb)
    if np.all((q<1.e-8)|(target>S)):add(q/np.maximum(target-S,.1),'r3_room_target',pressure=pb)
   # A truly equivalent service row and one target-derived row.
   if np.all((qn<1e-8)|(T0>S)):add(qn/np.maximum(T0-S,.1),'r3_equiv')
   if np.all((q<1e-8)|(target>S)):add(q/np.maximum(target-S,.1),'r3_target')
   # Include true room-only action, with original pressure for same SAT.
   for p in sorted(set([pmin,min(1.6,max(pmin,pb)),min(1.6,max(pmin,1.25))])):
    ar=flow_opt(s,r,p,F,we[0],W,rec_coeff)
    add(ar,'r3_opt',pressure=p)
 # De-duplicate actual quantized actuator vectors; native exact retained.
 uniq={}
 for row in menu:
  ss,rr,pn,dd,ar,vv,ll=row
  ky=(round(ss,6),round(rr,6),round(pn,6),np.round(ar,7).tobytes())
  if ky not in uniq:uniq[ky]=row
 menu=list(uniq.values())
 if family=='room':
  menu=[row for row in menu if row[-1]=='native' or (abs(row[0]-sb)<2e-6 and abs(row[1]-rb)<2e-6 and abs(row[2]-pb)<2e-6)]
 elif family=='ahu':
  menu=[row for row in menu if row[-1]=='native' or np.allclose(row[3],ds[best],rtol=0.,atol=2e-6)]

 V82_COUNTER['r3_menu_calls']+=1;V82_COUNTER['r3_menu_n']+=len(menu)
 if len(menu)<=1:return None
 S=np.array([r[0]for r in menu]);R=np.array([r[1]for r in menu]);Pk=np.array([r[2]for r in menu]);A=np.stack([r[4]for r in menu]);f=np.broadcast_to(F,A.shape).copy();xx=np.broadcast_to(x,A.shape).copy()
 # Score expected hinge, with common continuation thermal law. Numerical
 # softplus is a smooth approximation to expected Gaussian shortfall.
 def regret(T,w):
  z=np.maximum(sig/1.7,.003)
  return risk*.6/5.*(np.logaddexp(0.,(T-U0)/z)*z+np.logaddexp(0.,(L0-T)/z)*z)@w
 total=np.zeros(len(menu));firstT=None
 for h in range(H):
  ret_h=xx@area
  if h:
   # common minimum-service continuation, not a distinct lookahead policy
   # optimized for each candidate. Same targets, legal cap and equipment.
   S=np.full(len(menu),285.);R=np.full(len(menu),rmax);sup=np.minimum(S,R*ret_h+(1-R)*o)
   tar=U0-np.maximum(.015,.6*sig)+slack*np.maximum(0.,1-h/max(1,H))
   want=np.maximum(0.,(f-tar)/(g*np.maximum(tar[None,:]-sup[:,None],.1)))
   Pk=np.clip(np.maximum(pmin,want.max(1)/a.AIR),pmin,1.6)
   A=np.clip(want,a.AIR*Pk[:,None]*dmin,a.AIR*Pk[:,None]);A*=np.minimum(1.,cap/np.maximum(A.sum(1),1e-9))[:,None]
  else:sup=np.minimum(S,R*ret_h+(1-R)*o)
  nxt=(f+g*A*sup[:,None])/(1+g*A);newf=f+m*(nxt-xx)
  if h==0:firstT=nxt.copy()
  econ=A.sum(1)*(fan*Pk**2*(2-R)+np.maximum(0.,R*ret_h+(1-R)*o-S)/a.COOL_COP)*we[min(h,len(we)-1)]
  score=econ+(regret(nxt,W) if occ[min(h,len(occ)-1)] else 0.)
  total+=score;xx=nxt;f=newf
 # End-state cost relative to first native candidate; signed retained heat.
 if H>1:
  terminal=we[-1]/a.COOL_COP*np.sum(np.maximum(0.,xx-xx[0])/g*future,axis=1)*float(cfg.get('terminal',.5))
  total+=terminal
 ix=int(np.argmin(total))
 if cfg.get('force_probe',False) and ix==0 and len(menu)>1:ix=1+int(np.argmin(total[1:]))
 if ix==0 or (not cfg.get('force_probe',False) and total[ix]>=total[0]-max(1e-8,float(cfg.get('min_gain',.001))*total[0])):return None
 ss,rr,pn,dd,ar,vv,ll=menu[ix]
 V82_COUNTER['r3_selected_'+ll]+=1;V82_COUNTER['r3_proxy_saving']+=float(total[0]-total[ix])
 return True,ss,rr,pn,dd,ar,vv,ll
_v83_release=_r3_service


"""Causal coupled room thermal-service allocator using identified HVAC
impulse and a factual online observer. No hidden occupancy or future score.
"""
_ROM_OLD=_v83_release
def _r3_active_flow(F,B,S,pk,tar,AIR,dmin,steps=6):
 n=len(F);fmin=AIR*pk*dmin;fmax=AIR*pk;I=np.eye(n);status=np.zeros(n,int);flow=np.full(n,fmin);q=np.zeros(n)
 for _ in range(steps):
  M=I+flow[:,None]*B;b=flow*(S-F)
  inside=status==1
  M[inside]=B[inside];b[inside]=tar[inside]-F[inside]
  q=np.linalg.solve(M,b);T=F+B@q
  den=S-T;req=np.divide(q,den,out=np.zeros(n),where=abs(den)>1e-8)
  new=status.copy();new[inside&(req<fmin-1e-8)]=0;new[inside&((req>fmax+1e-8)|(S>=tar))]=2
  new[(status==0)&(T>tar+1e-5)&(S<tar)]=1;new[(status==2)&(T<tar-1e-5)&(S<tar)]=1
  if np.array_equal(new,status):break
  status=new;flow=np.where(status==2,fmax,np.where(status==1,np.clip(req,fmin,fmax),fmin))
 flow=np.where(status==2,fmax,np.where(status==1,np.clip(req,fmin,fmax),fmin))
 return flow
def _r3_rom_service(a,u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));z=getattr(a,'_r3_rom',None)
 if not cfg.get('rom_service',False):return _ROM_OLD(a,u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)
 if z is None or sl is None or forecast or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.ctx_now:return None
 if not run[best] or np.any(valve[best]>1e-8) or np.any(dem>1e-8):return None
 if np.any(x<lo+.03) or np.any(F<lo+.03) or np.any(g<=0):return None
 ids=np.arange(a.total_zones)[sl];others=np.setdiff1d(np.arange(a.total_zones),ids)
 B=z['G'][np.ix_(ids,ids)];Gd=np.diag(B);cur=z['cur'][sl]
 # Other AHUs held at pending service for this local decision. Exact local
 # coupling included; cross-ahu influence is a bounded shared disturbance.
 F0=z['F'][sl]+z['G'][np.ix_(ids,others)]@z['q1'][others]
 if not np.isfinite(np.r_[F0,cur,Gd]).all() or np.any(Gd<.05) or np.any(Gd>2.):return None
 err=np.maximum(.005,z['err'][sl]);nn=z['nerr'][sl];ne=z['native_err'][sl]
 trust=(nn>=float(cfg.get('rom_min_n',12)))&(err<ne*float(cfg.get('rom_trust_ratio',1.0)))
 V82_COUNTER['r3_rom_frames']+=1;V82_COUNTER['r3_rom_trust']+=int(trust.sum())
 if trust.mean()<float(cfg.get('rom_min_trust',.5)):return _ROM_OLD(a,u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast) if cfg.get('rom_fallback_release',True) else None
 P=np.asarray(getattr(a,'_v83_pocc',None),float);M=np.asarray(getattr(a,'_v83_count_forecast',None),float)
 if P.shape!=(a.total_zones,) or M.shape!=P.shape or not np.isfinite(P).all() or not np.isfinite(M).all() or M.sum()<1e-5:return None
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];n=len(x);I=np.eye(n)
 sb=float(sat[best]);rb=float(rc[best]);pb=float(pk[best]);ab=air[best].copy();sup0=min(sb,rb*float(area@cur)+(1-rb)*o);S0=min(sb,rb*ret+(1-rb)*o)
 if np.any(sup0>cur) or np.any(S0>x):return None
 def pred(f,A,S):
  return np.linalg.solve(I+B*A[None,:],f+B@(A*S))
 T0=pred(F0,ab,sup0);nativeT=(F+g*ab*S0)/(1+g*ab)
 # Preserve original independent physical warnings; only model-trusted room
 # may deviate from native service target.
 if np.any(np.abs(T0-nativeT)>float(cfg.get('rom_diverge_K',.6))):return None
 sig=np.maximum(float(cfg.get('rom_margin',.012)),np.minimum(.12,err*float(cfg.get('rom_error_mult',1.7))))
 sig=np.where(trust,sig,np.maximum(sm,.04))
 floor=float(cfg.get('prob_floor',.06));mu=np.maximum(M,0.)+floor;W=mu[sl]/mu.sum();W=np.where(vac,W*.15,W)
 P1=np.maximum(P[sl],floor)
 # Relax only if both occupancy and thermal support are strong; even then
 # compare expected loss and future thermal recovery explicitly.
 extra=float(cfg.get('rom_relax_K',.7))*np.clip(1-P1/max(.01,float(cfg.get('rom_vac_thr',.12))),0,1)*trust
 target=np.where(vac,np.maximum(T0,np.minimum(U,hi+1.5)),hi-sig+extra)
 maxhot=np.maximum(T0,hi+extra+sig)
 maxhot=np.where(vac,np.maximum(T0,np.minimum(U,hi+2.5)),maxhot)
 target=np.where(trust,target,np.minimum(target,np.maximum(T0,nativeT)))
 H=max(1,min(12,int(cfg.get('horizon',6))));we,wg,occ,te,tg,ts=a._step_weights(H,a.ctx_now,a.ctx_soon);we=np.asarray(we,float)
 fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);rvals=[rb,rmax]
 if o<float(area@cur)-1:rvals.append(0.)
 q0=np.maximum(0.,ab*(T0-sup0));warm=np.min(np.where(q0>0,T0-q0/(a.AIR*pmin),np.inf))
 svals=np.unique(np.clip(np.r_[sb,285.,287.,289.,291.,293.,295.,297.,warm],285.,305.))
 if cfg.get('grid','small')=='small':svals=np.unique(np.clip(np.r_[sb,285.,289.,293.,warm],285.,305.))
 family=cfg.get('family','joint');menu=[(sb,rb,pb,ds[best],ab,valve[best],'native')]
 for rr in sorted(set(rvals)):
  mix=rr*float(area@cur)+(1-rr)*o
  for ss in svals:
   S=min(ss,mix)
   if S>np.min(cur):continue
   pvals=sorted(set([pmin,min(1.6,max(pmin,pb)),min(1.6,max(pmin,1.25)),1.6]))
   if family=='room':
    if abs(ss-sb)>1.e-7 or abs(rr-rb)>1.e-7:continue
    pvals=[pb]
   for pp in pvals:
    def add(req,label):
     if req is None:return
     # quantization computes actual flow and original dry heating guard.
     row=_v82_quant_row(a,np.maximum(0.,req),float(ss),rr,L,lower,ret,o,lim,cap,label,requested_pressure=pp)
     if row is None:return
     s,r,p,dd,ar,vv,ll=row
     if family=='room'and(abs(s-sb)>2e-6 or abs(r-rb)>2e-6 or abs(p-pb)>2e-6):return
     if family=='ahu'and not np.allclose(dd,ds[best],rtol=0.,atol=2e-6):return
     tt=pred(F0,ar,min(s,r*float(area@cur)+(1-r)*o))
     nt=(F+g*ar*min(s,r*ret+(1-r)*o))/(1+g*ar)
     if np.any(tt>maxhot+1e-7) or np.any(tt<np.minimum(lo,T0)-1e-7) or np.any(nt<np.minimum(lo,nativeT)-1e-7):return
     if np.any((~trust)&(tt>T0+.01)):return
     menu.append(row)
    if family in ('ahu','joint'):add(a.AIR*pp*np.asarray(ds[best]),'rom_ahu')
    if family=='ahu':continue
    # Active-set target solves, explicitly account for shared supply and
    # damper-floor coupling. Native-equivalent target is also a candidate.
    for targ,lab in ((T0,'rom_equiv'),(target,'rom_target'),(np.where(vac,target,hi-sig*.5+extra),'rom_edge')):
     try:req=_r3_active_flow(F0,B,S,pp,targ,a.AIR,dmin)
     except np.linalg.LinAlgError:continue
     add(req,lab)
 uniq={}
 for row in menu:
  s,r,p,dd,ar,vv,ll=row;key=(round(s,6),round(r,6),round(p,6),np.round(ar,7).tobytes())
  if key not in uniq:uniq[key]=row
 menu=list(uniq.values());V82_COUNTER['r3_rom_menu']+=len(menu)
 if len(menu)<=1:return None
 C=len(menu);S=np.array([r[0]for r in menu]);R=np.array([r[1]for r in menu]);Pk=np.array([r[2]for r in menu]);A=np.stack([r[4]for r in menu])
 # Same future feedback decision law and exact reduced thermal state across
 # all candidates, including the native first row.
 E=np.broadcast_to(z['E1'][None,:,sl],(C,len(z['alpha']),n)).copy();slow=z['slowG'][:,ids][:,:,ids];cross=np.einsum('kij,kj->i',z['slowG'][:,ids][:,:,others],z['E1'][:,others])+z['G'][np.ix_(ids,others)]@z['q1'][others]
 H0=z['H2'][sl]+cross;drift=z['drift'][sl];xx=np.broadcast_to(cur,(C,n)).copy();total=np.zeros(C)
 def regret(T):
  z0=np.maximum(sig/1.7,.003);return float(cfg.get('risk',1.))*.6/5.*(np.logaddexp(0.,(T-np.where(vac,U,hi))/z0)*z0+np.logaddexp(0.,(np.where(vac,L,lo)-T)/z0)*z0)@W
 for h in range(H):
  f=H0+h*drift+np.einsum('kij,ckj->ci',slow,E)
  ret_h=xx@area
  if h:
   # Forecast same min-service controller for all alternatives.
   S=np.full(C,285.);R=np.full(C,rmax);sup=np.minimum(S,R*ret_h+(1-R)*o)
   tar=target-extra*min(1.,h/max(1,H))
   want=np.maximum(0.,(f-tar)/(Gd*np.maximum(tar[None,:]-sup[:,None],.1)))
   Pk=np.clip(np.maximum(pmin,want.max(1)/a.AIR),pmin,1.6)
   A=np.clip(want,a.AIR*Pk[:,None]*dmin,a.AIR*Pk[:,None]);A*=np.minimum(1.,cap/np.maximum(A.sum(1),1e-9))[:,None]
  else:sup=np.minimum(S,R*ret_h+(1-R)*o)
  mats=I[None]+B[None]*A[:,None,:]
  nxt=np.linalg.solve(mats,(f+np.einsum('ij,cj->ci',B,A*sup[:,None]))[...,None])[...,0]
  q=A*(sup[:,None]-nxt);E+=z['alpha'][None,:,None]*(q[:,None]-E)
  meter=R*(nxt@area)+(1-R)*o
  ec=A.sum(1)*(fan*Pk**2*(2-R)+np.maximum(0.,meter-S)/a.COOL_COP)*we[min(h,len(we)-1)]
  total+=ec+(regret(nxt)if occ[min(h,len(occ)-1)]else 0.);xx=nxt
 if H>1:
  total+=we[-1]/a.COOL_COP*np.sum(np.maximum(0.,xx-xx[0])/Gd*P1,axis=1)*float(cfg.get('terminal',.5))
 ix=int(np.argmin(total))
 if ix==0 or total[ix]>=total[0]-max(1.e-8,float(cfg.get('min_gain',.001))*total[0]):
  return None
 ss,rr,pn,dd,ar,vv,ll=menu[ix];V82_COUNTER['r3_rom_selected_'+ll]+=1;V82_COUNTER['r3_rom_proxy_gain']+=float(total[0]-total[ix])
 return True,ss,rr,pn,dd,ar,vv,ll
_v83_release=_r3_rom_service

def _r3_rom_open(a,u,out,current,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});z=getattr(a,'_r3_rom',None);sl=a.slices.get(id(u))
 if not cfg.get('rom_open',False) or z is None or sl is None or flush or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False):return base
 if np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
 lo,hi=a.baseline.comfort;nativeF=low-a.response.gain[sl]*lower
 if out<lo or np.any(current<lo+.03) or np.any(nativeF<lo+.03) or any(a._emergency_risk(current,nativeF,np.ones(len(current),bool),lo,hi,False)):return base
 slot=int(round(a.ctx_hod*12));deadline=int(round(a.baseline.morning*12))
 h=getattr(a,'_v77_history',None)
 if h is not None:
  for day in h.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
 N=deadline-slot
 if not 1<=N<=12:return base
 ids=np.arange(a.total_zones)[sl];others=np.setdiff1d(np.arange(a.total_zones),ids);B=z['G'][np.ix_(ids,ids)];I=np.eye(len(ids));n=len(ids)
 cur=z['cur'][sl];E0=z['E1'][:,sl];slow=z['slowG'][:,ids][:,:,ids];cross=np.einsum('kij,kj->i',z['slowG'][:,ids][:,:,others],z['E1'][:,others])+z['G'][np.ix_(ids,others)]@z['q1'][others]
 H0=z['H2'][sl]+cross;drift=np.clip(z['drift'][sl],-.04,.04)
 if not np.isfinite(np.r_[cur,H0,drift,B.ravel(),E0.ravel()]).all():return base
 # Full prior needs adequate public data and evidence, not a city-specific
 # start clock; permit only adaptive trust by default.
 err=z['err'][sl];nn=z['nerr'][sl];ne=z['native_err'][sl]
 trust=(nn>=float(cfg.get('open_min_n',12)))&(err<ne*float(cfg.get('open_trust_ratio',1.2)))
 V82_COUNTER['r3_open_calls']+=1
 if trust.mean()<float(cfg.get('open_min_trust',.5)):return base
 margin=np.maximum(float(cfg.get('open_margin',.05)),np.minimum(.30,err*float(cfg.get('open_err_mult',2.))))
 # Conservative support for earlier-than-expected arrival.
 U=np.full(n,hi)-margin;L=np.full(n,lo)+.025
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))if d[u['run']]else pmin
 a0=base[0].copy();on0=bool(d[u['run']]);rows=[];tt=np.arange(N)
 if on0 and np.any(a0<=0):return base
 svals=np.unique(np.clip([285.,287.,289.,s0],285.,305.));rvals=[rmax]+([0.]if out<float(area@cur)-1 else [])
 for s in svals:
  for r in sorted(set(rvals+[r0])):
   for p in sorted(set([pmin,min(1.6,max(pmin,1.25)),1.6])):
    for delay in range(N):
     seq=(tt>=delay).astype(float);rows.append((s,r,p,seq,False))
     if N-delay>=3:rows.append((s,r,p,np.where(tt>=delay,(tt-delay+1)/max(1,N-delay),0.),False))
     if on0 and delay>0:rows.append((s,r,p,seq,True))
 rows.append((305.,rmax,pmin,np.zeros(N),False))
 if on0:rows.append((305.,rmax,pmin,np.zeros(N),True))
 S=np.array([v[0]for v in rows]);R=np.array([v[1]for v in rows]);Pk=np.array([v[2]for v in rows]);pat=np.stack([v[3]for v in rows]);fixed=np.array([v[4]for v in rows]);nr=len(rows);amin=Pk*a.AIR*dmin;amax=Pk*a.AIR
 slots=(slot+np.arange(1,N+4))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
 # Use exact causal thermal impulse for the whole candidate deadline path.
 def evalamp(amplitude,collect=False):
  E=np.broadcast_to(E0[None],(nr,len(z['alpha']),n)).copy();xx=np.broadcast_to(cur,(nr,n)).copy();score=np.zeros(nr);valid=np.ones(nr,bool);first=None
  for k in range(N):
   A=np.where(pat[:,k,None]>0,np.maximum(amin[:,None],amax[:,None]*amplitude*pat[:,k,None]),0.)
   s=S;r=R;p=Pk
   if k==0:
    A=np.where(fixed[:,None],a0,A);s=np.where(fixed,s0,S);r=np.where(fixed,r0,R);p=np.where(fixed,p0,Pk);first=A.copy()
   sup=np.minimum(s,r*(xx@area)+(1-r)*out);Fh=H0+k*drift+np.einsum('kij,ckj->ci',slow,E)
   T=np.linalg.solve(I[None]+B[None]*A[:,None,:],(Fh+np.einsum('ij,cj->ci',B,A*sup[:,None]))[...,None])[...,0]
   q=A*(sup[:,None]-T);E+=z['alpha'][None,:,None]*(q[:,None]-E)
   if collect:
    valid&=(A.sum(1)<=cap+1e-8)&np.all(T>=L,axis=1)
    mix=r*(T@area)+(1-r)*out;score+=we[k]*A.sum(1)*(fan*p*p*(2-r)+np.maximum(0.,mix-s)/a.COOL_COP)
   xx=T
  end=xx.copy()
  if collect:
   # Reserve cost to hold comfort for first 15 minutes under common
   # recovery (including thermal rebound from shorter plans).
   for h2 in range(3):
    s=np.full(nr,285.);r=np.full(nr,rmax);sup=np.minimum(s,r*(xx@area)+(1-r)*out);Fh=H0+(N+h2)*drift+np.einsum('kij,ckj->ci',slow,E)
    req=np.maximum(0.,(Fh-U)/(np.diag(B)*np.maximum(U[None,:]-sup[:,None],.1)))
    p=np.clip(np.maximum(pmin,req.max(1)/a.AIR),pmin,1.6);A=np.clip(req,a.AIR*p[:,None]*dmin,a.AIR*p[:,None])
    valid&=(A.sum(1)<=cap+1e-8)
    T=np.linalg.solve(I[None]+B[None]*A[:,None,:],(Fh+np.einsum('ij,cj->ci',B,A*sup[:,None]))[...,None])[...,0];q=A*(sup[:,None]-T);E+=z['alpha'][None,:,None]*(q[:,None]-E)
    mix=r*(T@area)+(1-r)*out;score+=we[N+h2]*A.sum(1)*(fan*p*p*(2-r)+np.maximum(0.,mix-s)/a.COOL_COP)+(.6/5.)*np.mean(np.maximum(0.,T-hi),axis=1)
    xx=T
  return end,score,valid,first
 l=np.zeros((nr,n));v=np.ones_like(l)
 for _ in range(13):
  mid=(l+v)*.5;T,*_=evalamp(mid);over=T>U;l=np.where(over,mid,l);v=np.where(over,v,mid)
 T,score,valid,first=evalamp(v,True);valid&=np.all(T<=U+1.e-5,axis=1)&np.isfinite(score)
 ref=valid&(fixed if on0 else (~fixed&np.all(first<=1.e-9,axis=1)))
 if not valid.any() or not ref.any():return base
 ix=int(np.argmin(np.where(valid,score,np.inf)));refscore=float(np.min(score[ref]))
 if fixed[ix] or score[ix]>=refscore-max(1.e-8,float(cfg.get('open_gain',.002))*refscore):return base
 ar=first[ix];on=bool(np.any(ar>1.e-9))
 # Never bypass a native hard safety path. Forecast terminal condition was
 # evaluated across all rooms, then check legal quantization and cold edge.
 if not on:
  if not on0:return base
  # Only defer when native independent forecast can recover under legal cap.
  if N<=1:return base
  if cfg.get('open_native_guard',True):
   nativeg=a.response.gain[sl];natmem=a.response.memory[sl];f=nativeF.copy();xx=current.copy();armax=np.full(n,min(a.AIR*1.6,cap/n))
   for k in range(N):
    aa=np.zeros(n)if k==0 else armax;Sx=min(285.,rmax*float(area@xx)+(1-rmax)*out);Tn=(f+nativeg*aa*Sx)/(1+nativeg*aa);f=f+natmem*(Tn-xx);xx=Tn
   if np.any(xx>hi+.05):return base
  d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
  for q in u['zones']:c[q['damper']]=-1.
  V82_COUNTER['r3_open_off']+=1;V82_COUNTER['r3_open_proxy_gain']+=refscore-float(score[ix]);return np.zeros(n),np.zeros(n),np.zeros(n)
 row=_v82_quant_row(a,ar,float(S[ix]),float(R[ix]),low,lower,float(area@current),out,lim,cap,'r3_open',requested_pressure=float(Pk[ix]))
 if row is None:return base
 ss,rr,pn,dd,aa,vv,ll=row
 # independent native cold safety.
 if np.any((nativeF+a.response.gain[sl]*aa*min(ss,rr*float(area@current)+(1-rr)*out))/(1+a.response.gain[sl]*aa)<lo):return base
 d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
 for q,dd0 in zip(u['zones'],dd):c[q['damper']]=2*dd0-1
 V82_COUNTER['r3_open_selected']+=1;V82_COUNTER['r3_open_proxy_gain']+=refscore-float(score[ix])
 return aa,aa*min(ss,rr*float(area@current)+(1-rr)*out),vv
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('rom_open',False):
   try:return _r3_rom_open(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['r3_open_error']+=1
  return b


"""Phase-specific release parameters derived from observed building usage.
The original native safety gates remain in the underlying release function."""
_R3_PHASE_OLD=_v83_release
def _r3_phase_release(a,*args,**kwargs):
 cfg=globals().get('V83_CONFIG',{})
 if not cfg.get('phase_blend',False):return _R3_PHASE_OLD(a,*args,**kwargs)
 ph=getattr(a,'_r3_phase',None)
 if ph not in ('open','core','close'):return _R3_PHASE_OLD(a,*args,**kwargs)
 keys=('pocc_max','max_relax_K','recovery_weight','rom_vac_thr','rom_relax_K','prob_floor','risk')
 old={k:cfg.get(k)for k in keys};present={k:k in cfg for k in keys}
 try:
  for k in keys:
   if k+'_'+ph in cfg:cfg[k]=cfg[k+'_'+ph]
  return _R3_PHASE_OLD(a,*args,**kwargs)
 finally:
  for k in keys:
   if present[k]:cfg[k]=old[k]
   elif k in cfg:del cfg[k]
_v83_release=_r3_phase_release

"""Opening deadline heat-service LP. Different room airflow at EACH future
step, not fixed amplitude; full post-opening recovery in common objective.
Uses public clock, schedule, prior observed first-opening history, and current
causal thermal state. No labels or scores supplied to actor.
"""
from _g8v81_adaptive_round4_lp_thermal import native_model,rom_model,post_model,q_from_flow,solve as r4_solve
from _g8v81_adaptive_round4_lp_soft import solve_soft

def _r4_open(a,u,out,current,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));C=V82_COUNTER
 if not cfg.get('r4_open',False) or sl is None or flush or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled or not getattr(a.baseline,'_v73_complete_mapping',False):return base
 if np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
 lo,hi=a.baseline.comfort;g=a.response.gain[sl];m=a.response.memory[sl];F=low-g*lower;n=len(current)
 if not math.isfinite(out) or not np.isfinite(np.r_[current,F,g,m,a.response.sigma[sl]]).all() or np.any(g<=0) or out<lo or np.any(current<lo+.03) or np.any(F<lo+.03) or any(a._emergency_risk(current,F,np.ones(n,bool),lo,hi,False)):return base
 slot=int(round(a.ctx_hod*12));deadline=int(round(a.baseline.morning*12));hist=getattr(a,'_v77_history',None)
 if hist is not None:
  for day in hist.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
 N=deadline-slot
 if not 1<=N<=12:return base
 if cfg.get('r4_open_require_history',False) and (hist is None or not len(hist.days[int(not a.ctx_weekday)])):return base
 C['r4_open_calls']+=1
 H=N+int(cfg.get('r4_open_tail',6));H=min(18,H);cur=np.asarray(current,float);B=np.diag(g);sig=np.clip(a.response.sigma[sl],.003,.25)
 model=cfg.get('r4_open_model','native');z=getattr(a,'_r3_rom',None)
 if model=='rom':
  if z is None:return base
  ids=np.arange(a.total_zones)[sl];others=np.setdiff1d(np.arange(a.total_zones),ids);B=z['G'][np.ix_(ids,ids)];cur=z['cur'][sl];E=z['E1'][:,sl];slow=z['slowG'][:,ids][:,:,ids];cross=np.einsum('kij,kj->i',z['slowG'][:,ids][:,:,others],z['E1'][:,others])+z['G'][np.ix_(ids,others)]@z['q1'][others];H0=z['H2'][sl]+cross;drift=np.clip(z['drift'][sl],-.06,.06)
  trust=(z['nerr'][sl]>=int(cfg.get('r4_open_min_n',8)))&(z['err'][sl]<z['native_err'][sl]*float(cfg.get('r4_open_trust',1.25)))
  if trust.mean()<float(cfg.get('r4_open_trust_share',.4)):return base
  if not np.isfinite(np.r_[cur,H0,B.ravel(),E.ravel(),drift]).all():return base
  Z,A=rom_model(cur,H0,drift,E,B,slow,z['alpha'],H);extras=dict(B=B,slow=slow,alpha=z['alpha']);err=np.maximum(.015,z['err'][sl]);margin=np.maximum(float(cfg.get('r4_open_margin',.04)),np.minimum(.30,err*1.5))
 else:
  Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m);margin=np.maximum(float(cfg.get('r4_open_margin',.06)),np.minimum(.25,sig))
  # Include observed opening rebound as disturbance on the occupied horizon,
  # not a new hidden truth or an independent prediction.
  bias=getattr(hist,'forecast',None)
  if bias is not None and np.shape(bias)[1]==a.total_zones:
   for k in range(min(H,len(bias))):Z[k]+=np.clip(bias[k,sl],0.,.5)*float(cfg.get('r4_open_rebound',.5))
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);on0=bool(d[u['run']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))if on0 else pmin;a0=base[0].copy()
 if on0 and (np.any(a0<=0) or not np.allclose(base[1],a0*min(s0,r0*float(area@current)+(1-r0)*out),rtol=2e-6,atol=2e-6)):return base
 q0,T0=q_from_flow(Z[0],B,a0,min(s0,r0*float(area@cur)+(1-r0)*out))if on0 else (np.zeros(n),Z[0])
 # Occupied first interval at N-1; no strict comfort before then. All rooms
 # must be ready except a small bounded relaxation for low predicted arrival
 # risk. Stronger schedule uncertainty expands readiness risk, not savings.
 UA=np.broadcast_to(np.maximum(cur,np.max(Z,axis=0))+.5,(H,n)).copy();LA=np.full((H,n),lo+.025)
 UA[N-1:]=hi-margin
 relax=float(cfg.get('r4_open_relax',0.))
 if relax>0:
  pf=np.asarray(getattr(a,'_v83_pocc_future',None),float);ps=np.asarray(getattr(a,'_v83_pocc',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None))
  if pf.ndim==2 and pf.shape[1]==a.total_zones and np.isfinite(pf).all() and len(hs)==len(pf):
   j=min(len(hs)-1,int(np.searchsorted(hs,max(0,N-1))));pr=np.maximum(pf[j,sl],pf[min(j+1,len(hs)-1),sl]);relative=pr/max(.1,float(np.max(pr)));UA[N-1:]+=relax*np.clip(1-relative,0.,1.)
  else:UA[N-1:]+=min(relax,.08)
 soft=cfg.get('r4_open_soft',False) and hist is not None and len(hist.days[int(not a.ctx_weekday)])>=int(cfg.get('r4_open_risk_days',1))
 if soft:
  # At first arrival prior weight is deliberately diffuse: only actual past
  # public experience may concentrate it. No teacher-specific room identity.
  pf=np.asarray(getattr(a,'_v83_count_future',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None));cf=np.asarray(getattr(a,'_v83_count_forecast',None),float);W=np.zeros((H,n));soft_hi=np.full((H,n),hi);soft_sigma=np.broadcast_to(np.minimum(.18,sig),(H,n)).copy()
  for k in range(N-1,H):
   v=np.ones(a.total_zones)
   if pf.ndim==2 and pf.shape[1]==a.total_zones and np.isfinite(pf).all() and len(hs)==len(pf):v=np.maximum(0.,pf[min(len(hs)-1,int(np.searchsorted(hs,k,side='right')-1))])+float(cfg.get('r4_open_floor',.15))
   W[k]=v[sl]/v.sum()*(.6/5.)*float(cfg.get('r4_open_risk',1.))
  UA[N-1:]=np.maximum(UA[N-1:],hi+float(cfg.get('r4_open_soft_K',.35)))
 # If baseline misses readiness on last action, allow its first predicted
 # outcome for comparison, not for admitting a worse alternative.
 UA[0]=np.maximum(UA[0],T0+1.e-7);LA[0]=np.minimum(LA[0],T0-1.e-7)
 slots=(slot+np.arange(1,H+1))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
 tt=np.arange(H);pats=[tt>=k for k in range(N+int(soft))]
 if cfg.get('r4_open_sparse',True) and on0 and N>2:pats.extend([(tt==0)|(tt>=k)for k in range(2,N)])
 pvals=sorted(set([pmin,min(1.6,max(pmin,1.25)),1.6]))if cfg.get('r4_open_pressure',True)else [pmin]
 # Minimize run prefix length but permit adaptive pulse early, and independent
 # per-step flow amplitude. Later occupied slots use same min pressure.
 def mode(pat,p,fix,terminal=None):
  S=np.full(H,285.);R=np.full(H,rmax);P=np.full(H,pmin);P[:N]=p
  if fix:
   if bool(pat[0])!=on0:return None
   S[0]=s0;R[0]=r0;P[0]=p0
  if np.any(pat & (S>=R*float(area@cur)+(1-R)*out-.1)):return None
  C['r4_open_lp']+=1
  if soft:return solve_soft(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma)
  return r4_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal)
 refs=[]
 for pat in pats:
  for p in pvals:
   b=mode(pat,p,True)
   if b is not None:refs.append(b)
 if not refs:C['r4_open_no_ref']+=1;return base
 ref=min(refs,key=lambda b:b['cost']);refcost=float(ref['cost']);C['r4_open_ref']+=1
 M=post_model(n,H,[1,3,12],**extras);rref=ref['q'].ravel();tol=float(cfg.get('r4_open_debt_tol',.05));term=(np.vstack([A[-n:],M]),np.r_[A[-n:]@rref+tol,M@rref+tol])
 opts=[]
 for pat in pats:
  for p in pvals:
   b=mode(pat,p,False,term)
   if b is not None:opts.append(b)
 if not opts:return base
 opt=min(opts,key=lambda b:b['cost']);saving=refcost-float(opt['cost'])
 if saving<=max(1.e-8,refcost*float(cfg.get('r4_open_gain',.005))):return base
 run=bool(opt['pattern'][0]);ar=opt['air'][0];s=float(opt['sat'][0]);rr=float(opt['recirc'][0]);pp=float(opt['pressure'][0]);T=opt['temperature'][0]
 if not run:
  if not on0 or (N<=1 and not soft):return base
  # Independently verify native all-room legal recoverability from deferred
  # state. No fallback override due to an optimistic learned model.
  f=F.copy();y=current.copy();armax=np.full(n,min(a.AIR*1.6,cap/n))
  for k in range(N):
   aa=np.zeros(n)if k==0 else armax;Sx=min(285.,rmax*float(area@y)+(1-rmax)*out);Tn=(f+g*aa*Sx)/(1+g*aa);f=f+m*(Tn-y);y=Tn
  if soft:
   # Native recoverability still required; price weighted readiness risk
   # rather than treating every room as certain to be occupied. On the
   # final deadline interval, verify that legal next-interval service can
   # recover every room, independent of the optimistic LP solution.
   w=W[N-1]/max(float(W[N-1].sum()),1.e-12)
   over=np.maximum(0.,y-hi+np.minimum(sig,.12))
   f2=f.copy();Sx=min(285.,rmax*float(area@y)+(1-rmax)*out);rec=(f2+g*armax*Sx)/(1+g*armax)
   if float(w@over)>float(cfg.get('r4_open_risk_budget',.04)) or np.max(over)>float(cfg.get('r4_open_soft_K',.65)) or np.any(rec>hi+.06):C['r4_open_risk_veto']+=1;return base
  elif np.any(y>hi+.05):C['r4_open_native_veto']+=1;return base
  d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
  for z0 in u['zones']:c[z0['damper']]=-1.
  C['r4_open_off']+=1;C['r4_open_saving']+=saving;return np.zeros(n),np.zeros(n),np.zeros(n)
 row=_v82_quant_row(a,ar,s,rr,np.full(n,lo),np.full(n,-1.e6),float(area@current),out,lim,cap,'r4_open',requested_pressure=pp)
 if row is None:return base
 ss,rr,pn,dd,aa,vv,ll=row;Sx=min(ss,rr*float(area@cur)+(1-rr)*out);qn,Tn=q_from_flow(Z[0],B,aa,Sx)
 nat=(F+g*aa*min(ss,rr*float(area@current)+(1-rr)*out))/(1+g*aa)
 if np.any(nat<lo+.01) or np.max(np.abs(qn-opt['q'][0]))>1.e-4 or np.any(Tn>UA[0]+1.e-5):return base
 if N<=1:
  old=(F+g*a0*min(s0,r0*float(area@current)+(1-r0)*out))/(1+g*a0)
  if np.any(nat>np.maximum(hi+(float(cfg.get('r4_open_soft_K',.35))if soft else .03),old)):return base
  if soft:
   w=W[N-1]/max(float(W[N-1].sum()),1.e-12);ov=np.maximum(0.,nat-hi+np.minimum(sig,.12));baseov=np.maximum(0.,old-hi+np.minimum(sig,.12))
   if float(w@(ov-baseov))>float(cfg.get('r4_open_risk_budget',.04)):return base
 if on0 and np.max(np.abs(aa-a0))<1.e-7 and abs(ss-s0)<1.e-7 and abs(rr-r0)<1.e-7 and abs(pn-p0)<1.e-7:return base
 d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
 for z0,dd0 in zip(u['zones'],dd):c[z0['damper']]=2*dd0-1
 C['r4_open_on']+=1;C['r4_open_saving']+=saving
 return aa,aa*min(ss,rr*float(area@current)+(1-rr)*out),vv
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('r4_open',False):
   try:return _r4_open(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['r4_open_error']+=1
  return b


# Freeze EXACT winning configuration (no teacher, no ROM or oracle).
V83_CONFIG = {'enabled': False, 'prior': True, 'prior_v77': False, 'prior_state': True, 'positive_only': False, 'state_scale': 1.0, 'coast': True, 'coast_pmax': 0.15, 'coast_max_K': 0.35, 'coast_recovery': 0.8, 'release': True, 'relaxed': True, 'pocc_max': 0.15, 'max_relax_K': 0.4, 'recovery_weight': 0.5, 'event_strength': 1.0, 'pulse_sensitivity': 0.0, 'pulse_noise': 0.025, 'pulse_churn': 0.002, 'belief_mix': 0.03, 'pulse_blend': 0.65, 'phase_blend': True, 'pulse_blend_open': 0.35, 'pulse_blend_core': 0.65, 'pulse_blend_close': 0.9, 'pocc_max_open': 0.08, 'pocc_max_core': 0.08, 'pocc_max_close': 0.1, 'max_relax_K_open': 0.15, 'max_relax_K_core': 0.3, 'max_relax_K_close': 1.25, 'recovery_weight_open': 1.0, 'recovery_weight_core': 0.8, 'recovery_weight_close': 0.2, 'flow_enabled': True, 'flow_margin_enabled': True, 'flow_state_weight': 0.15, 'flow_gap_temp': 2.0, 'flow_confidence': True, 'flow_gap_min': 8.0, 'flow_heat_max': 0.4, 'flow_unconfirmed_p': 0.025, 'flow_unconfirmed_K': 0.08, 'r4_open': True, 'r4_open_model': 'native', 'r4_open_tail': 6, 'r4_open_margin': 0.04, 'r4_open_soft': True, 'r4_open_soft_K': 0.65, 'r4_open_risk_budget': 0.04, 'r4_open_risk_days': 1, 'r4_open_risk': 1.0, 'r4_open_floor': 0.1, 'r4_open_pressure': True}
V83_COUNT_MODEL = "pulse"
V84_HEAT_MODEL = "heat"
V83_PRIOR_MODEL = "opening_prior"
V84_ROM_MODEL = None
