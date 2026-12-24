"""Fit signed count-change observation likelihood on past-aligned event labels."""
import numpy as np
from sklearn.neural_network import MLPClassifier
from occupancy_model import softmax
from event_filter import LearnedEventFilter

def event_data(train,K):
    masks=[];labels=[];sizes=[]
    for e in train:
        y=e['event_delta']+K
        mask=e['event_valid']&e['event_support']&(y>=0)&(y<=2*K)
        active=(e['total']>0)|(e['lag_total']>0)|np.any(e['event_delta']!=0,axis=1)
        mask &= active[:,None];masks.append(mask);labels.append(y);sizes.append(int(mask.sum()))
    N=sum(sizes);assert N
    x=np.empty((N,train[0]['event_x'].shape[-1]),np.float32);y=np.empty(N,np.int32);w=np.empty(N,float);i=0
    for e,m,label,n in zip(train,masks,labels,sizes):
        if not n:continue
        j=i+n;x[i:j]=e['event_x'][m];y[i:j]=label[m];w[i:j]=1./n;i=j
    freq=np.bincount(y,weights=w,minlength=2*K+1)+.0001
    # Inverse square-root weighting keeps the very rare event gradients visible.
    # Record the weighted empirical class prior and divide it out of the neural
    # posterior before using the latter as an observation likelihood.
    w*=1./np.sqrt(freq[y]);w*=len(w)/w.sum()
    prior=np.bincount(y,weights=w,minlength=2*K+1)+.5
    return x,y,w,prior/prior.sum(),np.bincount(y,minlength=2*K+1)
def network_logits(net,x,K):
    # This K is maximum room count; outputs are shifted signed event classes.
    from train import raw_logits
    return raw_logits(net,x,2*K)
def macro_event_nll(net,episodes,K):
    scores=[]
    for e in episodes:
        q=softmax(network_logits(net,e['event_x'],K));y=e['event_delta']+K
        mask=e['event_valid']&e['event_support']&(y>=0)&(y<=2*K)
        active=(e['total']>0)|(e['lag_total']>0)|np.any(e['event_delta']!=0,axis=1)
        mask&=active[:,None]
        valid_classes=np.unique(y[mask]);terms=[]
        for k in valid_classes:
            sel=mask&(y==k);terms.append(float(-np.log(np.maximum(q[...,k][sel],1e-12)).mean()))
        scores.append(float(np.mean(terms)))
    return float(np.mean(scores))
def train_likelihood(train,val,K,epochs,seed):
    x,y,w,prior,count=event_data(train,K);sx=np.zeros(x.shape[1],float);sx2=np.zeros_like(sx)
    for i in range(0,len(x),4096):
        q=x[i:i+4096].astype(float);sx+=q.sum(0);sx2+=np.square(q).sum(0)
    mean=sx/len(x);sd=np.sqrt(np.maximum(0.,sx2/len(x)-mean**2));sd=np.where(sd>1e-5,sd,1.)
    x-=mean.astype(np.float32);x/=sd.astype(np.float32);np.clip(x,-8.,8.,out=x)
    model=MLPClassifier(hidden_layer_sizes=(24,12),activation='relu',solver='adam',alpha=1e-4,batch_size=1024,learning_rate_init=.002,random_state=seed,max_iter=1,shuffle=True)
    best=None;history=[]
    print('train event likelihood',flush=True)
    for ep in range(epochs):
        model.partial_fit(x,y,sample_weight=w,classes=np.arange(2*K+1))
        net={'classes':model.classes_.astype(int).tolist(),'mean':mean.tolist(),'scale':sd.tolist(),'weights':[v.tolist() for v in model.coefs_],'biases':[v.tolist() for v in model.intercepts_]}
        score=macro_event_nll(net,val,K);history.append(score);print(f'event likelihood epoch={ep+1} calibration_macro_NLL={score:.6f}',flush=True)
        if best is None or score<best[0]:best=(score,net,ep+1)
    return best[1],prior,{'epochs':epochs,'selected_epoch':best[2],'calibration_macro_event_nll_history':history,
           'signed_event_classes':list(range(-K,K+1)),'training_event_counts':count.tolist(),'training_examples':len(y),'feature_dim':x.shape[1],
           'architecture':[x.shape[1],24,12,2*K+1]}
def future_transition(train,K):
    c=np.full((3,K+1,K+1),.5)
    for e in train:
        for t in range(e['T']):
            if not np.isfinite(e['total'][t]):continue
            d=e['total'][t]-e['lag_total'][t]
            di=0 if d<-.5 else 2 if d>.5 else 1
            prev=e['now'][t];future=e['future'][t]
            ok=e['now_valid'][t]&e['future_valid'][t]&(prev<=K)&(future<=K)
            np.add.at(c[di],(prev[ok],future[ok]),1.)
    return (c/c.sum(axis=-1,keepdims=True)).tolist()
def evaluate_event(art,episodes,K,logits=None,direct_future=None):
    if logits is None:logits=[network_logits(art['network'],e['event_x'],K) for e in episodes]
    p0=[];p1=[];flags=[]
    strength=float(art['likelihood_strength']);prior=np.array(art['weighted_event_prior'],float)
    for j,(e,z) in enumerate(zip(episodes,logits)):
        model=LearnedEventFilter(art);q0=[];q1=[];ff=[]
        like=softmax(strength*(z-np.log(np.maximum(prior,1e-12))))
        like=np.where(e['event_support'][...,None],like,1./like.shape[-1])
        for t in range(e['T']):
            now,fut,ok=model.step_likelihood(like[t],e['total'][t],reset=t==0)
            q0.append(now);q1.append(fut);ff.append(ok)
        q0=np.stack(q0);q1=np.stack(q1)
        if direct_future is not None:
            b=float(art.get('future_direct_mix',0.));q1=(1.-b)*q1+b*direct_future[j]
        p0.append(q0);p1.append(q1);flags.append(np.asarray(ff,bool))
    return p0,p1,flags
def fit_event(train,val,trans,K,epochs,seed,direct_future_art,direct_future_val):
    from train import nll,val_mask
    net,prior,h=train_likelihood(train,val,K,epochs,seed)
    art={'K':K,'network':net,'weighted_event_prior':prior.tolist(),'transition':trans,
         'future_transition':future_transition(train,K),'training':h,'likelihood_strength':0.,'future_direct_mix':0.,'future_direct':direct_future_art}
    logits=[network_logits(net,e['event_x'],K) for e in val]
    best=None;curve=[]
    for strength in (0.,.25,.5,1.,1.5):
        art['likelihood_strength']=strength;p0,p1,ff=evaluate_event(art,val,K,logits)
        score=float(np.mean([nll(q,np.minimum(e['now'],K),val_mask(e,'now',K)) for q,e in zip(p0,val)]))
        curve.append({'strength':strength,'now_NLL':score})
        print(f'event Bayes calibration strength={strength:.2f} now_NLL={score:.6f}',flush=True)
        if best is None or score<best[0]:best=(score,strength,p0,p1,ff)
    score,strength,p0,p1,ff=best;art['likelihood_strength']=strength;art['calibration_strength_curve']=curve;art['validation_now_NLL']=score
    best=None;curve=[]
    for beta in (0.,.25,.5,.75,1.):
        q=[(1.-beta)*a+beta*b for a,b in zip(p1,direct_future_val)]
        score=float(np.mean([nll(qi,np.minimum(e['future'],K),val_mask(e,'future',K)) for qi,e in zip(q,val)]))
        curve.append({'direct_mix':beta,'action_NLL':score})
        if best is None or score<best[0]:best=(score,beta,q)
    score,beta,p1=best;art['future_direct_mix']=beta;art['calibration_future_mix_curve']=curve;art['validation_action_NLL']=score
    return art,p0,p1,ff
