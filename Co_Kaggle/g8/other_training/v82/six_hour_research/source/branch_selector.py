"""Portable conservative local-neighbor ranker for measured recovery motifs.
Training labels are offline paired simulator effects. Runtime never receives
evaluation labels or trajectories. Transfer beyond calibration building
requires independent validation.
"""
import numpy as np
class BranchSelector:
    def __init__(self,model):
        self.tree_mode=model.get('type')=='leaf_ranker'
        if self.tree_mode:
            self.trees=model['trees'];self.min_gain=float(model.get('min_gain',.00015));self.cooldown=int(model.get('cooldown',36));self.max_peak=float(model.get('max_peak',.35));self.penalty=float(model.get('penalty',1.))
            return
        self.X=np.asarray(model['X'],float);self.Y=np.asarray(model['Y'],float)
        self.mode=np.asarray(model['mode']);self.K=np.asarray(model['K'],int)
        self.scale=np.asarray(model['scale'],float);self.variants=list(model['variants'])
        self.k=int(model.get('k',12));self.min_support=int(model.get('min_support',5))
        self.radius=float(model.get('radius',1.25));self.penalty=float(model.get('penalty',1.0))
        self.min_gain=float(model.get('min_gain',.00015));self.cooldown=int(model.get('cooldown',36))
        self.max_peak=float(model.get('max_peak',.35));self.weights=np.asarray(model.get('weights',np.ones(self.X.shape[1])),float)
        assert self.X.ndim==2 and self.Y.shape==(len(self.X),3) and np.isfinite(self.X).all() and np.isfinite(self.Y).all() and (self.scale>0).all()
    def predict(self,f):
        x=np.asarray(f,float)
        if self.tree_mode:
            if x.ndim!=1 or not np.isfinite(x).all():return {}
            out={}
            for t in self.trees:
                if x[0]!=t['phase'] or len(x)!=t['n_features']:continue
                node=0
                for _ in range(32):
                    j=t['feature'][node]
                    if j<0:break
                    node=t['left'][node] if x[j]<=t['threshold'][node] else t['right'][node]
                stat=t['leaves'].get(str(node))
                if stat is None or stat['peak']>self.max_peak or stat['comfort']>.00025:continue
                upper=stat['mean']+self.penalty*stat['stderr']
                out[(t['mode'],int(t['K']))]=dict(upper=float(upper),mean=stat['mean'],support=stat['n'],ess=stat['n'],win=stat['win'],peak=stat['peak'])
            return out
        if x.shape!=self.scale.shape or not np.isfinite(x).all():return {}
        dd=np.sqrt(np.average(((self.X-x)/self.scale)**2,axis=1,weights=self.weights))
        # Never borrow between scheduled preopening vs actual occupied phases.
        dd=np.where(self.X[:,0]==x[0],dd,np.inf)
        out={}
        for mode,K in self.variants:
            avail=np.flatnonzero((self.mode==mode)&(self.K==K)&(dd<=self.radius))
            if len(avail)<self.min_support:continue
            ix=avail[np.argsort(dd[avail])[:self.k]]
            w=np.exp(-dd[ix]**2/2);ess=float(w.sum()**2/np.dot(w,w));w/=w.sum()
            if ess<self.min_support-.5:continue
            # Delta total loss, positive additional comfort loss, peak extra.
            Y=self.Y[ix];mu=w@Y;var=w@((Y-mu)**2)
            upper=mu[0]+self.penalty*np.sqrt(max(0,var[0])/ess)
            # Guard on actual branch evidence; high harm rows cannot be
            # masked merely by energy gains in other anchors.
            peak=float(np.max(Y[:,2]))
            if peak>self.max_peak or mu[1]>.00025:continue
            win=float(w@(Y[:,0]<-1.e-7))
            out[(mode,int(K))]=dict(upper=float(upper),mean=float(mu[0]),support=len(ix),ess=ess,win=win,peak=peak)
        return out
    def choose(self,f):
        rows=self.predict(f)
        if not rows:return None
        mode=min(rows,key=lambda v:rows[v]['upper'])
        r=rows[mode]
        return mode if r['upper']<-self.min_gain and r['win']>=.55 else None
