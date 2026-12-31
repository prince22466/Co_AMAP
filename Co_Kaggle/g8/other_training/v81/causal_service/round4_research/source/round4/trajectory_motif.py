"""Development-only trajectory candidate codebook. No evaluator loss, timestamp,
room ID or future readings are consumed by generate(). Training labels are
retrospective associations, not matched-state counterfactual values.
"""
import numpy as np

class MotifGenerator:
    def __init__(self, feature, edits, outcome, scale):
        self.feature=np.asarray(feature,np.float32);self.edits=np.asarray(edits,np.float32)
        self.outcome=np.asarray(outcome,np.float32);self.scale=np.maximum(np.asarray(scale,np.float32),1e-4)
        assert len(self.feature)==len(self.edits)==len(self.outcome)
    def generate(self, state, k=8, neighbors=80, diversity=.015):
        # Only state (public/current) and frozen offline training artifacts.
        z=(self.feature-np.asarray(state,np.float32))/self.scale
        dist=np.mean(z*z,axis=1); ix=np.argsort(dist)[:min(neighbors,len(dist))]
        # Rank nearby examples by measured historical quality, but use diverse
        # exact exemplars rather than averaging incompatible run/off sequences.
        y=self.outcome[ix];rank=np.argsort(dist[ix]+.3*(y-y.min())/(np.std(y)+1e-5));chosen=[]
        for i in ix[rank]:
            v=self.edits[i]
            if not chosen or min(np.mean(np.abs(v-self.edits[j]))for j in chosen)>=diversity:chosen.append(int(i))
            if len(chosen)>=k:break
        return self.edits[chosen].copy()

def encode_order(c0,temp,ahu_rooms,dam):
    """Fixed within-block ranks: current native damper then observed temperature.
    Sort AHUs by current airflow proxy then temperature; never use room IDs."""
    groups=[]
    for i,rr in enumerate(ahu_rooms):
        rr=np.asarray(rr,int);order=np.lexsort((temp[rr],c0[dam[rr]]));groups.append((i,rr[order]))
    return sorted(groups,key=lambda g:(float(np.mean(c0[dam[g[1]]])),float(np.mean(temp[g[1]]))))

def pack_edit(c,d,rc,rd,order,dam):
    # 3 shared continuous + binary run + ten room-rank deltas per AHU.
    h=len(c);g=[]
    for i,rr in order:
        dd=c[:,dam[rr]]-rc[:,dam[rr]];grid=np.linspace(0,1,10)
        if len(rr)!=10:dd=np.stack([np.interp(grid,np.linspace(0,1,len(rr)),row)for row in dd])
        g.append(np.c_[c[:,3*i:3*i+3]-rc[:,3*i:3*i+3],d[:,i].astype(float)-rd[:,i],dd])
    return np.stack(g,axis=1).astype(np.float32)

def apply_edit(c,d,edit,order,dam):
    """Translate normalized edits to an incumbent PLANNED sequence (not actual
    future commands). Returns raw candidates, not dispatchable until screened
    by equipment/thermal/safety validator. Never mutates the incumbent."""
    c=np.asarray(c,float).copy();d=np.asarray(d,int).copy()
    for j,(i,rr) in enumerate(order):
        c[:,3*i:3*i+3]+=edit[:,j,:3];d[:,i]=np.clip(d[:,i]+np.rint(edit[:,j,3]).astype(int),0,1)
        v=edit[:,j,4:];v=np.stack([np.interp(np.linspace(0,1,len(rr)),np.linspace(0,1,v.shape[1]),row)for row in v])
        c[:,dam[rr]]+=v
    return np.clip(c,-1,1),d

class SharedAhuMotifs:
    """Model independent of number of AHUs. Every group shares the same
    normalized room-rank motif distribution and context encoder. Candidate
    assembly combines local edits and retains an unchanged native plan.
    Local labels are weak building-window associations, not causal credit."""
    def __init__(self, feature, edits, outcome, global_width=24,local_width=10):
        self.global_width=global_width;self.local_width=local_width
        feature=np.asarray(feature);edits=np.asarray(edits);n=edits.shape[2]
        x=np.concatenate([np.c_[feature[:,:global_width],feature[:,global_width+j*local_width:global_width+(j+1)*local_width]]for j in range(n)])
        e=np.concatenate([edits[:,:,j:j+1]for j in range(n)])
        self.gen=MotifGenerator(x,e,np.tile(outcome,n),np.maximum(x.std(0),.05))
    def generate(self, state, k=8):
        x=np.asarray(state);g=self.global_width;l=self.local_width;n=(len(x)-g)//l
        if n<1 or g+n*l!=len(x):raise ValueError('incompatible context')
        local=[self.gen.generate(np.r_[x[:g],x[g+j*l:g+(j+1)*l]],k=4,neighbors=160,diversity=.008)[:, :,0,:]for j in range(n)]
        H=local[0].shape[1];width=local[0].shape[2];zero=np.zeros((H,n,width),np.float32);candidates=[zero]
        alltop=np.stack([z[0]for z in local],axis=1);candidates.append(alltop)
        # Single unit modifications and joint unit modifications, then diverse
        # alternate exemplars. Keep number bounded regardless of building size.
        ranks=sorted(range(n),key=lambda j:-float(np.mean(np.abs(local[j][0]))))
        for rank in [0,1,2]:
            for j in ranks:
                if rank>=len(local[j]):continue
                q=zero.copy();q[:,j]=local[j][rank]
                if not any(np.allclose(q,p,atol=1.e-5)for p in candidates):candidates.append(q)
                if len(candidates)>=k:return np.stack(candidates)
        return np.stack(candidates)
