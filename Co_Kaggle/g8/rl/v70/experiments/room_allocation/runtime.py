def event_logits(x,model):
    """Inference from a frozen shallow boosting model; no sklearn dependency."""
    score=np.full(len(x),float(model["base"]))
    idx=np.arange(len(x))
    for left,right,feature,threshold,value in model["trees"]:
        row=np.zeros(len(x),dtype=int)
        l=np.asarray(left);rr=np.asarray(right);ff=np.asarray(feature);th=np.asarray(threshold)
        while np.any(l[row]>=0):
            active=l[row]>=0;i=idx[active];q=row[active]
            row[active]=np.where(x[i,ff[q]]<=th[q],l[q],rr[q])
        score+=np.asarray(value)[row]
    return np.clip(score,-20,20)

def fuse_departure(evidence,logits,count):
    """Condition a probability of departure on observed aggregate headcount decrease.
    Multiple departures in the same room count at most once (conservative).
    'evidence' stores P(at least k local departures), not number of people.
    """
    if count<=0 or len(logits)<=count:return evidence
    # Offset log-odds until the expected number of rooms with a departure matches the
    # observed count. This is a soft count constraint, not hidden occupancy.
    lo,hi=-40.,40.
    for _ in range(24):
        mid=(lo+hi)*.5
        p=1./(1.+np.exp(-np.clip(logits+mid,-60,60)))
        if p.sum()>count:hi=mid
        else:lo=mid
    up=np.column_stack([np.ones(len(evidence)),evidence[:,:-1]])
    return (1.-p[:,None])*evidence + p[:,None]*up

class RoomDepartureBelief:
    def __init__(self):
        self.features=[];self.obs_peak=0.;self.evidence=None;self.clock=None;self.cap=0
    def step(self,actor,now,people,features,model):
        n=len(features)
        k=round(actor.ctx_hod*12)%288 if np.isfinite(actor.ctx_hod) else None
        if not now or k is None or (self.clock is not None and (k-self.clock)%288!=1) or not np.isfinite(people) or not 0<=people<=3*n or abs(people-round(people))>1.e-6 or not np.isfinite(features).all():
            self.__init__();return np.zeros(n)
        self.clock=k;self.obs_peak=max(self.obs_peak,people)
        # V68 already learns the likely room assignment bound. Conservatively start each
        # room at capacity, even if it had not actually filled in the morning.
        cap=int(actor._inferred_room_cap());cap=max(cap,int(np.ceil(self.obs_peak/n)))
        if self.evidence is None or self.cap!=cap or (self.features and people>self.features[-1][0,0]):
            self.evidence=np.zeros((n,cap));self.features.clear();self.cap=cap
        self.features.append(features)
        if len(self.features)>5:self.features.pop(0)
        if len(self.features)==5 and actor.departures is not None:
            dc=round(self.features[0][0,0]-self.features[1][0,0])
            if dc>0:
                x=departure_event_features(self.features)
                self.evidence=fuse_departure(self.evidence,event_logits(x,model),dc)
        return self.evidence[:,cap-1]

def room_f(actor,now,people):
    r=actor.response
    return np.column_stack(np.broadcast_arrays(people,actor.ctx_hod,now,r.innovation,r.last_delta,
        r.last_power,r.gain,r.memory,r.sigma,r.stable,r.last,r.pending[1],r.observed[1]))

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self.room_departures=RoomDepartureBelief()
        self.v70_room_count=0
    def targets(self,baseline,now,soon,people):
        low,high=super().targets(baseline,now,soon,people)
        if self.response is None: return low,high
        prob=self.room_departures.step(self,now,people,room_f(self,now,people),V70_DEPARTURE_MODEL)
        if now and people>0 and self.departures is not None:
            vacant=(prob>V70_VACANCY_Q)
            self.v70_room_count+=int(vacant.sum())
            return np.where(vacant,baseline.comfort[0]-self.vacant_widen_k,low),np.where(vacant,baseline.comfort[1]+self.vacant_widen_k,high)
        return low,high
