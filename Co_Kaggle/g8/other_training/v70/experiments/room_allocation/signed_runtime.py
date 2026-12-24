class RoomHeadcountBelief:
    """Track room-count probability mass from public aggregate entry/exit and thermal pulses.
    Requires a witnessed recent empty building. Never relax a room during active arrivals;
    unlabeled late observations and mixed-direction changes fail closed.
    """
    def __init__(self):
        self.features=[];self.P=None;self.clock=None;self.seen_zero=False;self.dropped=False
        self.last_people=None
    def step(self,actor,now,people,features,model):
        n=len(features); clock=round(actor.ctx_hod*12)%288 if np.isfinite(actor.ctx_hod) else None
        if clock is None or (self.clock is not None and (clock-self.clock)%288!=1) or not np.isfinite(people) or not 0<=people<=3*n or abs(people-round(people))>1.e-6 or not np.isfinite(features).all():
            self.__init__();return np.zeros(n)
        self.clock=clock
        if not now or people==0:
            self.P=np.zeros((n,4));self.P[:,0]=1;self.seen_zero=(people==0)
            self.features=(self.features+[features])[-5:] if self.seen_zero else []
            self.dropped=False;self.last_people=people;return np.zeros(n)
        if not self.seen_zero or self.P is None:return np.zeros(n)
        if self.last_people is not None and people>self.last_people and self.dropped: # arrival after departure means occupancy regime uncertain
            self.__init__();return np.zeros(n)
        self.last_people=people
        self.features=(self.features+[features])[-5:]
        if len(self.features)<5:return np.zeros(n)
        change=round(self.features[1][0,0]-self.features[0][0,0])
        if change!=0:
            if abs(change)>=n:
                self.__init__();return np.zeros(n)
            logits=event_logits(signed_x(self.features,change),model)
            # P(room contributed to event | aggregate change). A small irreducible
            # classification floor, if needed, must be learned from development, not IDs.
            if change<0:
                avail=1-self.P[:,0]
                self.dropped=True
            else:
                avail=1-self.P[:,-1]
            logits+=np.log(np.maximum(1e-8,avail))
            prob=fuse_departure(np.zeros((n,1)),logits,abs(change))[:,0]
            prev=self.P.copy()
            if change>0:
                self.P[:,0]*=1-prob
                self.P[:,1:-1]=prev[:,1:-1]*(1-prob[:,None])+prev[:,:-2]*prob[:,None]
                self.P[:,-1]+=prev[:,-2]*prob
            else:
                # A departure implies previously occupied. Factor the mass by
                # P(departure | not empty), not P(departure) twice.
                cond=np.minimum(1,prob/np.maximum(1e-8,avail))
                self.P[:,0]+=prev[:,1]*cond
                self.P[:,1:-1]=prev[:,1:-1]*(1-cond[:,None])+prev[:,2:]*cond[:,None]
                self.P[:,-1]*=1-cond
        # The state is stale for the last three aggregate updates. Positive arrivals
        # after the counted departure are handled above; failed parity returns zero.
        vacancy=np.clip(self.P[:,0],0,1)
        if not self.dropped or actor.departures is None or np.any(~np.isfinite(vacancy)):return np.zeros(n)
        return vacancy
