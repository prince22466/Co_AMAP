"""Pure V73 official-reward trajectory metrics reused from the verified V72/V73 evaluation core.
No simulator, policy, training, or acceptance data access on import.
Tail comparisons for V73 are exact: zero tolerance by default.
"""
import hashlib,json,math,struct
from pathlib import Path
import numpy as np
OPENING_STEPS=12
METRIC_KEYS=("energy","carbon","comfort")
def sha_bytes(b):return hashlib.sha256(b).hexdigest()

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def ensure(ok,msg):
    if not ok:raise ValueError(msg)

def read(p):return json.loads(Path(p).read_text())

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)

def fsum(values):return math.fsum(map(float,values))

def ratio(n,d):return n/d if d else None

def state_digest(meta):
    # Receipt aid only; no environment truth or model sees this serialization.
    z={}
    for k,v in meta.items():
        if isinstance(v,np.ndarray):z[k]={'shape':list(v.shape),'dtype':str(v.dtype),'sha256':sha_bytes(np.ascontiguousarray(v).tobytes())}
        else:z[k]=str(v)
    return sha_bytes(json.dumps(z,sort_keys=True).encode())

def tail_empty():return dict(occupied_room_steps=0,occupied_person_steps=0.,cold_steps=0,hot_steps=0,over_1K=0,over_2K=0,over_5K=0,worst_cold_K=0.,worst_hot_K=0.,degree_minutes=0.,person_degree_minutes=0.)

def add_tail(s,n,c,h):
    if n<=0:return
    d=max(c,h);s['occupied_room_steps']+=1;s['occupied_person_steps']+=n;s['cold_steps']+=int(c>0);s['hot_steps']+=int(h>0);s['over_1K']+=int(d>1);s['over_2K']+=int(d>2);s['over_5K']+=int(d>5);s['worst_cold_K']=max(s['worst_cold_K'],c);s['worst_hot_K']=max(s['worst_hot_K'],h);s['degree_minutes']+=5*d;s['person_degree_minutes']+=5*n*d

def zero_terms():return dict.fromkeys(METRIC_KEYS,0.)

class TrajectoryMetrics:
    """All metrics derived from actual official RewardInfo after emitted action."""
    def __init__(self):
        self.all=tail_empty();self.opening=tail_empty();self.by_room={};self.opening_by_room={};self.episodes=[];self.occupied_prev=False;self.vacant_steps=0;self.opened_day=None;self.active=None;self.initial_occupied=None;self.zone_names=None
        self.sums=zero_terms();self.occ_hash=hashlib.sha256();self.reward_hash=hashlib.sha256();self.action_hash=hashlib.sha256()
    def update(self,step,day,stamp,act_sha,rew,terms,zones):
        self.action_hash.update(bytes.fromhex(act_sha));self.reward_hash.update(struct.pack('!dddd',float(rew),*(float(terms[k]) for k in METRIC_KEYS)))
        self.occ_hash.update(stamp.encode()+b'\0');names=sorted(zones);self.zone_names=names if self.zone_names is None else self.zone_names;ensure(self.zone_names==names,'room set changed')
        for k in METRIC_KEYS:self.sums[k]+=terms[k]
        occ=[];row=tail_empty()
        for z in names:
            n,t,lo,hi=zones[z];ensure(all(map(math.isfinite,(n,t,lo,hi))) and n>=0 and lo<=hi,'nonfinite or invalid actual room/reward labels')
            self.occ_hash.update(z.encode()+b'\0'+struct.pack('!d',n))
            if n>0:
                c=max(0.,lo-t);h=max(0.,t-hi);occ.append((z,n,c,h));add_tail(row,n,c,h);add_tail(self.all,n,c,h);add_tail(self.by_room.setdefault(z,tail_empty()),n,c,h)
        if step==0:self.initial_occupied=bool(occ)
        # An opening is first actual occupied tick of a local day after >=60
        # recorded empty minutes. Initial occupied windows without preceding
        # vacancy are left censored, not falsely labeled an opening.
        if occ and self.vacant_steps>=OPENING_STEPS and self.opened_day!=day:
            self.opened_day=day;self.active={'day':str(day),'start_step':int(step),'start_reward_end':str(stamp),'actual_steps_recorded':0,'loss_terms_sum':zero_terms(),'tail':tail_empty(),'by_room':{}};self.episodes.append(self.active)
        opening_active=self.active is not None and self.active['actual_steps_recorded']<OPENING_STEPS
        if opening_active:
            self.active['actual_steps_recorded']+=1
            for k in METRIC_KEYS:self.active['loss_terms_sum'][k]+=terms[k]
            for z,n,c,h in occ:
                add_tail(self.opening,n,c,h);add_tail(self.active['tail'],n,c,h);add_tail(self.opening_by_room.setdefault(z,tail_empty()),n,c,h);add_tail(self.active['by_room'].setdefault(z,tail_empty()),n,c,h)
            if self.active['actual_steps_recorded']==OPENING_STEPS:self.active=None
        self.vacant_steps=0 if occ else self.vacant_steps+1;self.occupied_prev=bool(occ)
        return row,opening_active
    def report(self,steps):
        return {'loss':fsum(self.sums.values())/steps,**{k:self.sums[k]/steps for k in METRIC_KEYS},'loss_components':{k:self.sums[k]/steps for k in METRIC_KEYS},'room_tail':self.all,'opening_tail':self.opening,'room_safety':{'all':self.all,'opening_hour':self.opening},'by_room':self.by_room,'opening_by_room':self.opening_by_room,'opening_windows':self.episodes,'complete_opening_windows':sum(x['actual_steps_recorded']==OPENING_STEPS for x in self.episodes),'censored_opening_windows':sum(x['actual_steps_recorded']<OPENING_STEPS for x in self.episodes),'initial_opening_left_censored':bool(self.initial_occupied),'occupancy_and_time_sha256':self.occ_hash.hexdigest(),'reward_sha256':self.reward_hash.hexdigest(),'action_sha256':self.action_hash.hexdigest()}

def tails_no_worse(a,b,tol=0.0):
    # b is baseline, a candidate. Require room excursions not worsened in each
    # case, both full-window and actual opening first hour. No count scaling.
    fields=('cold_steps','hot_steps','over_1K','over_2K','over_5K','worst_cold_K','worst_hot_K','degree_minutes','person_degree_minutes');fail=[]
    def cmp(label,aa,bb):
        for k in fields:
            av=float(aa[k]);bv=float(bb[k]);
            if av>bv+tol:fail.append({'scope':label,'metric':k,'candidate':av,'baseline':bv})
    for s in ('room_tail','opening_tail'):cmp(s,a[s],b[s])
    for s in ('by_room','opening_by_room'):
        ensure(set(a[s])==set(b[s]),f'occupied room identity mismatch {s}')
        for room,stats in a[s].items():cmp(f'{s}:{room}',stats,b[s][room])
    # Prospective bidirectional-margin research gate: no opening×room
    # regression hidden by aggregate room means or a different opening.
    ensure(len(a['opening_windows'])==len(b['opening_windows']),'actual opening count mismatch')
    for w0,w1 in zip(a['opening_windows'],b['opening_windows']):
        ensure((w0['day'],w0['start_step'],w0['actual_steps_recorded'])==(w1['day'],w1['start_step'],w1['actual_steps_recorded']),'actual opening identity mismatch')
        label='opening:'+w0['day']
        cmp(label,w0['tail'],w1['tail'])
        ensure(set(w0['by_room'])==set(w1['by_room']),'actual occupied opening room identity mismatch')
        for room,stats in w0['by_room'].items():cmp(label+':room:'+room,stats,w1['by_room'][room])
    return fail
