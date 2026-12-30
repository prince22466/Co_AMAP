"""Canonicalize only proved physically identical all-OFF prefix commands.
AHU OFF has zero effective static pressure; SAT setpoint ignored, normalized
recirculation clamped to 0.7. Preserve plant commands and reheat valves exactly.
This allows deterministic common-prefix simulator replay, not an approximation.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');a=p.parse_args();r=Path(__file__).parent;root=r.parent;m=json.load(open(root/'delayed/meta.json'));B=[json.loads(i)for i in open(root/'delayed/results/baseline.jsonl')][:864];C=np.array([i['action']['continuous_action']for i in B],np.float32);D=np.array([i['action']['discrete_action']for i in B],np.int32);reheat=np.array([v['reheat_valve_percentage_command']for v in m['zone_action_indices'].values()]);keep=np.r_[9,10,reheat];plans=json.load(open(a.input));prefixes=[]
for z in plans:
 c=np.array(z['raw_c'],np.float32);d=np.array(z['raw_d'],np.int32);identical=np.all(c==C,axis=1)&np.all(d==D,axis=1)
 alloff=np.all(d==0,axis=1)&np.all(D==0,axis=1);same_kept=np.all(c[:,keep]==C[:,keep],axis=1);same_rc=np.all(np.abs(np.clip((c[:,[2,5,8]]+1)/2,0,.7)-np.clip((C[:,[2,5,8]]+1)/2,0,.7))<1e-8,axis=1);can=identical|(alloff&same_kept&same_rc);bad=np.flatnonzero(~can);k=min(287,int(bad[0])if len(bad)else 864);prefixes.append(k)
 # Preserve all non-prefix decisions. User sees the actually replayed buffer.
 c[:k]=C[:k];d[:k]=D[:k];z['raw_c']=c.tolist();z['raw_d']=d.tolist();z['canonical_equivalent_prefix']=k
prefix=min(prefixes,default=0);Path(a.output).write_text(json.dumps(plans));print(prefix)
