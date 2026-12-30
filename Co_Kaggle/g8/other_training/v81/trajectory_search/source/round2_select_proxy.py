import json,sys,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('plans');p.add_argument('scores');p.add_argument('output');p.add_argument('--top',type=int,default=5);p.add_argument('--tail',type=int,default=2);a=p.parse_args();plans=json.load(open(a.plans));scores=sorted(json.load(open(a.scores)),key=lambda q:q['proxy_loss']);pick=scores[:a.top];
# Include representative middle and poor trajectories to calibrate proxy tails.
if len(scores)>a.top and a.tail:pick.extend(scores[i]for i in [len(scores)//2,len(scores)-1][:a.tail]);ids=list(dict.fromkeys(q['id']for q in pick));lookup={q['id']:q for q in plans};Path(a.output).write_text(json.dumps([lookup[k]for k in ids]));print('selected',len(ids),'from',len(scores),'proxy min',scores[0]['proxy_loss'],'best',scores[0]['id'])
