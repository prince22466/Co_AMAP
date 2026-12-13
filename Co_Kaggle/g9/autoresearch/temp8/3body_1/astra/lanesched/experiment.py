"""One trial per supplied seed; production does not use any S13 input."""
from main import search
from raw import gen
from scheduler import *
import argparse
def run(n,L,num=6):
 logs=[]; raws=[]; records={};d=Path('seeds');d.mkdir(exist_ok=True)
 for seed in range(1001,1001+num):
  desc,win=search(n,L,seed);desc['seed']=seed;logs.append(desc);ss=gen(n,L,seed,desc.get('tried',0),desc.get('starts',0)) if desc.get('starts')else[];raws.append(dict(seed=seed,sides=[e for e,_ in ss]))
  if ss:
   e,p=min(ss,key=lambda z:z[0]);win['raw']=(e,p,None)
  for a,(e,p,s) in win.items():
   f=d/f'n{n}_{a}_{seed}.csv';np.savetxt(f,p,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
   if e<records.get(a,1e9):
    records[a]=e;Path(f'n{n}_{a}.csv').write_bytes(f.read_bytes())
    if s:Path(f'n{n}_{a}_schedule.json').write_text(json.dumps(s))
  print(n,seed,{k:round(z[0],8)for k,z in win.items()},flush=True)
 Path(f'r{n}.json').write_text(json.dumps(logs,indent=2));Path(f'raw{n}.json').write_text(json.dumps(raws))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('n',type=int);p.add_argument('side',type=float);args=p.parse_args();run(args.n,args.side)
