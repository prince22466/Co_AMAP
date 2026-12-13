"""Independent vectorized recheck of all 2^22 words using the sealed interval table."""
from pathlib import Path
import hashlib,numpy as np,json
reg=json.load(open('receipt.json'))['screens']['interval'];p=Path('interval_lookup.txt');assert hashlib.sha256(p.read_bytes()).hexdigest()==reg['lookup_sha256'];it=iter(p.read_text().splitlines());base,n=map(int,next(it).split());z=np.arange(1<<n,dtype=np.int32);ok=np.ones(len(z),bool)
for v in map(int,Path('interval_bans.txt').read_text().split()):ok&=(z&v)!=v
mask=z[ok];score=np.repeat(base,len(mask));
for bit in range(n):score+=(mask>>bit)&1
for line in it:
 k,count,*indices=map(int,line.split());caps=np.array(list(map(int,next(it).split())));assert len(indices)==count and len(caps)==2**count;loc=sum(((mask>>bit)&1)<<i for i,bit in enumerate(indices));score+=caps[loc]
vals,counts=np.unique(score,return_counts=True);h={str(v):int(c) for v,c in zip(vals,counts)};h['0']=len(z)-len(mask);assert h==reg['h'];print(len(mask),score.max(),h['166'])
