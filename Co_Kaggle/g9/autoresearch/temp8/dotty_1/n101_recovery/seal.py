"""Export only the n102 fixture from byte-pinned S13; optimizer never opens S13."""
from argparse import ArgumentParser
import csv,hashlib
from pathlib import Path
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n318_campaign.projection import PIN

def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args()
    assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
    for n,r in groups(z.baseline):
        if n!=102:continue
        with z.out.open('w')as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(('id','n','square_id','x','y','angle'))
            for i,v in enumerate(r):w.writerow((n*(n-1)//2+i,n,i,*v))
        print(hashlib.sha256(z.out.read_bytes()).hexdigest())
        return
    raise ValueError('Missing n102')
if __name__=='__main__':main()
