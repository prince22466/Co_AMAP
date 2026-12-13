from guard import *
from distance import ac
def main():
 ret=[]
 for r in json.load(open('throat.json')):
  f=r['f'];rows=[[v[k] for k in ('x','y','angle')] for v in csv.DictReader(open(f))];p=np.concatenate(outer(rows[:82]));ds=[]; covered=np.zeros(len(p),bool)
  for b in np.array(r['cover']):
   assert np.sum((b[2:]-b[:2])**2)<S*S; covered |= ((p-H//2>=b[:2])&(p+H//2<=b[2:])).all(1);take=p[((p+H//2>=b[:2])&(p-H//2<=b[2:])).all(1)];ds.append(np.c_[np.maximum(take-H//2,b[:2]),np.minimum(take+H//2,b[2:])])
  assert covered.all() and len(ds)==20;ok,trace=ac(ds);ret.append(dict(f=f,joint_support=ok,last=trace[-1],ub=r['ub']-int(not ok)));print(ret[-1],flush=True)
 pathlib.Path('support.json').write_text(json.dumps(ret,indent=2)+'\n')
if __name__=='__main__':main()
