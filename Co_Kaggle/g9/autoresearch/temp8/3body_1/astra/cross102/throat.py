from guard import *
def main():
 ret=[]
 for f in ['collar0.csv','collar1.csv']:
  rows=[[r[k] for k in ('x','y','angle')] for r in csv.DictReader(open(f))];parts=outer(rows[:82]);p=np.concatenate(parts);c=1535000;best=None
  for xnodes in ([c], [c,2550000],[c,2950000]):
   for bias in [0,150000,-150000,350000,-350000]:
    d=np.array([abs(p[:,0]-v) for v in xnodes]+[abs(p[:,1]-c)+bias]);ids=d.argmin(0);zs=[]
    for i in range(len(xnodes)+1):
     if (ids==i).any():zs.extend(strips(p[ids==i],1 if i<len(xnodes) else 0))
    if best is None or len(zs)<len(best):best=zs
  print(f,82+len(best),flush=True);ret.append(dict(f=f,ub=82+len(best),cover=best))
 pathlib.Path('throat.json').write_text(json.dumps(ret,indent=2)+'\n')
if __name__=='__main__':main()
