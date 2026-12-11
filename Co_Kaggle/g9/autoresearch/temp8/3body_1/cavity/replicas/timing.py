from cold import *
def main(o):
 l=getlib(o);n=271;H=16.95;r=np.random.default_rng(9987);m=int(np.ceil(np.sqrt(n)));x,y=np.meshgrid(np.arange(m)-(m-1)/2,np.arange(m)-(m-1)/2);ids=r.permutation(m*m)[:n];q=np.c_[x.ravel()[ids],y.ravel()[ids],r.uniform(-.45,.45,n)];rec=[]
 for mode in [0,1,2]:
  times=[]
  for k in range(2):
   t=time.perf_counter();w,s,tr=kernel(l,q,H,mode,304,beta=.5 if mode==2 else .65,tol=0.);times.append(time.perf_counter()-t)
  rec.append(dict(n=n,mode=mode,iterations=304,times=times,extrapolated_12000_s=max(times)*12000/304,active_edges=int(s[8]),true_pairs_screened_each_check=n*(n-1)//2,first_pair_error=tr[0,1],best_pair_error=s[3]))
 (o/'scale_synthetic.json').write_text(json.dumps(rec,indent=2));print(rec)
if __name__=='__main__':main(Path(sys.argv[1]))
