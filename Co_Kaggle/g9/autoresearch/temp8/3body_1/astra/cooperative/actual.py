from coop import *
def attempt(n,L,idx,secs=18):
 p=files(n,L);sites=placement_starts(p,L,5);site=sites[idx]
 out=dict(n=n,target_count=n+1,L=L,index=idx,site=site,sites=sites);print('starting',n,idx,site,flush=True)
 for name,m in [('frozen',(0.,0.)),('mobile',(.14,.46))]:
    row,w=solve(p,L,site,m,secs,enthalf=.95,minimum=.12);out[name]=row
    print(name,row,flush=True)
    if w is not None and row.get('v20'):
        # Store as an offer only after comparing against count-specific pinned incumbent at root.
        np.savetxt(f'verified_{n+1}_site{idx}.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.16g')
    Path(f'donor{n}_site{idx}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':attempt(int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
