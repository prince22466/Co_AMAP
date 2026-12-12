"""Stronger holdout embargo, permitting arbitrary rigid frame inclination as well as D4."""
from data import *
from transfer_patch import verify,group
def arbitrary(a,b):
 # Vectors from each candidate anchor to EVERY other center are carried by a rigid map.
 # Match at every exact x/y/angle anchor in either handedness and all 4 equivalent
 # orientations; permit .07 displacement and .030 bearing mismatch for other labels.
 # Require both a resolved oblique core (in the HOLDOUT wall frame) and a nontrivial total.
 # Check all transformed-lower-center correspondences simultaneously.
 b,_=align(b);a,_=align(a);qb=cKDTree(b[:,:2]);holdtilt=ad(b[:,2])>.033;best=(0,0,0)
 # An embargoed core has an oblique holdout member. Anchor to each such member, with every possible lower tile.
 for k in (0,4):
  aa=iso(a,k);p=aa[:,:2];al=aa[:,2];N=len(a)
  for j in np.flatnonzero(holdtilt):
   for rot90 in range(4):
    ph=b[j,2]-al+rot90*P/2;c=np.cos(ph)[:,None];s=np.sin(ph)[:,None];diff=p[None,:,:]-p[:,None,:];T=np.stack([c*diff[:,:,0]-s*diff[:,:,1]+b[j,0],s*diff[:,:,0]+c*diff[:,:,1]+b[j,1]],axis=2);d,nb=qb.query(T);ok=(d<.07)&(ad(al[None,:]+ph[:,None]-b[nb,2])<.030);allhits=ok.sum(1);tilted=(ok&holdtilt[nb]).sum(1);forbid=((allhits>=max(4,.68*N))&(tilted>=3))|((allhits>=9)&(tilted>=4))|(tilted>=5);t=forbid.any()
    z=int((tilted+allhits/(2*N)).argmax())
    if (tilted[z],allhits[z])>best[:2]:best=(int(tilted[z]),int(allhits[z]),0)
    if t:
     ix=int(np.flatnonzero(forbid)[0]);return True,dict(total=int(allhits[ix]),oblique=int(tilted[ix]),at_least_68pct=bool(allhits[ix]>=.68*N),matched_nine_with_four_oblique=bool(allhits[ix]>=9 and tilted[ix]>=4),five_oblique=bool(tilted[ix]>=5))
 return False,dict(largest_oblique=best[0],total_at_that_registration=best[1])
def main(base,o):
 a=json.loads((o/'audit.json').read_text());h=readgroups(base/'s13.csv',50,53);blocked=[];trained=[];groups={};notes={};verified={}
 # Look for leakage across ALL 49 distinct geometries, not only the 18 family representatives.
 # If any member of a train family leaks, drop the whole family.
 for f in a['families']:
  ban=[]
  for key in f['members']:
   tag,n=key.split(':');n=int(n);q=readgroups(base/(tag+'.csv'),n,n)[n];notes[key]={}
   for nn in (50,53):
    hit,why=arbitrary(q,h[nn]);notes[key][str(nn)]={'hit':hit,**why}
    if hit:ban.append([key,nn,why])
  if ban:blocked.append(dict(family=f['representative'],hits=ban))
  else:
   key=f['representative'];tag,n=key.split(':');n=int(n);raw=group(base/(tag+'.csv'),n);verified[key]=verify(raw,n);assert all(r['reason']=='ok' for r in verified[key].values())
   trained.append(key);groups[key.replace(':','_')]=readgroups(base/(tag+'.csv'),n,n)[n]
 surviving=sum(len(f['members']) for f in a['families'] if f['representative'] in trained)
 v=dict(algorithm='arbitrary global rotation/reflection and arbitrary translation; anchor all lower tiles to every tilted holdout center; embargo a whole lower family on any member',tested_unique=a['unique_count'],surviving_distinct_templates=surviving,surviving_family_reps=len(trained),eligible=surviving>=6 and len(trained)>=4,representatives=trained,lower_source_v20=verified,blocked_families=blocked,all_comparisons=notes)
 np.savez(o/'training_only.npz',**groups);(o/'embargo.json').write_text(json.dumps(v,indent=2));print({k:v[k] for k in ['surviving_distinct_templates','surviving_family_reps','eligible','representatives']})
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
