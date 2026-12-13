from go import *
def planted(out):
 a=np.arctan2(20,21);M=frame(a);u=M[0]*(1+2e-6);v=M[1]*(1+2e-6)
 tilts=np.array([[0,0,a],[*u,a],[*v,a]]);ax=np.array([[0,-1.2074,0.]])
 pat=np.r_[tilts,ax];ctx=np.array([[*(u+v),a],[1.252,1.900,0.]]);h=np.r_[ctx,pat[[0,1,3]]]
 old,oldb,oc=guard(h);sc,nb,ck=guard(np.r_[ctx,pat]);assert old and sc
 vv=verts(pat).reshape(-1,2);hu=vv[ConvexHull(vv).vertices];strict=xmax_overlap(pat,h).any(0);ch=hullconf(hu,h)
 assert strict[:2].sum()==0 and ch[:2].sum()>=1 and strict.sum()==3
 # Distinct registration landmarks: both appear in the receiver; one lies in a genuine concave recess of motif.
 assert np.linalg.norm(ctx[0,:2]-ctx[1,:2])<1.85
 (out/'fixture_host5.csv').write_bytes(oldb);(out/'fixture_result6.csv').write_bytes(nb)
 return dict(host=5,donor_patch=4,removed_receiver=3,out_count=6,true_motif_keeps_both_anchors=True,hull_blocks_protected_anchors=ch[:2].sum().item(),anchor_distance=float(np.linalg.norm(ctx[0,:2]-ctx[1,:2])),source_v20=oc,full_v20=ck,exact6_sha=hashlib.sha256(nb).hexdigest())
def check(src,out):
 res=json.loads((out/'results.json').read_text());ans=planted(out);dd=read(src,[104,105,170,103,102,101]);host=align(dd[104]);seen=set();rr=[]
 for key in ['any_witness','nonidentity']:
  for arm,row in enumerate(res[key]):
   for entry in row:
    if entry['sha'] in seen:continue
    seen.add(entry['sha']);bb=(out/entry['file']).read_bytes();assert verify(bb,entry['n'])==entry['v20'] and hashlib.sha256(bb).hexdigest()==entry['sha']
    mt=entry['details'];don=align(dd[mt['donor']]);a,b=mt['donor_anchors'];aa,ab=mt['host_anchors'];md=normframe(don,a,b);mh=normframe(host,aa,ab);local=geom(don,md,don[a,:2]);pa=geom(local[mt['donor_indices']],mh.T,np.zeros(2));vh=(host[ab,:2]-host[aa,:2])@mh;pa[:,:2]+=host[aa,:2]+(vh-local[b,:2])@mh.T/2
    v=verts(pa).reshape(-1,2);hu=v[ConvexHull(v).vertices];cl=hullconf(hu,host);un=xmax_overlap(pa,host).any(0);assert np.all(~un|cl);drop=np.flatnonzero([cl,un][arm]);assert drop.tolist()==mt['removed_ids'];assert not any(k in drop for k in (aa,ab))
    q=np.r_[np.delete(host,drop,axis=0),pa];assert len(q)==entry['n']
    raw=serialize(align(q));ck=verify(raw,len(q));u=max(DD(t['side']) for t in ck.values()) if all(t['reason']=='ok' for t in ck.values()) else None
    own=verify(group(src,len(q)),len(q)) if len(q) in dd else None
    rr.append(dict(arm=arm,source=key,n=len(q),unchecked_guard_removed_side=str(u) if u else None,guard_removed_reasons={k:v['reason'] for k,v in ck.items()},guarded_delta_vs_actual_own_size=None if not own else str(DD(entry['v20']['decimal']['side'])-DD(own['decimal']['side'])),hull_removes=int(cl.sum()),true_removes=int(un.sum()),s13_incumbent_at_count=(own['decimal']['side'] if own else None)))
 sb=verify(group(src,104),104)
 s=dict(controls=ans,exact_host_s13=sb,checks=rr,checked_source_cardinalities=len({r[0] for r in json.loads((out/'donor_cases.json').read_text())}),same_box_tol=1e-6,manual_baseline='Identity replacement can preserve original accepted S13 n104 raw coordinates exactly; guarded saved witness is slightly wider. No 105 at even the looser strict-S13 threshold.')
 (out/'checks.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
if __name__=='__main__':check(*map(Path,sys.argv[1:3]))
