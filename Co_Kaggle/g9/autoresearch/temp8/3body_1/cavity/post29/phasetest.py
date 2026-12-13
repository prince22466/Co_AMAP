"""Diagnostic-only common-bearing phase tightness; no coordinates saved/exported."""
from diagnose import *
def uniform(p):
    p=align(p);a=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    tilted=np.flatnonzero(abs(a)>np.deg2rad(5));same=lambda t:np.abs((a[tilted]-t+np.pi/4)%(np.pi/2)-np.pi/4)<np.deg2rad(.02)
    if not len(tilted):return {}
    t=max(a[tilted],key=lambda t:same(t).sum());ids=tilted[same(t)]
    co,si=np.cos(t),np.sin(t);cent=p[ids,:2]@np.array([[co,-si],[si,co]])
    # Minimize translated nearest-integer discrepancy in each coordinate over
    # every interval between wrapped-distance kinks; report only residuals.
    errors=[]
    for f in cent.T:
        ds=[]
        frac=np.sort(f%1)
        for k in range(len(f)):
            # An optimum can be unwrapped at a cut between consecutive
            # fractional coordinates. For that wrap assignment, mean is optimal.
            v=frac.copy();v[:k]+=1;ph=v.mean()%1
            r=(f-ph+.5)%1-.5;ds.append(np.sum(r*r))
        errors.append(min(ds)/len(f))
    i,j=np.triu_indices(len(ids),1);dual,h=separating_axes(p[ids],i,j)
    g=((p[ids][i,:2]-p[ids][j,:2])*dual).sum(1)-h
    diff=abs(cent[i]-cent[j]);tang=diff.min(1);touch=g<1e-5
    # Decompose the tilted network solely for the post-hoc diagnostic.
    I,J=np.triu_indices(len(p),1);U,H=separating_axes(p,I,J)
    touch_all=((p[I,:2]-p[J,:2])*U).sum(1)-H<1e-5
    main=np.isin(np.arange(len(p)),ids);alltilt=np.abs(a)>np.deg2rad(5);opp=alltilt&(a*t<0)
    cohorts={}
    for name,mask in [('main_similar',main),('other_same_sign',alltilt & ~opp & ~main),('other_opposite',opp & ~main)]:
        boundary=mask[I]^mask[J]; same=alltilt[I]&alltilt[J]
        heights=half(p[mask,2,None]);L=length(p)
        w=np.any(np.c_[p[mask,:2]-heights,L-p[mask,:2]-heights]<1e-5,axis=1)
        cohorts[name]=dict(n=int(mask.sum()),internal=int((mask[I]&mask[J]&touch_all).sum()),touch_other_tilt=int((boundary&same&touch_all).sum()),touch_axis=int((boundary&~same&touch_all).sum()),wall_tiles=int(w.sum()))
    return dict(cohorts=cohorts,count=len(ids),bearing_degrees=float(np.rad2deg(t)),common_lattice_nearest_site_rms=float(np.sqrt(sum(errors))),within_contacts=int(touch.sum()),
                tangentially_offset_contacts=int(np.sum(touch&(tang>.02)&(tang<.98))),near_full_face_contacts=int(np.sum(touch&(tang<=.02))),near_corner_contacts=int(np.sum(touch&(tang>=.98))))
if __name__=='__main__':
    src,blind,out=map(Path,sys.argv[1:4]);D=read(src,[28,29]);r=dict(donor=uniform(D[28]),target_diagnostic_only=uniform(D[29]),blind=uniform(read(blind,[29])[29]))
    out.write_text(json.dumps(r,indent=2));print(r)
