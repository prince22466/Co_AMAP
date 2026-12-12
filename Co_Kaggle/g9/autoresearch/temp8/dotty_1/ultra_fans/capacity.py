"""Exact rational line-comb dual capacity for independently moving mixed-bearing chambers."""
from fractions import Fraction as F
import argparse, itertools as it, math, json
from pathlib import Path
rt=F(math.isqrt(2*10**60),10**30);assert rt**2<2<(rt+F(1,10**30))**2
def uv(q):
 q=F(q);return (1-q*q)/(1+q*q),2*q/(1+q*q)
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def min_chord(arc,normal,h):
 # Fold relative bearing into [0,45deg]. Arcs used here are all narrower than 45deg.
 v,w=map(uv,arc);D=[(abs(dot(z,normal)),abs(cross(z,normal))) for z in [v,w]]
 vals=[(max(x,y),min(x,y)) for x,y in D]
 cmax=max(x for x,y in vals)
 if dot(v,normal)*dot(w,normal)<=0 or cross(v,normal)*cross(w,normal)<=0:cmax=F(1)
 if (D[0][0]-D[0][1])*(D[1][0]-D[1][1])<=0:
    g=2*(rt-h)
 else:
    c,s=min(vals)
    g=(c+s-h)/(c*s) if s else F(1)
 return min(1/cmax,g)
def width(p,x):
 hits=[]
 for u,v in zip(p,p[1:]+p[:1]):
    if min(u[0],v[0])<x<max(u[0],v[0]):
        hits.append(u[1]+(v[1]-u[1])*(x-u[0])/(v[0]-u[0]))
 return max(hits)-min(hits) if hits else F(0)
def cap(p,n,h):
    z=[(dot(x,n),cross(n,x)) for x in p];mi=min(x for x,y in z);ma=max(x for x,y in z);events=sorted({F(0),h,*[x%h for x,y in z]})
    values=[]
    for a,b in zip(events,events[1:]):
        if b<=a:continue
        eps=(b-a)/2**19
        for phase in [a+eps,b-eps]:
            # Exact generic phase. This is feasible dual, not an assertion of continuous optimum.
            lo=math.floor((mi-phase)/h);hi=math.ceil((ma-phase)/h)
            s=sum(width(z,phase+i*h) for i in range(lo,hi+1));values.append((s,phase))
    return min(values)
def polygon(A,B,split=None):
    if split is None:return [[(F(0),F(0)),(A,F(0)),(F(0),B)]]
    x=A*split;y=B*(1-split)
    return [[(F(0),F(0)),(x,F(0)),(x,y),(F(0),B)],[(x,F(0)),(A,F(0)),(x,y)]]
def the_bound(p,modes):
    combs=[]
    # Axes, moderate obliques, the 45-ish diagonal, and their perpendiculars, all unit rational normals.
    nn={(1,0),(0,1)}
    for q in map(F,['.08','.16','.24','.30','.36','.414','.5','-.08','-.16','-.24','-.30','-.36','-.414','-.5']):
        c,s=uv(q);nn.update([(c,s),(-s,c)])
    for n,h in it.product(sorted(nn),map(F,['1','.975','.95','.90','.85'])):
        B,pivot=cap(p,n,h);z=[min_chord(a,n,h) for a in modes]
        combs.append((B,z,n,h,pivot))
    area=abs(sum(cross(a,b) for a,b in zip(p,p[1:]+p[:1])))/2
    raw=int(area)
    axial=[v for v in combs if v[2] in [(1,0),(0,1)]]
    def upper(combs):
        for s in range(raw,-1,-1):
            ex=[(i,s-i) for i in range(s+1)] if len(modes)==2 else [(i,j,s-i-j) for i in range(s+1) for j in range(s-i+1)] if len(modes)==3 else [(s,)]
            for count in ex:
                if all(dot(z,count)<=B for B,z,*_ in combs):return s
    def support(combs,r):
        return [(str(B),[str(k) for k in z],list(map(str,n)),str(h),str(piv)) for B,z,n,h,piv in combs if B<(r+1)*max(z)]
    all_=upper(combs);axis=upper(axial);individual=min(int(B/min(z)) for B,z,*_ in combs)
    return dict(area_upper=raw,axial_inventory_bound=axis,one_probe_family_bound=min(raw,individual),joint_axis_oblique_bound=all_,supporting_duals=support(combs,all_))
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);z=a.parse_args()
 # Includes any orientation in one of the represented angle arcs, not just exact angles at their middles.
 modes=[(F('-.043'),F('.043')),(F('.145'),F('.247')),(F('-.247'),F('-.145'))]
 # +-4.92 deg or between about 16.5 and 27.75 deg from an axis.
 C=the_bound(polygon(F('4.01'),F('4.01'))[0],[(F(0),F(0))]);assert C['joint_axis_oblique_bound']>=6,C
 data=[]
 for A in map(F,['12.38','11.97','11.95','11.1','10.90','10.77','10.15','9.44','9.36','9.11','8.40','7.60','6.49']):
  L=F('12.98');B=L-A;m=math.isqrt(int(A*A+B*B));r=math.ceil((157-m*m)/4)
  for t in [None,F('.35'),F('.57')]:
   Z=[the_bound(p,modes) for p in polygon(A,B,t)]
   data.append(dict(A=float(A),B=float(B),ownership_cut=float(t) if t else None,core=m,needed_per_fan=r,
     axial_bound=m*m+4*sum(d['axial_inventory_bound'] for d in Z),joint_bound=m*m+4*sum(d['joint_axis_oblique_bound'] for d in Z),pieces=Z))
 ans=dict(positive_control=C,orientation_modes=[[str(x) for x in q] for q in modes],results=data)
 z.out.write_text(json.dumps(ans,indent=2))
 print('whole template',[(x['A'],x['axial_bound'],x['joint_bound'])for x in data if x['ownership_cut'] is None])
 print('strict reductions',sum(x['joint_bound']<x['axial_bound'] for x in data),'maximum joint cap',max(x['joint_bound'] for x in data))
if __name__=='__main__':main()
