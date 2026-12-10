"""Use periodic square packings as starting points for closed containers."""

import argparse
import ctypes
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from autoresearch.common.polish import CLEARANCE, half_extent, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp5.balanced_sizes import SizePressure, signature
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import ROOT
from autoresearch.temp5.shear_search import propose, run


class PeriodicPressure(SizePressure):
    def __init__(self,path):
        super().__init__(path)
        self.periodic = self.library.packing_periodic_energy
        self.periodic.argtypes = [self.pointer,self.pointer,ctypes.c_int,ctypes.c_double,ctypes.c_double,
                                  self.pointer,self.pointer,self.pointer,self.pointer]
        self.periodic.restype = ctypes.c_double

    def evaluate_periodic(self, pose, sizes, box, walls, images):
        walls = np.asarray(walls,dtype=float)
        images = np.asarray(images,dtype=float)
        gradient = np.empty_like(pose)
        maximum = ctypes.c_double()
        def pointer(array):
            return array.ctypes.data_as(self.pointer)
        value = self.periodic(pointer(pose),pointer(sizes),len(sizes),box,CLEARANCE,
                              pointer(walls),pointer(images),pointer(gradient),ctypes.byref(maximum))
        return value,gradient,maximum.value

    def settle(self, pose, sizes, box, walls, images, iterations):
        walls = np.asarray(walls,dtype=float)
        images = np.asarray(images,dtype=float)
        def loss(state):
            return self.evaluate_periodic(state,sizes,box,walls,images)[:2]
        result = minimize(loss,np.ascontiguousarray(pose).ravel(),jac=True,method='L-BFGS-B',
                          options={'maxiter':iterations,'gtol':9e-11,'ftol':3e-15,'maxls':32})
        pose = result.x.reshape(-1,3)
        pose[:,:2] %= box
        return pose,int(result.nfev)


def lattice(a,b):
    count = a*a+b*b
    axis = np.arange(-a-b,a+b+1)
    i,j = np.meshgrid(axis,axis)
    coordinates = np.column_stack(((a*i-b*j).ravel()%count,(b*i+a*j).ravel()%count))
    points = np.unique(coordinates,axis=0)
    if len(points)!=count:
        raise ValueError(f'Expected {count} lattice representatives for {(a,b)}')
    return np.column_stack((points/math.sqrt(count),np.full(count,math.atan2(b,a))))


def penalties(axis, half, cuts, box):
    distance = abs((axis[None,:]-cuts[:,None]+box/2)%box-box/2)
    return np.maximum(0.,half[None,:]-distance)


def cuts_on_axis(axis, half, box):
    centers = np.concatenate((axis-box,axis,axis+box))
    widths = np.tile(half,3)
    lows,highs = centers-widths,centers+widths
    points,labels = np.unique(np.r_[lows,centers,highs,0.,box],return_inverse=True)
    ones = np.ones(len(centers))
    counts = np.cumsum(np.bincount(labels,weights=np.r_[ones,0.*ones,-ones,0.,0.]))
    moments = np.cumsum(np.bincount(labels,weights=np.r_[lows,highs-lows,-highs,0.,0.]))
    relevant = (points[:-1]>=0.)&(points[1:]<=box)
    left,right = points[:-1][relevant],points[1:][relevant]
    live = counts[:-1][relevant]
    root = np.divide(moments[:-1][relevant],live,out=(left+right)/2,where=live>0.)
    return np.unique(np.r_[left,np.clip(root,left,right),0.])


def place_cut(pose,sizes,box,remove,index):
    half = half_extent(pose[:,2])*sizes
    axis_penalties = []
    for axis in (0,1):
        coords = pose[:,axis]%box
        points = cuts_on_axis(coords,half,box)
        overlaps = penalties(coords,half,points,box)
        order = np.argsort((overlaps**2).sum(axis=1),kind='stable')
        # Spread alternative phases around the box so each face has different neighbors.
        chosen = []
        for i in order:
            if all(abs((points[i]-points[j]+box/2)%box-box/2)>.19 for j in chosen):
                chosen.append(i)
            if len(chosen)==16:
                break
        axis_penalties.append((points[chosen],overlaps[chosen]))
    (x,px),(y,py) = axis_penalties
    offers = []
    for i,xb in enumerate(x):
        for j,yb in enumerate(y):
            errors = px[i]**2+py[j]**2
            kept = np.argsort(errors,kind='stable')[:len(pose)-remove]
            value = float(errors[kept].sum())
            offers.append((value,i,j,xb,yb,kept))
    offers.sort(key=lambda pick:pick[:3])
    selection = offers[min(index,len(offers)-1)]
    value,_,_,xb,yb,kept = selection
    candidate = pose[np.sort(kept)].copy()
    candidate[:,:2] = (candidate[:,:2]-[xb,yb])%box
    return candidate,value


def brute(pose, sizes, box, walls, images):
    pose = pose.copy()
    pose[:,:2] %= box
    length = half_extent(pose[:,2])*sizes
    terms = [((length-pose[:,k]).clip(0),walls[k]) for k in (0,1)]
    terms.extend(((length+pose[:,k]-box).clip(0),walls[k]) for k in (0,1))
    for j in range(len(pose)):
        for i in range(j):
            move = pose[j,:2]-pose[i,:2]
            a,b = pose[[i,j],2]
            c,s = np.cos([a,b]),np.sin([a,b])
            axes = np.array([[c[0],s[0]],[-s[0],c[0]],[c[1],s[1]],[-s[1],c[1]]])
            rotated = half_extent(np.asarray(b-a))
            lengths = np.repeat([sizes[i]/2+sizes[j]*rotated,sizes[j]/2+sizes[i]*rotated],2)
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    delta = move+box*np.array([dx,dy])
                    hit = max(0.,float(np.min(lengths-abs(axes@delta)))+CLEARANCE)
                    terms.append((np.array([hit]),(images[0] if dx else 1.)*(images[1] if dy else 1.)))
    loss = sum(scale*float(penetration@penetration) for penetration,scale in terms)
    worst = max(float(penetration.max()) for penetration,scale in terms if scale>0.)
    return loss,worst


def controls(library):
    native = PeriodicPressure(library)
    rng = np.random.default_rng(954171)
    seed = np.array([[.49,4.35,.10],[4.42,4.39,-.08],[.98,4.48,.21],[4.08,.40,.23],[2.28,1.94,.39],
                     [.52,.40,-.15]])
    probes = np.eye(seed.size)*2e-7
    for k in range(30):
        box = rng.uniform(4.66,5.02)
        pose = seed+rng.normal(0.,.068,seed.shape)
        sizes = rng.uniform(.72,1.02,len(seed))
        walls = np.array([0.,0.]) if k%4==0 else rng.uniform(.1,1.2,2)
        images = np.array([0.,0.]) if k%3==0 else rng.uniform(.11,1.,2)
        loss,gradient,maximum = native.evaluate_periodic(pose.ravel(),sizes,box,walls,images)
        np.testing.assert_allclose((loss,maximum),brute(pose,sizes,box,walls,images),rtol=0.,atol=2e-14)
        if k<18:
            def measure(flat):
                return native.evaluate_periodic(flat,sizes,box,walls,images)[0]
            measured = [(measure(pose.ravel()+step)-measure(pose.ravel()-step))/4e-7 for step in probes]
            np.testing.assert_allclose(gradient,measured,rtol=0.,atol=3e-8)
    for a,b in ((4,3),(7,1),(21,4),(27,3),(25,13),(28,4)):
        pose = lattice(a,b)
        side = math.hypot(a,b)
        worst = native.evaluate_periodic(pose.ravel(),np.ones(len(pose)),side,(0.,0.),(1.,1.))[2]
        assert worst<=CLEARANCE+4e-14
    for _ in range(10):
        coords = rng.uniform(0.,9.,32)
        half = rng.uniform(.5,.71,len(coords))
        options = cuts_on_axis(coords,half,9.)
        def cost(positions):
            return float(np.min((penalties(coords,half,positions,9.)**2).sum(axis=1)))
        assert cost(options)<=cost(np.linspace(0.,9.,9001))+1e-12
    return dict(explicit_layouts=30,derivatives=18*len(probes),exact_tilings=6,cut_sweeps=10)


def seed_cases(args,specs,source_table,predecessor,target,best,library):
    yield from propose(args,specs,source_table,predecessor,target,best,library)
    if 'lattice' not in args.sources:
        return
    for n in specs:
        entries = [(a,b) for a in range(1,33) for b in range(a+1)
                   if n<=a*a+b*b<=(target[n]+.11)**2]
        entries.sort(key=lambda pair:(pair[0]**2+pair[1]**2,pair[1]))
        for j in np.unique(np.linspace(0,len(entries)-1,min(len(entries),args.lattices)).round().astype(int)):
            a,b = entries[j]
            cells = lattice(a,b)
            box = math.hypot(a,b)
            for index in range(args.seeds):
                phase,penalty = place_cut(cells,np.ones(len(cells)),box,len(cells)-n,index)
                site = dict(period=box,removed=len(cells)-n,phase_penalty=penalty)
                for profile in args.profiles:
                    yield n,f'lattice_{a}_{b}',index,profile,phase,site,target[n],float(best[n]),library,args.iterations,args.late


def factors(profile,progress,index):
    if profile=='direct' or (profile=='jump' and progress>=.20):
        return (1.,1.),(0.,0.)
    phase = np.full(2,progress)
    if profile=='staged':
        offset = .07+.12*np.sin(np.pi*progress)
        phase[index%2] += offset
        phase[1-index%2] -= offset
    walls = np.clip((phase-.16)/.65,0.,1.)**1.32
    images = np.clip(1.-(phase-.22)/.63,0.,1.)**1.22
    if progress==0.:
        return (0.,0.),(1.,1.)
    if progress==1.:
        return (1.,1.),(0.,0.)
    return walls,images


def search(job):
    n,source,index,profile,base,site,target,incumbent,library,iterations,late = job
    native = PeriodicPressure(library)
    clock = perf_counter()
    rng = np.random.default_rng(955846+181*n+1373*index)
    late_insert = site is not None and not isinstance(site,dict)
    seed_period = site['period'] if isinstance(site,dict) else None
    jitter = (.009,.021,.050)[index%3]
    starting = max(incumbent,seed_period if seed_period is not None else float(max(spans(base))))+(.027,.059,.093)[index%3]
    ending = incumbent+.004 if late else target
    if seed_period is None:
        pose = recenter(base,starting)
        if late_insert:
            capacity,seat = site
            offset = pose[0,:2]-recenter(base,target)[0,:2]
            pose = np.vstack((pose,np.r_[seat[:2]+offset,seat[2]]))
    else:
        pose = base.copy()
        pose[:,:2] *= starting/seed_period
    pose += rng.normal(0.,jitter,pose.shape)*[1.,1.,1.16]
    trace = []
    old_box = starting
    chosen_cut = None
    for step,progress in enumerate((0.,.10,.20,.31,.41,.51,.61,.71,.80,.88,.95,1.)):
        box = ending+(starting-ending)*(1.-progress)**1.4
        pose[:,:2] = (pose[:,:2]%old_box)*(box/old_box)
        widths = np.ones(n)
        if late_insert:
            widths[-1] = 1.-(1.-np.clip(capacity,.51,.91))*max(0.,1.-progress/.91)**1.20
        walls,images = factors(profile,progress,index)
        if profile!='direct' and step==1:
            pose,chosen_cut = place_cut(pose,widths,box,0,index%4)
        pose,count = native.settle(pose,widths,box,walls,images,iterations if step<10 else 2*iterations)
        loss,_,worst = native.evaluate_periodic(pose.ravel(),widths,box,walls,images)
        extent = half_extent(pose[:,2,None])*widths[:,None]
        seam_count = int(np.count_nonzero(((pose[:,:2]<extent)|(pose[:,:2]>box-extent)).any(axis=1)))
        trace.append(dict(box=box,walls=list(walls),images=list(images),seam_count=seam_count,worst=worst,
                          loss=loss,inserted_side=float(widths[-1]),evaluations=count))
        old_box = box
    side,safe = float_side(pose)
    pose,(violation,loss) = assess(native,pose,target)
    used = pose[:-1] if late_insert else pose
    row = dict(n=n,source=source,index=index,profile=profile,partial=late_insert,lattice=site if seed_period else None,
               worst=violation,loss=loss,estimated_side=side if np.isfinite(side) else None,
               contact_changes=len(signature(base)^signature(used)),trace=trace,cut_penalty=chosen_cut,
               seconds=perf_counter()-clock)
    return row,pose,safe


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'periodic_pressure.dll')
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--profiles',nargs='+',choices=('direct','torus','staged','jump'),default=['direct','torus','staged'])
    parser.add_argument('--sources',nargs='+',choices=('full','partial','lattice'),default=['full','partial','lattice'])
    parser.add_argument('--seeds',type=int,default=4)
    parser.add_argument('--lattices',type=int,default=4)
    parser.add_argument('--iterations',type=int,default=100)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--late',action='store_true')
    args = parser.parse_args()
    if min(args.seeds,args.lattices,args.iterations,args.workers,args.finalists)<=0:
        parser.error('Use positive search budgets')
    run(args,controls,search,seed_cases)
