"""Rearrange unit squares through temporary equal-area parallelogram shapes."""

import argparse
import ctypes
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from autoresearch.common.polish import CLEARANCE, spans
from autoresearch.temp2.search_gpu import Pressure, recenter
from autoresearch.temp5.balanced_sizes import signature
from autoresearch.temp5.refit import assess, float_side
from autoresearch.temp5.setup import ROOT
from autoresearch.temp5.shear_search import run


class TilePressure(Pressure):
    def __init__(self,path):
        super().__init__(path)
        self.shaped = self.library.packing_tile_shears
        self.shaped.argtypes = [self.pointer,self.pointer,self.pointer,ctypes.c_int,ctypes.c_double,
                                ctypes.c_double,self.pointer,self.pointer]
        self.shaped.restype = ctypes.c_double

    def evaluate(self, pose, sizes, shears, box):
        gradient = np.empty(4*len(sizes))
        maximum = ctypes.c_double()
        def pointer(array):
            return array.ctypes.data_as(self.pointer)
        value = self.shaped(pointer(pose),pointer(sizes),pointer(shears),len(sizes),box,CLEARANCE,
                            pointer(gradient),ctypes.byref(maximum))
        return value,gradient,maximum.value

    def settle(self, pose, sizes, current, desired, cap, box, iterations, free):
        n = len(sizes)
        poses = np.ascontiguousarray(pose).ravel()
        if free and cap>0.:
            initial = np.r_[poses,np.clip(current,-cap,cap)]
            limits = [(None,None)]*(3*n)+[(-cap,cap)]*n

            def loss(state):
                slants = state[3*n:]
                value,gradient,_ = self.evaluate(state[:3*n],sizes,slants,box)
                delta = slants-desired
                gradient[-n:] += .012*delta
                return value+.006*(delta@delta),gradient
        else:
            initial = poses
            limits = None

            def loss(state):
                value,gradient,_ = self.evaluate(state,sizes,desired,box)
                return value,gradient[:3*n]
        result = minimize(loss,initial,jac=True,bounds=limits,method='L-BFGS-B',
                          options={'maxiter':iterations,'gtol':9e-11,'ftol':3e-15,'maxls':32})
        flat = result.x[:3*n]
        slants = result.x[3*n:] if free and cap>0. else desired
        return flat.reshape(-1,3),slants,int(result.nfev)


def naive(pose,sizes,slants,box):
    corners = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    c,s = np.cos(pose[:,2]),np.sin(pose[:,2])
    u = np.column_stack((c,s))*sizes[:,None]
    v = np.column_stack((-s,c))*sizes[:,None]+slants[:,None]*u
    expected_area = sizes**2
    np.testing.assert_allclose(u[:,0]*v[:,1]-u[:,1]*v[:,0],expected_area,rtol=0.,atol=1e-14)
    edges = np.stack((u,v),axis=1)
    points = pose[:,None,:2]+(corners@edges)/2
    normals = edges[:,:,[1,0]]*[-1.,1.]
    normals /= np.linalg.norm(normals,axis=2,keepdims=True)
    walls = np.maximum(0.,np.stack((-points.min(axis=1),points.max(axis=1)-box)))
    violations = []
    for i in range(len(pose)):
        for j in range(i):
            axes = np.vstack((normals[i],normals[j])).T
            a,b = points[i]@axes,points[j]@axes
            deficits = np.minimum(a.max(axis=0)-b.min(axis=0),b.max(axis=0)-a.min(axis=0))
            violations.append(max(0.,float(min(deficits))+CLEARANCE))
    values = np.r_[walls.ravel(),violations]
    return float(values@values),float(max(values))


def controls(library):
    native = TilePressure(library)
    rng = np.random.default_rng(746492)
    seed = np.array([[.50,.59,.19],[1.31,.93,-.33],[2.13,1.54,.08],[1.38,1.77,.35],[.68,1.99,-.14]])
    n = len(seed)
    probes = np.eye(4*n)*2e-7
    for trial in range(40):
        pose = seed+rng.normal(0.,.077,seed.shape)
        sizes = rng.uniform(.72,1.02,n)
        shear = rng.uniform(-.26,.26,n)
        box = rng.uniform(2.16,2.52)
        energy,grad,worst = native.evaluate(pose.ravel(),sizes,shear,box)
        np.testing.assert_allclose((energy,worst),naive(pose,sizes,shear,box),rtol=0.,atol=2e-14)
        if trial%4==0:
            normal,direction,maximum = native.objective(pose.ravel(),n,box)
            unit,analytic,measured = native.evaluate(pose.ravel(),np.ones(n),np.zeros(n),box)
            np.testing.assert_allclose((normal,maximum),(unit,measured),rtol=0.,atol=2e-14)
            np.testing.assert_allclose(direction,analytic[:3*n],rtol=0.,atol=4e-14)
        if trial<24:
            state = np.r_[pose.ravel(),shear]
            def measure(value):
                return native.evaluate(value[:3*n],sizes,value[-n:],box)[0]
            central = [(measure(state+step)-measure(state-step))/4e-7 for step in probes]
            np.testing.assert_allclose(grad,central,rtol=0.,atol=4e-8)
    return dict(explicit_layouts=40,position_angle_shear_derivatives=24*len(probes),unit_checks=10)


def field(native,pose,sizes,box,index,rng):
    _,gradient,_ = native.evaluate(pose.ravel(),sizes,np.zeros(len(sizes)),box)
    demand = -gradient[-len(sizes):]
    near = cKDTree(pose[:,:2]).query(pose[:,:2],k=7)[1]
    demand = .60*demand+.40*demand[near].mean(axis=1)
    xy = pose[:,:2]
    direction = np.array([np.cos(index*.75),np.sin(index*.75)])
    wave = np.sin((xy@direction)*(1.12+.12*(index%4))+rng.uniform(-np.pi,np.pi))
    demand = np.tanh(demand/max(1e-6,float(np.sqrt(np.mean(demand**2)))))+.35*wave
    return demand/max(1e-8,float(np.max(abs(demand))))


def search(job):
    n,source,index,profile,base,site,target,incumbent,library,iterations,late = job
    native = TilePressure(library)
    clock = perf_counter()
    rng = np.random.default_rng(316913+173*n+3313*index)
    starting = max(incumbent,float(max(spans(base))))+(.027,.064,.11)[index%3]
    ending = incumbent+.004 if late else target
    pose = recenter(base,starting)
    if site is not None:
        capacity,seat = site
        offset = pose[0,:2]-recenter(base,target)[0,:2]
        pose = np.vstack((pose,np.r_[seat[:2]+offset,seat[2]]))
    pose += rng.normal(0.,(.012,.024,.044)[index%3],pose.shape)*[1.,1.,1.24]
    maximum = (.13,.21,.33)[index%3] if profile!='control' else 0.
    preferred = field(native,recenter(pose,target),np.ones(n),target,index,rng)
    last_box,last_shear = starting,np.zeros(n)
    trace = []
    for step,progress in enumerate((0.,.10,.20,.31,.41,.51,.61,.71,.80,.88,.95,1.)):
        box = ending+(starting-ending)*(1.-progress)**1.58
        pose[:,:2] += (box-last_box)/2
        cap = maximum*(1.-progress)**1.17
        desired = cap*(.67-.27*progress)*preferred
        widths = np.ones(n)
        if site is not None:
            widths[-1] = 1.-(1.-np.clip(capacity,.48,.86))*max(0.,1.-progress/.91)**1.25
        pose,last_shear,count = native.settle(pose,widths,last_shear,desired,cap,box,
                                             iterations if step<10 else 2*iterations,profile=='shape')
        loss,_,worst = native.evaluate(pose.ravel(),widths,last_shear,box)
        trace.append(dict(box=box,shear_cap=float(cap),shear=float(np.max(abs(last_shear))),
                          total_area=float(widths@widths),inserted_side=float(widths[-1]),
                          worst=worst,loss=loss,evaluations=count))
        last_box = box
    side,safe = float_side(pose)
    pose,(violation,loss) = assess(native,pose,target)
    tagged = pose if site is None else pose[:-1]
    row = dict(n=n,source=source,index=index,profile=profile,partial=site is not None,worst=violation,
               loss=loss,estimated_side=side if np.isfinite(side) else None,
               contact_changes=len(signature(base)^signature(tagged)),trace=trace,seconds=perf_counter()-clock)
    return row,pose,safe


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--library',type=Path,default=ROOT/'tile_shear_pressure.dll')
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--profiles',nargs='+',choices=('shape','locked','control'),default=['shape','locked','control'])
    parser.add_argument('--sources',nargs='+',choices=('full','partial'),default=['full','partial'])
    parser.add_argument('--seeds',type=int,default=6)
    parser.add_argument('--iterations',type=int,default=100)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--finalists',type=int,default=2)
    parser.add_argument('--late',action='store_true')
    args = parser.parse_args()
    if min(args.seeds,args.iterations,args.workers,args.finalists)<=0:
        parser.error('Use positive search budgets')
    run(args,controls,search)
