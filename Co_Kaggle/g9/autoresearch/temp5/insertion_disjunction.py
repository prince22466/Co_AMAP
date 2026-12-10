"""Maximize the size of one inserted square using an exact fixed-angle MIP."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.polish import CLEARANCE, decimal_rows, half_extent, pair_geometry, spans
from autoresearch.temp2.search_gpu import recenter
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp5.graft_augment_seeds import ALTERNATES
from autoresearch.temp5.grow_insertions import MixedPressure, cavities
from autoresearch.temp5.insertion_capacity import exact_residual, maximize, pair_data
from autoresearch.temp5.refit import assess, float_side, refine
from autoresearch.temp5.setup import ROOT, targets


MIN_SIDE = .22


class InsertionMIP:
    def __init__(self,pose,box,trust,angle_choices=None,helpers=(),rigid_groups=(),fixed_outer=0.,
                 size_floor=MIN_SIDE,relocation=0.,min_box=None,axis_groups=(),extra_centers=(),gap=CLEARANCE,
                 shared_sizes=(),helper_floor=.66,free_insert=False):
        self.pose = pose
        self.box = box
        if not np.isfinite(gap) or gap<0.:
            raise ValueError('Pair separation margin must be finite and nonnegative')
        self.gap = gap
        limits = np.asarray(trust,dtype=float)
        if limits.ndim==1:
            limits = np.repeat(limits[:,None],2,axis=1)
        if limits.shape!=(len(pose),2) or np.any(limits<0.) or not np.isfinite(limits).all():
            raise ValueError('Movement bounds must be finite and nonnegative for each tile and axis')
        movable = (limits>0.).any(axis=1)
        self.active = np.flatnonzero(movable)
        self.helpers = list(helpers)
        self.free_insert = free_insert
        self.row_index = []
        self.columns = []
        self.coefficients = []
        self.bounds = []
        self.impossible = False
        self.groups = 0
        self.choice_groups = []
        self.pairs = 0
        self.unambiguous = 0
        self.held = 0
        n = len(pose)
        if not len(self.active) or self.active[-1]!=n-1:
            raise ValueError('The inserted square needs a nonzero movement bound')

        leader = np.repeat(np.arange(n)[:,None],2,axis=1)
        grouped = np.zeros((n,2),dtype=bool)
        for members in rigid_groups:
            if not np.all(movable[members]) or n-1 in members or np.any(grouped[members]):
                raise ValueError('Rigid groups must be disjoint sets of movable existing squares')
            leader[members] = members[0]
            grouped[members] = True
        for axis,members in axis_groups:
            if axis not in (0,1) or not np.all(movable[members]) or n-1 in members or np.any(grouped[members,axis]):
                raise ValueError('Axis groups must be disjoint on each axis and contain movable existing squares')
            leader[members,axis] = members[0]
            grouped[members,axis] = True
        keys = 2*leader[self.active]+np.arange(2)
        unique,self.translation = np.unique(keys.ravel(),return_inverse=True)
        self.size_index = len(unique)
        slot = self.slot = np.full((n,2),-1)
        slot[self.active] = self.translation.reshape(-1,2)
        self.scale_index = np.full(n,-1)
        scaled = np.asarray([n-1,*self.helpers])
        self.scale_index[scaled] = self.size_index+np.arange(len(scaled))
        shared = np.asarray(shared_sizes,dtype=int)
        if shared.size and (self.helpers or min_box is not None or not movable[shared].all() or n-1 in shared):
            raise ValueError('Shared-size members must be movable existing squares without separate size variables')
        self.scale_index[shared] = self.size_index
        if min_box is not None and (not 0.<min_box<=box or self.helpers or size_floor!=1.):
            raise ValueError('A variable box requires all squares to have unit size and a valid minimum side')
        self.box_index = self.size_index+len(scaled) if min_box is not None else None
        minimum_sizes = np.array([size_floor if not self.helpers or free_insert else 1.,
                                  *([helper_floor]*len(self.helpers))])
        angle_options = [[angle] for angle in pose[:,2]]
        for i,angles in (angle_choices or {}).items():
            if not movable[i]:
                raise ValueError('Angle choices require a movable square')
            angle_options[i] = list(angles)
        least = np.asarray([float(np.min(half_extent(np.asarray(angles)))) for angles in angle_options])
        greatest = np.asarray([float(np.max(half_extent(np.asarray(angles)))) for angles in angle_options])
        extent = least[:,None].copy()
        resized = self.scale_index>=0
        extent[resized] *= minimum_sizes[self.scale_index[resized]-self.size_index,None]
        lower = np.maximum(-limits,extent-pose[:,:2])
        upper = np.minimum(limits,box-pose[:,:2]-extent)
        translation_lower = np.full(len(unique),-np.inf)
        translation_upper = np.full(len(unique),np.inf)
        np.maximum.at(translation_lower,self.translation,lower[self.active].ravel())
        np.minimum.at(translation_upper,self.translation,upper[self.active].ravel())
        self.impossible |= bool(np.any(translation_lower>translation_upper) or
                                np.any(lower[~movable]>upper[~movable]+1e-12))
        lows = np.r_[translation_lower,minimum_sizes]
        highs = np.r_[translation_upper,np.ones(len(scaled))]
        if self.box_index is not None:
            lows = np.r_[lows,min_box]
            highs = np.r_[highs,box]
        self.lower = lows.tolist()
        self.upper = highs.tolist()
        self.integrality = [0]*len(lows)
        if self.impossible:
            return
        if relocation:
            if len(self.helpers)!=1:
                raise ValueError('Relocation requires one helper square')
            i = self.helpers[0]
            delta = pose[i,:2]-pose[-1,:2]
            options = []
            for axis,column in enumerate(slot[i]):
                for sign in (-1.,1.):
                    bound = relocation-sign*delta[axis]
                    lo = sign*(lows[column] if sign>0. else highs[column])
                    hi = sign*(highs[column] if sign>0. else lows[column])
                    if lo>=bound:
                        options = None
                        break
                    if hi>=bound:
                        options.append((np.array([column]),np.array([sign]),bound,bound-lo+1e-10))
                if options is None:
                    break
            self.disjunction(options,[])
            if self.impossible:
                return
        self.orientation = []
        for angles in angle_options:
            bits = self.binary(len(angles)) if len(angles)>1 else [None]
            if len(angles)>1:
                self.append(bits,np.ones(len(bits)),1.)
                self.append(bits,-np.ones(len(bits)),-1.)
            self.orientation.append(list(zip(angles,bits,strict=True)))
        normals = [[self.axes(angle) for angle in angles] for angles in angle_options]
        for i in range(n) if self.box_index is not None else self.active:
            variable_size = self.scale_index[i]>=0
            if not variable_size and len(angle_options[i])==1 and self.box_index is None:
                continue
            for angle,bit in self.orientation[i]:
                half = float(half_extent(np.asarray(angle)))
                gates = [] if bit is None else [bit]
                for axis in (0,1):
                    column = slot[i,axis]
                    for direction in (-1.,1.):
                        cols = [column] if column>=0 else []
                        coefficients = [direction] if column>=0 else []
                        if variable_size:
                            cols.append(self.scale_index[i])
                            coefficients.append(-half)
                        bound = -pose[i,axis] if direction==1. else pose[i,axis]-box
                        if direction<0. and self.box_index is not None:
                            cols.append(self.box_index)
                            coefficients.append(1.)
                            bound = pose[i,axis]
                        bound += 0. if variable_size else half
                        low = self.minimum(cols,coefficients,lows,highs)
                        self.indicator(cols,coefficients,bound,gates,max(0.,bound-low)+1e-10)
        radius = np.sqrt(2)+2*limits.max()+1e-7
        pairs = cKDTree(pose[:,:2]).query_pairs(radius,p=np.inf,output_type='ndarray')
        lower[self.active] = translation_lower[self.translation].reshape(-1,2)
        upper[self.active] = translation_upper[self.translation].reshape(-1,2)
        linked = pairs[movable[pairs].any(axis=1)]
        li,lj = linked.T
        delta = pose[lj,:2]-pose[li,:2]
        reach = (greatest[li]+greatest[lj]+self.gap)[:,None]
        same = leader[li]==leader[lj]
        near = delta+np.where(same,0.,lower[lj]-upper[li])
        far = delta+np.where(same,0.,upper[lj]-lower[li])
        needed = ((near<=reach)&(far>=-reach)).all(axis=1)
        distances = np.linalg.norm(pose[:,:2]-pose[-1,:2],axis=1)
        for center in extra_centers:
            distances = np.minimum(distances,np.linalg.norm(pose[:,:2]-center,axis=1))
        for (i,j),offset,tied in zip(linked[needed],delta[needed],same[needed],strict=True):
            self.pairs += 1
            for ni,(_,bi) in zip(normals[i],self.orientation[i],strict=True):
                for nj,(_,bj) in zip(normals[j],self.orientation[j],strict=True):
                    gates = [bit for bit in (bi,bj) if bit is not None]
                    scales = self.scale_index[[i,j]]
                    centers = np.r_[np.where(tied,-1,slot[i]),np.where(tied,-1,slot[j])]
                    indices = np.r_[centers,scales]
                    # Preserve existing contacts along directions whose relative projection cannot change.
                    unchanged = tied if not gates and all(scales<0) else (False,False)
                    options = self.separators(ni,nj,indices,offset,lows,highs,unchanged)
                    if (fixed_outer>0. and min(distances[i],distances[j])>fixed_outer and
                            not gates and all(scales<0) and options and len(options)>1):
                        current = min(options,key=lambda choice:choice[2])
                        if current[2]<=0.:
                            options = [current]
                            self.held += 1
                    self.disjunction(options,gates)
            if self.impossible:
                break

    @staticmethod
    def axes(angle):
        c,s = np.cos(angle),np.sin(angle)
        return np.array([[c,s],[-s,c]])

    @staticmethod
    def minimum(cols,coefficients,lows,highs):
        return float(np.dot(coefficients,np.where(np.asarray(coefficients)>=0.,lows[cols],highs[cols])))

    def separators(self,first,second,indices,delta,lows,highs,unchanged):
        options = []
        used = []
        for u in np.vstack((first,second,-first,-second)):
            if any(np.linalg.norm(u-v)<2e-13 for v in used):
                continue
            used.append(u)
            ci = float(np.sum(abs(first@u))/2)
            cj = float(np.sum(abs(second@u))/2)
            coefficients = np.r_[-u,u,-ci,-cj]
            enabled = (indices>=0)&(abs(coefficients)>1e-13)
            cols,coefficients = indices[enabled],coefficients[enabled]
            clearance = 0. if np.all(np.asarray(unchanged)|(abs(u)<=1e-13)) else self.gap
            bound = ci*(indices[-2]<0)+cj*(indices[-1]<0)-float(u@delta)+clearance
            lo = self.minimum(cols,coefficients,lows,highs)
            hi = self.minimum(cols,coefficients,highs,lows)
            if lo>=bound:
                return None
            if hi>=bound-1e-12:
                options.append((cols,coefficients,bound,max(0.,bound-lo)+1e-10))
        return options

    def disjunction(self,options,gates):
        if options is None:
            return
        if not options:
            if gates:
                self.append(gates,-np.ones(len(gates)),1.-len(gates))
            else:
                self.impossible = True
            return
        if len(options)==1:
            cols,coefficient,bound,offset = options[0]
            self.indicator(cols,coefficient,bound,gates,offset)
            self.unambiguous += 1
            return
        bits = self.binary(len(options))
        self.choice_groups.append((gates,bits,options))
        self.groups += 1
        for bit,(cols,coefficient,bound,offset) in zip(bits,options,strict=True):
            self.indicator(cols,coefficient,bound,[bit],offset)
        self.append([*bits,*gates],np.r_[np.ones(len(bits)),-np.ones(len(gates))],1.-len(gates))
        self.append(bits,-np.ones(len(bits)),-1.)

    def indicator(self,cols,coefficients,bound,gates,offset):
        self.append([*cols,*gates],[*coefficients,*([-offset]*len(gates))],bound-offset*len(gates))

    def append(self,indices,values,bound):
        self.row_index.extend([len(self.bounds)]*len(indices))
        self.columns.extend(indices)
        self.coefficients.extend(values)
        self.bounds.append(bound)

    def binary(self,count):
        first = len(self.lower)
        self.lower.extend([0.]*count)
        self.upper.extend([1.]*count)
        self.integrality.extend([1]*count)
        return list(range(first,first+count))

    def warm_vector(self,matrix,size,helper_sizes):
        vector = np.zeros(len(self.lower))
        vector[self.size_index] = size
        vector[self.scale_index[self.helpers]] = 1. if helper_sizes is None else helper_sizes
        if self.box_index is not None:
            width = float(np.max(self.pose[:,:2]+half_extent(self.pose[:,2,None])))
            vector[self.box_index] = max(width,self.lower[self.box_index])
        for i,states in enumerate(self.orientation):
            if len(states)>1:
                _,bit = min(states,key=lambda state:abs((state[0]-self.pose[i,2]+np.pi/4)%(np.pi/2)-np.pi/4))
                vector[bit] = 1.
        for gates,bits,options in self.choice_groups:
            if all(vector[gate] for gate in gates):
                chosen = max(range(len(bits)),key=lambda i:np.dot(options[i][1],vector[options[i][0]])-options[i][2])
                vector[bits[chosen]] = 1.
        if (np.max(np.asarray(self.bounds)-matrix@vector,initial=0.)<=8e-9 and
                np.all(vector>=np.asarray(self.lower)-1e-10) and np.all(vector<=np.asarray(self.upper)+1e-10)):
            return vector
        return None

    def solve_warm(self,matrix,cost,seconds,size,helper_sizes):
        from highspy import Highs, HighsModelStatus

        engine = Highs()
        options = self.solver_options(seconds)
        options['output_flag'] = False
        for option,value in options.items():
            engine.setOptionValue(option,value)
        n = len(cost)
        cols = np.arange(n,dtype=np.int32)
        engine.addVars(n,self.lower,self.upper)
        engine.changeColsCost(n,cols,cost)
        engine.changeColsIntegrality(n,cols,np.asarray(self.integrality,dtype=np.uint8))
        rows = matrix.tocsr()
        engine.addRows(rows.shape[0],self.bounds,np.full(rows.shape[0],np.inf),rows.nnz,
                       rows.indptr,rows.indices,rows.data)
        initial = self.warm_vector(matrix,size,helper_sizes)
        if initial is not None:
            engine.setSolution(n,cols,initial)
        engine.run()
        state = engine.getModelStatus()
        info,solution = engine.getInfo(),engine.getSolution()
        status = {HighsModelStatus.kOptimal:0,HighsModelStatus.kTimeLimit:1,
                  HighsModelStatus.kInfeasible:2,HighsModelStatus.kUnbounded:3}.get(state,4)
        return OptimizeResult(status=status,x=np.asarray(solution.col_value) if solution.value_valid else None,
                              mip_node_count=info.mip_node_count,mip_dual_bound=info.mip_dual_bound,
                              warm_start=initial is not None)

    def solver_options(self,seconds):
        options = {'threads':1,'time_limit':seconds,'mip_rel_gap':2e-6,'mip_feasibility_tolerance':1e-8}
        if self.box_index is not None:
            options.update(mip_rel_gap=0.,mip_abs_gap=1e-8)
        return options

    def solve(self,seconds,initial_size=None,push=None,*,initial_helpers=None):
        if self.impossible:
            return None,None
        n = len(self.lower)
        matrix = coo_matrix((self.coefficients,(self.row_index,self.columns)),
                            shape=(len(self.bounds),n)).tocsc()
        cost = np.zeros(n)
        if self.box_index is not None:
            cost[self.box_index] = 1.
        elif self.helpers:
            cost[self.scale_index[self.helpers]] = -1.
            if self.free_insert:
                cost[self.size_index] = -1.
        else:
            cost[self.size_index] = -1.
        if push is not None:
            pivot,direction = push
            cost[self.slot[pivot]] = -direction
            cost[self.slot[-1]] = direction
            cost[self.size_index] = -.45
        if initial_size is not None:
            model = self.solve_warm(matrix,cost,seconds,initial_size,initial_helpers)
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=RuntimeWarning,message='Unrecognized options.*')
                model = milp(cost,integrality=self.integrality,bounds=Bounds(self.lower,self.upper),
                             constraints=LinearConstraint(matrix,self.bounds,np.inf),options=self.solver_options(seconds))
        if model.x is None:
            return model,None
        pose = self.pose.copy()
        pose[self.active,:2] += model.x[self.translation].reshape(-1,2)
        for i,states in enumerate(self.orientation):
            if len(states)>1:
                pose[i,2] = next(angle for angle,bit in states if model.x[bit]>.5)
        return model,pose


def residual(pose,box,size,others=()):
    if others:
        width = np.ones(len(pose))
        width[-1] = size
        for i,value in others:
            width[i] = value
        i,j,*_,dot,relative,_ = pair_geometry(pose,1.42)
        cross = half_extent(relative)
        around = np.column_stack((width[i]/2+width[j]*cross,width[j]/2+width[i]*cross)).repeat(2,axis=1)
        gaps = np.max(abs(dot)-around,axis=1)
        extent = half_extent(pose[:,2,None])*width[:,None]
        return float(max(0.,np.max(-gaps,initial=0.),np.max(extent-pose[:,:2]),np.max(extent+pose[:,:2]-box)))
    pairs = cKDTree(pose[:,:2]).query_pairs(1.42,p=np.inf,output_type='ndarray')
    return exact_residual(pose,pairs,box,size)


def controls():
    line = np.array([[.50,.50,0.],[1.50,.50,0.],[2.43,.50,0.]])
    model = InsertionMIP(line,2.92,np.array([.04,.04,.10]))
    result,pose = model.solve(3.)
    assert result is not None and result.status==0
    size = result.x[model.size_index]
    np.testing.assert_allclose(size,.92,atol=2e-7,rtol=0.)
    assert residual(pose,2.92,size)<1e-8
    block = np.array([[.53,.53,0.],[1.54,.53,0.],[.53,1.54,0.],[1.24,1.26,0.]])
    model = InsertionMIP(block,2.09,np.array([0.,0.,0.,.39]))
    result,pose = model.solve(3.)
    assert result is not None and model.groups>0 and result.status==0
    np.testing.assert_allclose(result.x[model.size_index],1.,atol=1e-8,rtol=0.)
    assert residual(pose,2.09,1.)<1e-8
    angles = {3:[np.pi/4,0.]}
    adaptive = block.copy()
    adaptive[-1,2] = np.pi/4
    model = InsertionMIP(adaptive,2.09,np.array([0.,0.,0.,.39]),angles)
    result,pose = model.solve(3.)
    assert result is not None and result.status==0
    np.testing.assert_allclose((result.x[model.size_index],pose[-1,2]),(1.,0.),atol=1e-8,rtol=0.)
    assert residual(pose,2.09,1.)<1e-8
    debt = InsertionMIP(line,2.92,np.array([.04,.04,.10]),helpers=[1])
    result,pose = debt.solve(3.)
    assert result is not None and result.status==0
    size = result.x[debt.scale_index[1]]
    np.testing.assert_allclose(size,.92,atol=2e-7,rtol=0.)
    assert residual(pose,2.92,1.,[(1,size)])<1e-8
    shifted = np.array([[.54,.50,0.],[1.56,.50,0.],[2.43,.50,0.]])
    model = InsertionMIP(shifted,2.92,np.array([.12,.12,.10]),rigid_groups=[[0,1]])
    result,pose = model.solve(3.)
    assert result is not None and result.status==0
    size = result.x[model.size_index]
    np.testing.assert_allclose(size,.90-CLEARANCE,atol=1e-8,rtol=0.)
    np.testing.assert_allclose(pose[1]-pose[0],shifted[1]-shifted[0],atol=1e-13,rtol=0.)
    assert residual(pose,2.92,size)<1e-8
    diagonal = np.array([[.55,.55,0.],[1.68,1.67,0.],[3.1,.55,0.]])
    model = InsertionMIP(diagonal,3.7,np.full(3,.30),fixed_outer=1.2)
    result,pose = model.solve(3.)
    assert result is not None and result.status==0 and model.held==1
    np.testing.assert_allclose(result.x[model.size_index],1.,atol=1e-8,rtol=0.)
    assert residual(pose,3.7,1.)<1e-8
    model = InsertionMIP(line,2.92,np.array([.04,.12,.10]),helpers=[1],relocation=1.)
    result,pose = model.solve(3.)
    assert result is not None and result.status==0
    small = result.x[model.scale_index[1]]
    np.testing.assert_allclose(small,.86-2.*CLEARANCE,atol=1e-8,rtol=0.)
    assert line[-1,0]-pose[1,0]>=1.-1e-8 and residual(pose,2.92,1.,[(1,small)])<1e-8


def blockers(pose,size,trust,count):
    n = len(pose)
    candidates = np.flatnonzero(trust[:-1]>0.)
    test = np.column_stack((candidates,np.full(len(candidates),n-1,dtype=int)))
    _,_,dot,support = pair_data(pose,test,max(.45,size))
    gaps = np.max(abs(dot)-support,axis=1)
    return candidates[np.argsort(gaps,kind='stable')[:count]]


def orientations(pose,size,trust):
    n = len(pose)
    chosen = dict()
    for i in blockers(pose,size,trust,2):
        angle = pose[i,2]
        step = .19 if abs(angle)<.08 else .135
        chosen[i] = [angle-step,angle,angle+step]
    center = pose[-1,2]
    palette = np.r_[0.,center,center-.17,center+.17]
    folded = (palette+np.pi/4)%(np.pi/2)-np.pi/4
    chosen[n-1] = np.unique(folded.round(12)).tolist()
    return chosen


def band_moves(pose,trust,turn,profile):
    direction = np.deg2rad(turn)
    axis = np.array([np.cos(direction),np.sin(direction)])
    relative = pose[:-1,:2]-pose[-1,:2]
    along = relative@axis
    across = relative@np.array([-axis[1],axis[0]])
    length,width,reach = (6.2,.82,.27) if profile==5 else (9.,1.16,.43)
    strips = []
    for sign in (-1,1):
        steps = (1.92,4.7,length) if profile==7 else (1.92,length)
        for start,end in zip(steps[:-1],steps[1:],strict=True):
            eligible = (sign*along>=start)&(sign*along<end)
            for offset in (-width,0.,width):
                members = np.flatnonzero(eligible&(across>=offset-width/2)&(across<offset+width/2))
                if len(members)<2:
                    continue
                trust[members] = reach
                strips.append(members)
    return strips


def trial(job,*,parent_size=None,hold_size=MIN_SIDE,push=None,helper_index=None,repair_mask=None,relocation=0.):
    n,index,label,base,site,box,profile,seconds,flexible,helper_count,turn,fixed_outer = job
    timer = perf_counter()
    initial,point = site
    radius,neighbor,insert = (
        (2.18,.46,.74),(3.04,.60,.83),(3.72,.44,.68),(2.65,.31,1.08),(3.46,.30,1.24),
        (2.45,.34,.92),(2.68,.37,1.05),(2.72,.38,1.18)
    )[profile]
    pose = np.vstack((base,point))
    distance = np.linalg.norm(pose[:,:2]-point[:2],axis=1)
    trust = np.where(distance<=radius,neighbor,0.)
    if repair_mask is not None:
        trust[repair_mask] = np.maximum(trust[repair_mask],.24)
    trust[-1] = insert
    strips = band_moves(pose,trust,turn,profile) if turn is not None else []
    if helper_index is not None:
        strips = [group[group!=helper_index] for group in strips]
        strips = [group for group in strips if len(group)>1]
        trust[helper_index] = max(trust[helper_index],.80)
    rigid = set(np.concatenate(strips)) if strips else set()
    if profile in (3,4,7):
        number,reach = (4,1.14) if profile==4 else (2,1.28)
        nearest = blockers(pose,.98,trust,number+len(rigid))
        movable = [index for index in nearest if index not in rigid][:number]
        trust[movable] = reach
    options = orientations(pose,initial,trust) if flexible else {}
    helpers = blockers(pose,.98,trust,helper_count).tolist() if helper_count else []
    if helper_index is not None:
        helpers = [int(helper_index)]
    options = {index:choices for index,choices in options.items() if index not in rigid}
    helpers = [index for index in helpers if index not in rigid]
    if push is not None:
        nearest = blockers(pose,.98,trust,4+len(rigid))
        pivot = [index for index in nearest if index not in rigid][push[0]]
        radial = pose[pivot,:2]-pose[-1,:2]
        radial /= max(np.linalg.norm(radial),1e-12)
        angle = push[1]
        direction = np.array([np.cos(angle)*radial[0]-np.sin(angle)*radial[1],
                              np.sin(angle)*radial[0]+np.cos(angle)*radial[1]])
    else:
        pivot = None
        direction = None
    model = InsertionMIP(pose,box,trust,options,helpers,strips,fixed_outer,hold_size,relocation)
    fitted,pose = model.solve(seconds,parent_size,(pivot,direction) if push is not None else None)
    size,error,bound,nodes,debt = None,None,None,None,None
    scales = []
    if fitted is not None:
        dual = getattr(fitted,'mip_dual_bound',None)
        bound = -float(dual) if dual is not None and np.isfinite(dual) else None
        nodes = getattr(fitted,'mip_node_count',None)
    if pose is not None:
        size = float(fitted.x[model.size_index])
        scales = [(i,float(fitted.x[model.scale_index[i]])) for i in model.helpers]
        debt = sum(1.-scale for _,scale in scales)
        error = residual(pose,box,size,scales)
    record = dict(n=n,index=index,source=label,profile=profile,initial_size=float(initial),
                  movable=len(model.active),translations=model.size_index//2,
                  turn=turn,band_sizes=[len(members) for members in strips],pairs=model.pairs,forced=model.unambiguous,
                  held_contacts=model.held,
                  disjunctions=model.groups,binaries=sum(model.integrality),angle_states=sum(map(len,options.values())),
                  status=fitted.status if fitted is not None else 'pruned',size=size,
                  upper_bound=bound if not helpers and push is None else None,
                  debt_lower_bound=len(helpers)-bound if helpers and bound is not None else None,
                  debt=debt,helper_sizes=scales,
                  residual=error,branch_nodes=nodes,seconds=perf_counter()-timer,
                  warm_start=fitted.get('warm_start',False) if fitted is not None else False,
                  minimum_size=hold_size,pivot=int(pivot) if pivot is not None else None)
    return record,pose


def close(job):
    record,pose,box,incumbent,library,margin,angle_polish = job
    n,index,label = record['n'],record['index'],record['source']
    native = MixedPressure(library)
    trace = []
    start = record['size']
    polish = None
    helper_sizes = record['helper_sizes']
    if helper_sizes:
        moved = [i for i,_ in helper_sizes]
        original = np.setdiff1d(np.arange(n-1),moved)
        pose = pose[np.r_[original,moved,n-1]]
    if angle_polish and not helper_sizes:
        model,alternative,count,solved = maximize(pose,box,.14,start,angle_polish,wide=True)
        polish = dict(calls=count,solved=solved,size=None)
        if alternative is not None:
            proposal,capacity = alternative[2:4]
            verified = exact_residual(proposal,model.pairs,box,capacity)
            if verified<=2e-8 and capacity>start:
                pose,start = proposal,min(1.,capacity)
                polish['size'] = float(capacity)
    widths = np.array([*[size for _,size in helper_sizes],start])
    for progress in (0.,.19,.38,.55,.72,.86,.95,1.):
        fitted = widths+(1.-widths)*progress
        side = box+margin*np.sin(np.pi*progress)**2
        pose = native.settle(pose,fitted,side,130 if progress<1. else 260)
        trace.append((fitted.tolist(),float(side),float(native.mixed_objective(pose.ravel(),fitted,side)[2])))
    detail,safe,pose = refine(library,(n,label,index),pose,box,incumbent)
    if safe is None:
        return record,margin,trace,None,None,detail[3],polish
    rows = list(decimal_rows(safe))
    return record,margin,trace,rows,evaluate_transports(n,rows),detail[3],polish


def donor_jobs(args,specs):
    previous = dict(groups(ROOT/'predecessors.csv'))
    extra = [(path,dict(groups(path))) for path in args.extra_donors]
    index = 0
    for n,spec in specs.items():
        box = float(spec['published_side'])-6e-7
        paths = [('predecessor',previous[n-1]),('alternate',dict(groups(ALTERNATES[n]))[n-1])]
        if n==738:
            path = ROOT/'dec10_family_border/border_0/partial_738.csv'
            paths.append(('border',dict(groups(path))[n-1]))
        if args.only_extra:
            paths = []
        paths.extend((f'{path.parent.name}_{path.stem}',coords[n-1]) for path,coords in extra if n-1 in coords)
        for label,coords in paths:
            base = recenter(np.asarray(coords,dtype=float),box)
            width = max(spans(base))
            if width>=box:
                raise ValueError(f'The {n}-square search needs a donor fitting inside {box}')
            for profile in args.profiles:
                copies = base.copy()
                spread = min((box-width)/(4.*box),1.2e-7 if profile>=5 else 5e-10)
                copies[:,:2] = (copies[:,:2]-box/2)*(1.+spread)+box/2
                for spot,site in enumerate(cavities(copies,box,args.sites,spacing=.75)):
                    for turn in args.band_turns if profile>=5 else (None,):
                        yield (n,index,f'{label}_{spot}',copies,site,box,profile,args.seconds,args.angles,
                               args.helpers,turn,args.fixed_outer)
                        index += 1


def run(args):
    controls()
    specs = {int(row['n']):row for row in targets() if int(row['n']) in args.sizes}
    best = {n:Decimal(row['incumbent_side']) for n,row in specs.items()}
    boxes = {n:float(row['published_side'])-6e-7 for n,row in specs.items()}
    library = args.library.resolve()
    args.output.mkdir(parents=True,exist_ok=False)
    variants = []
    checked = []
    wins = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, \
            (args.output/'trials.jsonl').open('x',encoding='utf-8') as stream:
        pending = [pool.submit(trial,job) for job in donor_jobs(args,specs)]
        for done,future in enumerate(as_completed(pending),1):
            record,pose = future.result()
            stream.write(json.dumps(record)+'\n')
            stream.flush()
            if pose is not None and record['residual']<=4e-8:
                variants.append((record,pose))
            if done%8==0 or done==len(pending):
                print(f'Completed {done}/{len(pending)} regional insertion models',flush=True)
        tasks = []
        for n in specs:
            local = [item for item in variants if item[0]['n']==n]
            selected = sorted(local,key=lambda item:(-item[0]['size'],item[0]['debt'],item[0]['index']))[:args.finalists]
            for record,pose in selected:
                if record['size']>=1.-2e-8 and record['debt']<2e-8:
                    candidate = float_side(pose)[1]
                    if candidate is not None:
                        rows = list(decimal_rows(candidate))
                        checks = evaluate_transports(n,rows)
                        checked.append(dict(n=n,index=record['index'],margin=None,trace=[],checks=checks))
                        scales = [item['side'] for item in checks.values()]
                        if all(scales):
                            side = max(map(Decimal,scales))
                            save_candidates(args.output/f"closest_{n}_exact_{record['index']}.csv",{n:rows})
                            if side<best[n]:
                                best[n]=side
                                wins[n]=rows
                                save_candidates(args.output/'verified_improvements.csv',wins)
                for margin in args.margins:
                    tune = args.tune if margin==args.margins[0] else 0
                    tasks.append(pool.submit(close,(record,pose,boxes[n],float(best[n]),library,margin,tune)))
        for future in as_completed(tasks):
            record,margin,trace,points,checks,error,polish = future.result()
            n,index = record['n'],record['index']
            checked.append(dict(n=n,index=index,margin=margin,trace=trace,checks=checks,violation=error,
                                angle_polish=polish))
            if points is None:
                continue
            lengths = [value['side'] for value in checks.values()]
            if all(lengths):
                side = max(map(Decimal,lengths))
                save_candidates(args.output/f'closest_{n}_{index}_{margin:.3f}.csv',{n:points})
                if side<best[n]:
                    best[n] = side
                    wins[n] = points
                    save_candidates(args.output/'verified_improvements.csv',wins)
                    print(f'n={n}: v20 accepted {side}',flush=True)
    output = dict(models=len(pending),feasible_sizes=len(variants),refits=len(tasks),checked=checked,
                  largest={n:max((r['size'] for r,_ in variants if r['n']==n),default=None) for n in specs},
                  least_debt={n:min((r['debt'] for r,_ in variants if r['n']==n),default=None) for n in specs},
                  best={n:str(v) for n,v in best.items()})
    (args.output/'result.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--sizes',nargs='+',choices=(456,738,794),default=[456,738,794],type=int)
    parser.add_argument('--profiles',nargs='+',choices=(0,1,2,3,4,5,6,7),default=[0,1],type=int)
    parser.add_argument('--band-turns',nargs='+',type=float,default=[0.,45.,90.,135.])
    parser.add_argument('--fixed-outer',type=float,default=0.,
                        help='Keep incumbent separating axes for rigid pairs this far from the gap')
    parser.add_argument('--extra-donors',type=Path,nargs='+',default=[])
    parser.add_argument('--only-extra',action='store_true')
    parser.add_argument('--angles',action='store_true')
    parser.add_argument('--helpers',type=int,choices=(0,1,2,3),default=0,
                        help='Let nearby helpers shrink while requiring a unit insertion')
    parser.add_argument('--sites',type=int,default=4)
    parser.add_argument('--seconds',type=float,default=5.)
    parser.add_argument('--finalists',type=int,default=3)
    parser.add_argument('--margins',nargs='+',type=float,default=[0.,.037])
    parser.add_argument('--tune',type=int,default=0,help='Continuous-angle polish iterations on each selected start')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--library',type=Path,default=ROOT/'grow_energy.dll')
    args = parser.parse_args()
    if min(args.sites,args.seconds,args.finalists,args.workers)<=0 or min(args.margins)<0. or args.tune<0 or args.fixed_outer<0.:
        parser.error('Use positive search budgets and nonnegative margins')
    if args.only_extra and not args.extra_donors:
        parser.error('--only-extra requires --extra-donors')
    run(args)
