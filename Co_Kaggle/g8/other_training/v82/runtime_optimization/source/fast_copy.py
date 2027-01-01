"""Transactional snapshot: share immutable flow histories, copy the only
row that observe() ever mutates and all mutable scalar/array state."""
import copy
from _g8v81_adaptive_flow_occupancy import FlowOccupancy as _v82_copy_flow

def _v82_flow_copy(self,memo):
    clone=object.__new__(type(self));memo[id(self)]=clone
    for k,v in vars(self).items():
        if k in ('N','P','state_count'):
            val=v.copy()
        elif k=='Pstate':
            val=v.copy()
            if val:val[-1]=val[-1].copy()
        else:val=copy.deepcopy(v,memo)
        setattr(clone,k,val)
    return clone
_v82_copy_flow.__deepcopy__=_v82_flow_copy
