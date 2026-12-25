"""Adapter for V72's new variable-support trained occupancy model."""
import numpy as np
from occupancy_model_v72 import V72Inference

class V72WholeRoomBackend:
    def __init__(self, artifact):
        model_cls=V72Inference
        if artifact['format']=='v72-variable-support-temporal-occupancy-v1':
            model_cls=globals().get('V72TemporalInference')
            if model_cls is None:
                raise ValueError('Exact temporal runtime must be embedded before backend')
        elif artifact['format']=='v72-learned-variable-support-filter-v1':
            model_cls=globals().get('LearnedStateFilter')
            if model_cls is None:
                raise ValueError('Exact state-filter runtime must be embedded before backend')
        elif artifact['format']=='v72-filter-cross-fitted-reliability-v1':
            model_cls=globals().get('V72FinalReliabilityInference' if 'selected_admission' in artifact else 'V72ReliabilityInference')
            if model_cls is None:
                raise ValueError('Exact reliability runtime must be embedded before backend')
        elif artifact['format']!='v72-variable-support-occupancy-v1':
            raise ValueError('Unsupported V72 model artifact format')
        self.model=model_cls(artifact)
        self.threshold=float(artifact['admission_threshold'])
    def reset(self):self.model.reset()
    def step(self,X,G,raw_schedule=None):
        p=self.model.step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),raw_schedule=raw_schedule)
        return dict(**p,vacancy_now=p['p_vacant_now'],vacancy_action=p['p_vacant_action'],threshold=self.threshold)
