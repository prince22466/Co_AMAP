"""Public experimental V72 count predictor; old admission path unchanged."""
import numpy as np
from occupancy_model_v72_final_guarded import V72FinalReliabilityInference
from .capture_runtime import V72TrajectoryStateFilter
from .streaming import V72TrajectoryHistory


class V72TrajectoryFinalReliabilityInference(V72FinalReliabilityInference):
    """Call the original guarded step exactly; attach shadow count predictions.

    Existing p_vacant_* / expected_count_now / admit_vacant fields are those
    of the original model and still drive the existing target projection.
    The new primary count forecaster is the separate count_prediction field.
    """
    def __init__(self, artifact):
        super().__init__(artifact)
        self.base = V72TrajectoryStateFilter(artifact['base_filter'])
        self.trajectory_history = V72TrajectoryHistory()

    def reset(self):
        super().reset()
        self.trajectory_history.reset()

    @staticmethod
    def _room_key(X, room_ids):
        if room_ids is not None:
            ids = tuple(str(v) for v in room_ids)
            if len(ids) != len(X) or len(set(ids)) != len(ids):
                raise ValueError('unique ordered public room ids required')
            return ids
        # Public static geometry only; used solely to detect mapping changes,
        # not as a learned room identity. Caller retains stable room order;
        # identical-geometry room permutations require explicit room_ids/reset.
        geometry = np.asarray(X, dtype=np.float32)[:,22:25]
        return np.where(np.isfinite(geometry), geometry, np.float32(np.nan)).tobytes()

    def step(self, X, G, X_valid=None, G_valid=None, raw_schedule=None, *,
             reset=False, room_ids=None):
        # Original feature/resource/conditioning/admission pathway untouched.
        original = super().step(X,G,X_valid,G_valid,raw_schedule,reset=reset)
        if not original.get('supported',False) or self.base._trajectory_raw_frame is None:
            self.trajectory_history.reset()
            original['count_prediction'] = {
                'supported':False,'reason':'original_guard_unsupported',
                'controller_uses_prediction':False,'current':None,'future_60min':None}
            return original
        posterior,factor = self.base._trajectory_raw_frame
        try:
            key=self._room_key(X,room_ids)
        except (ValueError,TypeError):
            # Reject inconsistent identifiers for memory without affecting the
            # original guarded forecast/admission.
            self.trajectory_history.reset()
            original['count_prediction'] = self.trajectory_history.step(
                posterior,None,G[0],np.nan,np.nan,None)
            original['count_prediction']['current']['reason']='invalid_room_identity'
            return original
        original['count_prediction'] = self.trajectory_history.step(
            posterior,factor,G[0],G[4],G[5],key)
        return original


class V72TrajectoryBackend:
    """V72 final backend; retains historical projection keys and threshold."""
    def __init__(self, artifact):
        self.model=V72TrajectoryFinalReliabilityInference(artifact)
        self.threshold=float(artifact['admission_threshold'])

    def reset(self):
        self.model.reset()

    def step(self,X,G,raw_schedule=None,*,room_ids=None):
        p=self.model.step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),
                          raw_schedule=raw_schedule,room_ids=room_ids)
        return dict(**p,vacancy_now=p['p_vacant_now'],
                    vacancy_action=p['p_vacant_action'],threshold=self.threshold)
