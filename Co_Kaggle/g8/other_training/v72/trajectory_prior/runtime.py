"""Public experimental V72 count predictor; old admission path unchanged."""
import copy
import math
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
        self._reset_trajectory_context()

    def _reset_trajectory_context(self):
        # Dropping the optional bank is allocation-free. Reconstruct it lazily
        # outside the original observer's step so even a shadow allocation
        # failure cannot invalidate the native guarded forecast/admission.
        self.trajectory_history = None
        self._observer_rows = None
        self._observer_key = None
        self._observer_tick = None
        self._observer_identity_untrusted = False

    def __deepcopy__(self, memo):
        # V71 may snapshot the speculative actor before choosing an action.
        # An optional-bank copy failure must not abort that native transaction.
        # Copy every original observer field normally; only the bank abstains.
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k != 'trajectory_history':
                setattr(new,k,copy.deepcopy(v,memo))
                continue
            try:
                new.trajectory_history = copy.deepcopy(v,memo)
            except Exception:
                memo.pop(id(v),None)
                new.trajectory_history = None
        return new

    def reset(self):
        super().reset()
        self._reset_trajectory_context()

    @staticmethod
    def _room_key(X, room_ids):
        if room_ids is not None:
            if isinstance(room_ids, (str, bytes)):
                raise ValueError('ordered room-id sequence required')
            supplied = tuple(room_ids)
            if any(v is None or isinstance(v,(list,tuple,dict,set,np.ndarray)) or
                   (isinstance(v,(float,np.floating)) and not math.isfinite(float(v))) or
                   not str(v).strip() for v in supplied):
                raise ValueError('missing or malformed public room id')
            ids = tuple(str(v) for v in supplied)
            if len(ids) != len(X) or len(set(ids)) != len(ids):
                raise ValueError('unique ordered public room ids required')
            return ids
        # Public static geometry only; used solely to detect mapping changes,
        # not as a learned room identity. Caller retains stable room order;
        # identical-geometry room permutations require explicit room_ids/reset.
        geometry = np.asarray(X, dtype=np.float32)[:,22:25]
        return np.where(np.isfinite(geometry), geometry, np.float32(np.nan)).tobytes()

    @staticmethod
    def _public_tick(G, G_valid):
        # Independent guard, not a call into the optional trajectory bank.
        # The organizer presents only local weekday and cyclic hour.
        if G_valid is not None and not (bool(G_valid[4]) and bool(G_valid[5])):
            return None
        hour,weekday=float(G[4]),float(G[5])
        if not (math.isfinite(hour) and math.isfinite(weekday)):
            return None
        v=12.*hour; n,wd=round(v),round(weekday)
        if (abs(v-n)>1.e-3 or abs(weekday-wd)>1.e-3 or
                not(0<=n<=288 and 0<=wd<=6)):
            return None
        return int(wd)*288+int(n)%288

    @staticmethod
    def _unsupported_prediction(reason, error_type=None):
        out = {'supported':False,'reason':reason,'controller_uses_prediction':False,
               'current':None,'future_60min':None}
        if error_type is not None:out['error_type']=error_type
        return out

    def step(self, X, G, X_valid=None, G_valid=None, raw_schedule=None, *,
             reset=False, room_ids=None):
        # Establish the identity and interval BEFORE the sequential state is
        # advanced. A validated changed mapping or noncontiguous public clock
        # invalidates position/lag evidence in both models, not just the bank.
        # This is redundant on the normal organizer path (actor already resets
        # on gaps/new scenarios) but essential for callers of the bare API.
        key = None;tick = None;key_error = None;clock_error = None
        try:
            key = self._room_key(X,room_ids)
        except Exception as exc:
            key_error = type(exc).__name__
        try:
            tick = self._public_tick(G,G_valid)
        except Exception as exc:
            clock_error = type(exc).__name__
        rows = len(X)
        if self._observer_rows is not None:
            changed_rows = rows != self._observer_rows
            changed_key = key is not None and (self._observer_identity_untrusted or
                           (self._observer_key is not None and key != self._observer_key))
            broken_clock = (clock_error is None and
                            (tick is None or self._observer_tick is None or
                             (tick-self._observer_tick)%(7*288)!=1))
            reset = bool(reset or changed_rows or changed_key or broken_clock)
        # Do not catch original-model errors in the shadow exception handler.
        original = super().step(X,G,X_valid,G_valid,raw_schedule,reset=reset)
        if not original.get('supported',False) or self.base._trajectory_raw_frame is None:
            self._reset_trajectory_context()
            original['count_prediction'] = self._unsupported_prediction('original_guard_unsupported')
            return original
        self._observer_rows = rows
        if key is not None:
            self._observer_key = key
            self._observer_identity_untrusted = False
        elif room_ids is not None and key_error is not None:
            # This ambiguous frame cannot authenticate room correspondence.
            # Preserve its old output, but the next verified mapping starts
            # fresh before old positional state is consumed again.
            self._observer_identity_untrusted = True
        self._observer_tick = tick
        # The old predictor is already computed, and no new optional code
        # may invalidate it or its state. Includes exceptional memory failure.
        try:
            if key_error is not None or clock_error is not None:
                self.trajectory_history = None
                error = key_error or clock_error
                reason = 'invalid_room_identity' if key_error is not None else 'invalid_shadow_clock'
                original['count_prediction'] = self._unsupported_prediction(reason,error)
            else:
                if self.trajectory_history is None:self.trajectory_history = V72TrajectoryHistory()
                posterior,factor = self.base._trajectory_raw_frame
                hour, weekday = (G[4],G[5]) if tick is not None else (np.nan,np.nan)
                original['count_prediction'] = self.trajectory_history.step(posterior,factor,G[0],hour,weekday,key)
        except Exception as exc:
            # The observer state and every old field remain exactly as computed.
            # Do not call arbitrary shadow reset code again on an error path.
            self.trajectory_history = None
            original['count_prediction'] = self._unsupported_prediction('shadow_prediction_exception',type(exc).__name__)
        return original


class V72TrajectoryBackend:
    """V72 final backend; retains historical projection keys and threshold."""
    def __init__(self, artifact):
        self.model=V72TrajectoryFinalReliabilityInference(artifact)
        self.threshold=float(artifact['admission_threshold'])

    def reset(self):
        self.model.reset()

    def step(self,X,G,raw_schedule=None,*,room_ids=None,reset=False):
        p=self.model.step(X,G,X_valid=np.isfinite(X),G_valid=np.isfinite(G),
                          raw_schedule=raw_schedule,room_ids=room_ids,reset=reset)
        return dict(**p,vacancy_now=p['p_vacant_now'],
                    vacancy_action=p['p_vacant_action'],threshold=self.threshold)
