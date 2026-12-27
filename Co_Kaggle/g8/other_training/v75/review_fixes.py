"""Narrow optional occupancy failure isolation and after-hours reopening repairs.

Apply after the original timing patch, before emitting the notebook.
"""

def patch_source(src):
    pairs = [
        ("""V75_LEGACY_EOD = False
""", """V75_LEGACY_EOD = False
V75_REVIEW_FIXES_ENABLED = True
"""),
        ("""        if getattr(self,'_v72_model',None) is None:
            self._v72_model=V72Backend(V72_ARTIFACT)
        else:
            self._v72_model.reset()
""", """        try:
            if getattr(self,'_v72_model',None) is None:
                self._v72_model=V72Backend(V72_ARTIFACT)
            else:
                self._v72_model.reset()
        except MemoryError:
            if not V75_REVIEW_FIXES_ENABLED:
                raise
            # A failed reset or allocation leaves the optional model unusable.
            # Do not keep partially updated state; native control stays live.
            self._v72_model=None
"""),
        ("""    def reset(self):
        super().reset()
        self._v72_reset_inference()

    def _v72_tick""", """    def reset(self):
        super().reset()
        self._v72_reset_inference()
        self._v75_closed_tick=None
        self._v75_closed_count=None
        self._v75_closed_run=0

    def _v72_tick"""),
        ("""        if not continuous:
            self._v72_reset_inference()
""", """        if not continuous or (V75_REVIEW_FIXES_ENABLED and self._v72_model is None):
            self._v72_reset_inference()
"""),
        ("""        if V75_RESTORE_NATIVE_CLOSURE:
            # The native V68/V71 method has already handled credible holiday,
            # weekend and business-hour unscheduled arrivals. In particular,
            # it distinguishes ordinary closing (the count may describe the
            # preceding interval) from a new unscheduled arrival.
            return hours
""", """        if V75_RESTORE_NATIVE_CLOSURE:
            # Preserve native holiday/weekend/business-hour protection, while
            # treating a delayed count at ordinary closing as weak evidence.
            if V75_REVIEW_FIXES_ENABLED:
                self._v75_observe_closed_count(baseline,dow,hod,now,people)
                if self._unscheduled_arrival:
                    return None
            return hours
"""),
        ("""    def targets(self,b,now,soon,people):
        self._v72_prediction=None
""", """    def _v75_observe_closed_count(self,baseline,dow,hod,now,people):
        # Causal public aggregate only: tolerate two lagged-positive intervals;
        # persistent positive or a contiguous closed zero->positive confirms
        # service. Preserve existing native protection independently.
        tick=self._v72_call_tick
        valid=(not now and isinstance(tick,(int,np.integer))
               and dow is not None and math.isfinite(hod)
               and v72_valid_total(people)
               and 0 <= baseline.morning < baseline.evening <= 24
               and (tick % 288 < round(baseline.morning*12)
                    or tick % 288 >= round(baseline.evening*12)))
        if not valid:
            self._v75_closed_tick=None
            self._v75_closed_count=None
            self._v75_closed_run=0
            return
        prev=self._v75_closed_tick
        contiguous=(prev is not None and (tick-prev)%(7*288)==1)
        if prev==tick:
            self._v75_closed_tick=None
            self._v75_closed_count=None
            self._v75_closed_run=0
            return
        recent_zero=contiguous and self._v75_closed_count==0
        self._v75_closed_run=(self._v75_closed_run+1 if contiguous else 1) if people>0 else 0
        self._v75_closed_tick=tick
        self._v75_closed_count=people
        if people>0 and (recent_zero or self._v75_closed_run>=3):
            self._unscheduled_arrival=True

    def targets(self,b,now,soon,people):
        self._v72_prediction=None
"""),
        ("""        if contract is not None:
            try:
                if self._v72_mapping_owner is not b:
""", """        if contract is not None and (not V75_REVIEW_FIXES_ENABLED or self._v72_model is not None):
            try:
                if self._v72_mapping_owner is not b:
"""),
        ("""            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
                # Unusable evidence loses only learned vacancy permission,
                # never causes a legacy vacancy inference or a hidden retry.
                self._v72_model.reset()
                self._v72_history=[];self._v72_prev_people=math.nan
                self._v72_ready=False
""", """            except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError) as exc:
                # Quarantine incomplete optional model state. This does not
                # touch the native room tracker or physical dispatch.
                if isinstance(exc,MemoryError):
                    if not V75_REVIEW_FIXES_ENABLED:
                        raise
                    self._v72_model=None
                else:
                    try:
                        self._v72_model.reset()
                    except MemoryError:
                        if not V75_REVIEW_FIXES_ENABLED:
                            raise
                        self._v72_model=None
                self._v72_history=[];self._v72_prev_people=math.nan
                self._v72_ready=False
                self._v72_prediction=None
                self._v72_room_valid=None
""")
    ]
    for old,new in pairs:
        if src.count(old)!=1:
            raise ValueError(f'Expected unique review anchor: {old[:90]}')
        src=src.replace(old,new,1)
    compile(src,'<V75 reviewed>','exec')
    return src
