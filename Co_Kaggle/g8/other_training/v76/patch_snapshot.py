"""Keep retained-tank snapshot allocation failures on the existing real-frame path."""
OLD = """                rollback=_v71_copy.deepcopy(a,memo={id(b):b,id(self.building_meta_data):self.building_meta_data,id(self.action_spec):self.action_spec,**{id(u):u for u in b.ahus}})
                x=np.array(obs,copy=True);x[idx]=np.float32(s.reference)"""
NEW = """                # Do not commit the snapshot/virtual frame until both are
                # allocated. No speculative dispatch has happened yet.
                try:
                    snapshot=_v71_copy.deepcopy(a,memo={id(b):b,id(self.building_meta_data):self.building_meta_data,id(self.action_spec):self.action_spec,**{id(u):u for u in b.ahus}})
                    virtual=np.array(obs,copy=True);virtual[idx]=np.float32(s.reference)
                except MemoryError:
                    if not V76_SNAPSHOT_GUARD_ENABLED:
                        raise
                    # Existing no-snapshot branch below marks the retained
                    # reference unverified and drops storage support. Release
                    # any partial snapshot before the single real dispatch.
                    snapshot=None;virtual=None
                else:
                    rollback=snapshot;x=virtual"""
# Drop the additional references after commit so later rollback=None frees them.
NEW += "\n                snapshot=None;virtual=None"
def patch_source(src):
    if src.count(OLD)!=1:
        raise ValueError('Expected exactly one retained-tank snapshot anchor')
    src=src.replace(OLD,NEW,1)
    anchor='V75_REVIEW_FIXES_ENABLED = True'
    if src.count(anchor)!=1:
        raise ValueError('Expected exactly one V75 review flag anchor')
    src=src.replace(anchor,anchor+'\nV76_SNAPSHOT_GUARD_ENABLED = True',1)
    compile(src,'<snapshot guard>','exec')
    return src
