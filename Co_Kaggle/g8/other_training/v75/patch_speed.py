"""Equivalent finite candidate comparison and lazy stateless nominal V23 dispatch.

Designed for the pinned V75 adaptive base, with independent ablation switch.
"""
NOMINAL_OLD = """        nominal = self.baseline.get_action(obs)
        return self.actor.apply(self.baseline, obs, nominal)"""
NOMINAL_NEW = """        # V23 is observation-only. The adaptive path never consumes its
        # nominal command unless it enters the validated fallback path.
        nominal = (None if V75_MPC_SPEED_ENABLED and type(self.actor) is AdaptiveBuildingActor
                   else self.baseline.get_action(obs))
        return self.actor.apply(self.baseline, obs, nominal)"""
FALLBACK_OLD = """            self.reset()
            return self.parent.apply(baseline, obs, nominal)

        self.ctx_outdoor = outdoor"""
FALLBACK_NEW = """            # Materialize the exact original V23 nominal before any lower
            # actor can change baseline settings or read the command.
            if nominal is None:
                nominal = baseline.get_action(obs)
            self.reset()
            return self.parent.apply(baseline, obs, nominal)

        self.ctx_outdoor = outdoor"""
DUP_OLD = """                if any(np.allclose(row[:3],old[:3],rtol=0.,atol=1e-10)
                       and np.allclose(row[3],old[3],rtol=0.,atol=1e-10)
                       and np.allclose(row[5],old[5],rtol=0.,atol=1e-10) for old in rows):"""
DUP_NEW = """                if any(_v75_candidate_equal(row, old) for old in rows):"""
HELPERS = '''
V75_MPC_SPEED_ENABLED = True

def _v75_candidate_equal(row, old):
    """Same order and tolerance as np.allclose(rtol=0, atol=1e-10).

    Candidate rows have already passed finite physical bounds; direct
    subtraction also preserves rejection of nonfinite differences.
    """
    if not V75_MPC_SPEED_ENABLED:
        return (np.allclose(row[:3],old[:3],rtol=0.,atol=1e-10)
                and np.allclose(row[3],old[3],rtol=0.,atol=1e-10)
                and np.allclose(row[5],old[5],rtol=0.,atol=1e-10))
    return (abs(row[0]-old[0])<=1e-10 and abs(row[1]-old[1])<=1e-10
            and abs(row[2]-old[2])<=1e-10
            and np.all(np.abs(row[3]-old[3])<=1e-10)
            and np.all(np.abs(row[5]-old[5])<=1e-10))
'''

def patch_source(src, enabled=True):
    """Patch exact unique nominal and fallback anchors, two duplicate sites."""
    for old,new,count in ((NOMINAL_OLD,NOMINAL_NEW,1),
                          (FALLBACK_OLD,FALLBACK_NEW,1),
                          (DUP_OLD,DUP_NEW,2)):
        if src.count(old)!=count:
            raise ValueError(f'Unexpected V75 speed patch anchor count: {src.count(old)} != {count}')
        src=src.replace(old,new)
    helper=HELPERS.replace('V75_MPC_SPEED_ENABLED = True',f'V75_MPC_SPEED_ENABLED = {bool(enabled)}',1)
    src=src+'\n'+helper+'\n'
    compile(src,'<V75 MPC speed patched source>','exec')
    return src
