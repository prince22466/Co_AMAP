"""Lossless array batching for V76 action selection (no ablated menu or reduced precision)."""
from __future__ import annotations

PROJECT_ROWS = '''
    def _v76_project_rows(self, limits, recirc, peak, air, sat, returning, outside, lower, low):
        """The scalar _project_running equations, broadcast across running candidates only."""
        r = np.where(limits.max_recirc < recirc, limits.max_recirc, recirc)
        p = np.where(limits.min_peak > peak, limits.min_peak, peak)
        air_scale = (self.AIR * p)[:, None]
        damper = np.clip(air / air_scale, limits.min_damper, 1.0)
        air = air_scale * damper
        mixed = r * returning + (1.0 - r) * outside
        supply = np.where(mixed < sat, mixed, sat)[:, None]
        heat = np.clip(lower - air * (supply - low), 0.0, air * (self.DISCHARGE - supply))
        valve = np.minimum(1.0, heat / (self.WATER * (350.0 - supply)))
        return r, p, damper, air, valve

'''
PRIMARY_OLD = '''        if limits is not None:
            for i in np.flatnonzero(run0):
                recirc0[i], peak0[i], dampers[i], air0[i], valve0[i] = self._project_running(
                    limits, recirc0[i], peak0[i], air0[i], sat0[i], returning, outside, lower, low
                )'''
PRIMARY_NEW = '''        if limits is not None:
            live = np.flatnonzero(run0)
            if live.size:
                r, p, d, a, v = self._v76_project_rows(
                    limits, recirc0[live], peak0[live], air0[live], sat0[live],
                    returning, outside, lower, low)
                recirc0[live], peak0[live], air0[live], valve0[live] = r, p, a, v
                for j, i in enumerate(live):
                    dampers[i] = d[j]'''
SECONDARY_NEW = '''            live = np.flatnonzero(rr)
            if not live.size:
                continue
            s, r, p = ss[live], cc[live], pp[live]
            if limits is None:
                dm = np.stack([dd[i] for i in live])
                ar, vl = aa[live], vv[live]
            else:
                r, p, dm, ar, vl = self._v76_project_rows(
                    limits, r, p, aa[live], s, returning, outside, l, a)
            # Every predicate from the original per-row guard, along the room axis.
            # Negate its ">" tests explicitly (including NaN comparison semantics).
            feasible = (np.isfinite(dm).all(1) & np.isfinite(ar).all(1) & np.isfinite(vl).all(1)
                        & np.isfinite(s) & np.isfinite(r) & np.isfinite(p)
                        & (p>0.) & (p<=math.sqrt(10.)) & (s>=285.) & (s<=305.) & (r>=0.) & (r<=.70)
                        & (dm>=0.).all(1) & (dm<=1.).all(1) & (vl>=0.).all(1) & (vl<=1.).all(1)
                        & np.isclose(ar, (self.AIR*p)[:,None]*dm, rtol=1e-8, atol=1e-8).all(1)
                        & ~(vl.sum(axis=1)>native_sum+1e-12) & ~(vl.max(axis=1)>native_max+1e-12))
            keep = np.flatnonzero(feasible)
            if not keep.size:
                continue
            qs = 295.+10.*((s[keep]-295.)/10.).astype(np.float32).astype(float)
            qr = np.minimum(((2.*r[keep]-1.).astype(np.float32).astype(float)+1.)/2., .70)
            pq = 5.*((.2*p[keep]*p[keep]-1.).astype(np.float32).astype(float)+1.)
            qd = ((2.*dm[keep]-1.).astype(np.float32).astype(float)+1.)/2.
            for j, k in enumerate(keep):
                # Use the same scalar libm sqrt as the original.
                qp = math.sqrt(max(0., float(pq[j])))
                qar = self.AIR * qp * qd[j]
                row = (float(qs[j]), float(qr[j]), qp, qd[j], qar, vl[k], kind+'_'+labels[live[k]])
                if any(_v75_candidate_equal(row, old) for old in rows):
                    continue
                rows.append(row)
'''
OLD_COST = '''            resource[:,0] += w_elec[h] * (fan_kw + chill_kw + pump_kw)
            resource[:,1] += w_gas[h] * gas_kw
            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw'''
NEW_COST = '''            elec_step = w_elec[h] * (fan_kw + chill_kw + pump_kw)
            gas_step = w_gas[h] * gas_kw
            resource[:,0] += elec_step
            resource[:,1] += gas_step
            step_loss = elec_step + gas_step'''
BIND_DRIFT = '''
    def _v76_bind_rollout_drift(self, outdoor, sl, reference):
        """Freeze only the geometry terms invariant within this one rollout."""
        shared = self.shared[sl]
        reference_neighbors = shared @ reference
        reference_rooms = reference[sl]
        shared_t = shared[:, sl].T
        exterior = self.rates[0, sl] * self.exterior[sl]
        adjacent = self.rates[1, sl]
        total = self.total[sl]
        _, we, wa, wb = self.weights[:, sl]
        def drift(temperature):
            neighbors = reference_neighbors + (temperature - reference_rooms) @ shared_t
            ext = exterior * (outdoor - temperature)
            adj = adjacent * (neighbors - total * temperature)
            return (we * np.clip(ext, -0.25, 0.25) + wa * np.clip(adj, -0.25, 0.25)
                    + wb * np.clip(ext + adj, -0.25, 0.25))
        return drift
'''
HORIZON_NEW = '''        steps = self.horizon
        # After the final occupied step, when terminal scoring is absent,
        # only scratch temperatures change. Validity, paths and scores do not.
        if steps > 1 and not occ[steps - 1] and not (term_scale > 0. and occ[steps]):
            active_steps = np.flatnonzero(occ[:steps])
            steps = max(1, int(active_steps[-1]) + 1) if active_steps.size else 1
        wall_drift = None
        if steps > 1 and self.response.geometry_control and self.response.wall_forecast is not None:
            walls, ref = self.response.walls, self.response.prev_current
            if type(walls) is WallExchange and ref is not None and 'drift' not in vars(walls):
                wall_drift = walls._v76_bind_rollout_drift(outside, sl, ref)
            else:
                wall_drift = lambda x: walls.drift(x, outside, sl, ref)
        for h in range(steps):
            if h > 0:
                # The first step already includes wall exchange in idle.
                if wall_drift is not None:
                    free = free + wall_drift(x)'''
HORIZON_OLD = '''        for h in range(self.horizon):
            if h > 0:
                # The first step already includes wall exchange in idle.
                if self.response.geometry_control and self.response.wall_forecast is not None:
                    free = free + self.response.walls.drift(x, outside, sl, self.response.prev_current)'''
def patch_source(src: str) -> str:
    def sub(a,b,n=1):
        nonlocal src
        if src.count(a)!=n:
            raise ValueError(f'expected {n} selector anchors, found {src.count(a)}: {a[:80]}')
        src=src.replace(a,b)
    sub('    def _running_limits(self):',PROJECT_ROWS+'    def _running_limits(self):')
    sub(PRIMARY_OLD,PRIMARY_NEW)
    start='            for i in np.flatnonzero(rr):\n                r,p,dm,ar,vl='
    end='        # New round-2 hypothesis bank'
    i=src.index(start); j=src.index(end,i)
    sub(src[i:j],SECONDARY_NEW)
    hook='\n\nclass AdaptiveMaterialZoneResponse(ZoneResponse):'
    sub(hook,'\n'+BIND_DRIFT+hook)
    sub(HORIZON_OLD,HORIZON_NEW,2)
    sub('            ret_actual = (x @ w_a) + ret_off',
        '            ret_actual = (ret_h if h else x @ w_a) + ret_off',2)
    sub(OLD_COST,NEW_COST)
    return src
