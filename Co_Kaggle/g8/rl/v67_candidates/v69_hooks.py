"""Insert two explicit joint-planning hooks into the pinned, standalone V67 source."""


def instrument(source):
    anchors = [
        ("        if forecast_risk:\n            key = \"forecast_handled_by_mpc\"",
         "        if not forecast_risk and run0[best_idx] and np.any(valve0[best_idx] > 0):\n"
         "            self._v69_record(unit, sl, best_idx, costs, run0, sat0, recirc0, peak0,\n"
         "                             dampers, air0, valve0, current, idle, gain, outside,\n"
         "                             w_area, real_low, real_high)\n"),
        ("        peak = float(valves.max())\n        if peak > 0.0:\n            self.heated_steps_ago",
         "        self._v69_joint_first_step(air, intercept, valves, continuous)\n"),
    ]
    for anchor, before in anchors:
        if source.count(anchor) != 1:
            raise ValueError(f'Unsupported V67 joint-planning boundary: {anchor!r}')
        source = source.replace(anchor, before + anchor)
    return source
