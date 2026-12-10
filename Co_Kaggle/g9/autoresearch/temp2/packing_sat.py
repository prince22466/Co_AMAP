"""Solve finite square-placement problems using geometric clique covers and SAT."""

from collections import defaultdict
from threading import Timer
import time

import numpy as np
from pysat.card import CardEnc, EncType
from pysat.solvers import Solver


def spatial_cover(points):
    best = [[i] for i in range(len(points))]
    for angle in (0, np.pi / 8, np.pi / 4):
        c, s = np.cos(angle), np.sin(angle)
        xy = points @ np.array([[c, s], [-s, c]])
        for dx in (0, 0.23, 0.46):
            for dy in (0, 0.23, 0.46):
                # The diameter of a cell is below the diameter of a square's inscribed disk.
                cells = np.floor((xy + [dx, dy]) / 0.70).astype(int)
                cover = defaultdict(list)
                for i, cell in enumerate(cells):
                    cover[tuple(cell)].append(i)
                if len(cover) < len(best):
                    best = list(cover.values())
    return best


def first_bit(mask):
    return (mask & -mask).bit_length() - 1


def greedy_cover(adjacency, order):
    packed = np.packbits(adjacency[np.ix_(order, order)], axis=1, bitorder="little")
    rows = [int.from_bytes(row.tobytes(), "little") for row in packed]
    available = (1 << len(order)) - 1
    result = []
    while available:
        compatible = available
        group = []
        while compatible:
            next_site = first_bit(compatible)
            group.append(int(order[next_site]))
            available &= ~(1 << next_site)
            compatible &= rows[next_site]
        result.append(group)
    return result


def choose_cover(points, edge_i, edge_j, originals):
    n = len(points)
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[edge_i, edge_j] = True
    adjacency[edge_j, edge_i] = True
    degree = adjacency.sum(axis=1)
    by_degree = np.argsort(degree, kind="stable")
    by_original = np.lexsort((degree, ~originals))
    return min((spatial_cover(points), greedy_cover(adjacency, by_degree),
                greedy_cover(adjacency, by_original)), key=len)


def select(candidates, original, edge_i, edge_j, need, seconds, max_replacements=None, *, changed=None, min_changed=0):
    begin = time.perf_counter()
    n = len(candidates)
    original_rows = set(map(tuple, np.round(original, 8)))
    originals = np.array([tuple(row) in original_rows for row in np.round(candidates, 8)])
    cover = choose_cover(candidates[:, :2], edge_i, edge_j, originals)
    if len(cover) < need:
        return None, "cover_bound", len(cover), time.perf_counter() - begin, 0.0

    # Each clique has at most one occupied site. Its group variable tracks occupancy.
    # A cardinality constraint over groups thus counts selected squares exactly.
    top = n + len(cover)
    group_ids = list(range(n + 1, top + 1))
    cardinality = CardEnc.atleast(group_ids, bound=need, top_id=top, encoding=EncType.seqcounter)
    retain = None
    if max_replacements is not None:
        present = np.flatnonzero(originals)
        budget = max_replacements - (len(original) - len(present))
        if budget < 0:
            return None, "replacement_bound", len(cover), time.perf_counter() - begin, 0.0
        retain = CardEnc.atmost([-int(i) - 1 for i in present], bound=budget,
                                 top_id=cardinality.nv, encoding=EncType.seqcounter)
    alternatives = None
    if min_changed:
        if changed is None or int(np.count_nonzero(changed)) < min_changed:
            return None, "change_bound", len(cover), time.perf_counter() - begin, 0.0
        top_id = max(cardinality.nv, retain.nv if retain is not None else top)
        alternatives = CardEnc.atleast(
            [int(i) + 1 for i in np.flatnonzero(changed)], bound=min_changed,
            top_id=top_id, encoding=EncType.seqcounter,
        )
    with Solver(name="g4") as solver:
        for group_id, group in zip(group_ids, cover, strict=True):
            sites = [i + 1 for i in group]
            solver.add_clause([-group_id, *sites])
            for lit in sites:
                solver.add_clause([-lit, group_id])
        solver.append_formula(cardinality.clauses)
        if retain is not None:
            solver.append_formula(retain.clauses)
        if alternatives is not None:
            solver.append_formula(alternatives.clauses)
        for i, j in zip(edge_i, edge_j, strict=True):
            solver.add_clause([-int(i) - 1, -int(j) - 1])
        solver.set_phases([i + 1 if present else -i - 1 for i, present in enumerate(originals)])
        setup = time.perf_counter() - begin
        clock = time.perf_counter()
        timer = Timer(seconds, solver.interrupt)
        timer.start()
        try:
            decision = solver.solve_limited(expect_interrupt=True)
        finally:
            timer.cancel()
            timer.join()
        elapsed = time.perf_counter() - clock
        if decision is None:
            return None, "timeout", len(cover), setup, elapsed
        if not decision:
            return None, "unsat", len(cover), setup, elapsed
        sites = [lit - 1 for lit in solver.get_model() if 1 <= lit <= n]
        if len(sites) < need:
            raise RuntimeError("SAT model returned too few sites")
        if max_replacements is not None:
            sites.sort(key=lambda i: not originals[i])
        if min_changed:
            sites.sort(key=lambda i: not changed[i])
        return candidates[sites[:need]], "sat", len(cover), setup, elapsed
