"""Reuse a HiGHS simplex basis while changing fixed-contact wall bounds."""

from time import perf_counter
from types import SimpleNamespace

import highspy as highs
import numpy as np
from scipy.sparse import vstack

from .contact_lp import Contacts


OFFSETS = (0, 0.002, 0.005, 0.01, 0.02, 0.01, 0, -0.002, -0.005, -0.01, -0.02, -0.01, 0)
MODES = ("cold-simplex", "cold-ipm", "warm-simplex")
MATRIX_TOLERANCE = 1e-12
RESIDUAL_LIMIT = 2e-8


def check_status(status):
    if status != highs.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS call returned {status}")


class WallSweep:
    def __init__(self, source, trust=0.06):
        self.contacts = model = Contacts(np.asarray(source, dtype=float), trust)
        pairs = model.pair_constraints(np.arange(len(model.i)), model.axis)
        self.matrix = vstack((pairs, model.walls), format="csr")
        self.matrix.eliminate_zeros()
        self.solver_matrix = self.matrix.copy()
        self.solver_matrix.data[np.abs(self.solver_matrix.data) <= MATRIX_TOLERANCE] = 0
        self.solver_matrix.eliminate_zeros()
        self.rhs = np.r_[model.room, model.wall_room]
        self.lower_rows = np.full(len(self.rhs), -highs.kHighsInf)
        self.wall_rows = np.arange(len(self.rhs) - 2 * model.n, len(self.rhs), dtype=np.int32)

    def rhs_at(self, offset):
        room = self.rhs.copy()
        middle = self.contacts.n
        room[self.wall_rows[:middle]] += offset
        room[self.wall_rows[middle:]] -= offset
        return room

    def load(self, rhs, mode, seconds):
        model, matrix = self.contacts, self.solver_matrix
        lp = highs.HighsLp()
        lp.num_col_, lp.num_row_ = matrix.shape[1], matrix.shape[0]
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = model.cost, model.lower, model.upper
        lp.row_lower_, lp.row_upper_ = self.lower_rows, rhs
        lp.a_matrix_.format_ = highs.MatrixFormat.kRowwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = matrix.indptr, matrix.indices, matrix.data
        solver = highs.Highs()
        options = {"output_flag": False, "threads": 1, "time_limit": seconds,
                   "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9,
                   "small_matrix_value": MATRIX_TOLERANCE,
                   "solver": "ipm" if mode == "cold-ipm" else "simplex", "simplex_strategy": 1}
        for name, value in options.items():
            check_status(solver.setOptionValue(name, value))
        check_status(solver.passModel(lp))
        return solver

    def sweep(self, mode, seconds, offsets=OFFSETS):
        solver = None
        for offset in offsets:
            started = perf_counter()
            rhs = self.rhs_at(offset)
            reused_basis = False
            if solver is None or mode != "warm-simplex":
                solver = self.load(rhs, mode, seconds)
            else:
                check_status(solver.changeRowsBounds(len(self.wall_rows), self.wall_rows,
                                                     self.lower_rows[self.wall_rows], rhs[self.wall_rows]))
                # HiGHS tracks the time limit against this solver's accumulated runtime.
                check_status(solver.setOptionValue("time_limit", solver.getRunTime() + seconds))
                reused_basis = solver.getBasis().valid
            status, values, residual = self.solve(solver, rhs)
            fallback = ""
            if residual is not None and residual > RESIDUAL_LIMIT:
                fallback = "cold-simplex" if reused_basis else ("cold-ipm" if mode != "cold-ipm" else "cold-simplex")
                solver = self.load(rhs, fallback, seconds)
                status, values, residual = self.solve(solver, rhs)
                if residual is not None and residual > RESIDUAL_LIMIT and fallback == "cold-simplex":
                    # Near-degenerate bases can amplify numerical errors after wall changes.
                    fallback = "cold-ipm"
                    solver = self.load(rhs, fallback, seconds)
                    status, values, residual = self.solve(solver, rhs)
            details = solver.getInfo()
            if fallback == "cold-ipm" and mode == "warm-simplex":
                solver = None
            elapsed = perf_counter() - started
            pose, length, objective = None, None, None
            if values is not None and residual <= RESIDUAL_LIMIT:
                objective = float(values[-1])
                length, pose = self.contacts.realized(SimpleNamespace(x=values))
            yield {"offset": offset, "mode": mode, "basis_reused": reused_basis,
                   "status": "Rejected residual" if residual is not None and residual > RESIDUAL_LIMIT else status.name[1:],
                   "fallback": fallback, "seconds": elapsed,
                   "simplex_iterations": details.simplex_iteration_count, "ipm_iterations": details.ipm_iteration_count,
                   "objective": objective, "residual": residual, "realized_side": length}, pose

    def solve(self, solver, rhs):
        solver.run()
        status = solver.getModelStatus()
        if status != highs.HighsModelStatus.kOptimal:
            return status, None, None
        values = np.asarray(solver.getSolution().col_value)
        if not np.all(np.isfinite(values)):
            return status, None, np.inf
        residual = float(max((self.matrix @ values - rhs).max(), (values - self.contacts.upper).max(),
                             (self.contacts.lower - values).max()))
        return status, values, residual
