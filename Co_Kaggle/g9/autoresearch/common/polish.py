"""Tighten known packings using separating-axis constraints and linear programs."""

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .geometry import grid_side


CLEARANCE = 2.5e-8
GAIN_FLOOR = 5e-9
TRUST_XY = 0.065


def half_extent(angles):
    return (np.abs(np.cos(angles)) + np.abs(np.sin(angles))) / 2


def spans(placement):
    half = half_extent(placement[:, 2, None])
    return (placement[:, :2] + half).max(axis=0) - (placement[:, :2] - half).min(axis=0)


def normalize(placement):
    normalized = placement.copy()
    normalized[:, 2] = (normalized[:, 2] + np.pi / 4) % (np.pi / 2) - np.pi / 4
    half = half_extent(normalized[:, 2, None])
    normalized[:, :2] -= (normalized[:, :2] - half).min(axis=0)
    return normalized


def pair_geometry(placement, radius):
    pairs = cKDTree(placement[:, :2]).query_pairs(radius, p=np.inf, output_type="ndarray")
    i, j = pairs.T
    a = placement[:, 2]
    c, s = np.cos(a), np.sin(a)
    dx, dy = (placement[j, :2] - placement[i, :2]).T
    axis_x = np.column_stack((c[i], -s[i], c[j], -s[j]))
    axis_y = np.column_stack((s[i], c[i], s[j], c[j]))
    dot = axis_x * dx[:, None] + axis_y * dy[:, None]
    relative = a[j] - a[i]
    support = (1 + np.abs(np.cos(relative)) + np.abs(np.sin(relative))) / 2
    return i, j, dx, dy, axis_x, axis_y, dot, relative, support


def add_clearance(placement):
    """Choose one uniform center dilation to meet the requested pair gap."""
    i, j, _, _, _, _, dot, _, support = pair_geometry(placement, 1.45)
    if not len(i):
        return placement
    strongest = np.max(np.abs(dot), axis=1)
    if np.min(strongest) < 0.5:
        return None
    scale = max(1.0, np.max((support + CLEARANCE) / strongest))
    if scale > 1.004:
        return None
    result = placement.copy()
    result[:, :2] *= scale
    return result


def linear_step(placement, angle_trust, rng=None, dimensions=(0, 0), time_limit=3.0, *,
                release_upright=False, method="highs-ds", fixed_side=None,
                position_trust=TRUST_XY, face_window=None, fixed_angles=None, movable=None):
    """Linearize one packing step, optionally freezing the tiles outside a movable mask."""
    n = len(placement)
    x, y, angle = placement.T
    left = np.arange(n)
    side_index = 3 * n
    elastic = fixed_side is not None
    side = fixed_side if elastic else max(spans(placement) - dimensions)
    c, s = np.cos(angle), np.sin(angle)
    if release_upright:
        # Both wall supports must hold when a square can turn through zero.
        wall_support = [((c + direction*s) / 2, (-s + direction*c) / 2) for direction in (-1, 1)]
    else:
        wall_support = [(half_extent(angle), (np.sign(s) * c - s) / 2)]
    i, j, dx, dy, ax, ay, dot, relative, support = pair_geometry(
        placement, np.sqrt(2) + 2 * position_trust + 1e-6
    )
    if movable is not None:
        movable = np.asarray(movable, dtype=bool)
        affected = movable[i] | movable[j]
        i, j, dx, dy, ax, ay, dot, relative, support = (
            values[affected] for values in (i, j, dx, dy, ax, ay, dot, relative, support)
        )
        left = left[movable]
    rank = np.abs(dot) - support[:, None]
    if rng is not None:
        if face_window is None:
            rank += rng.uniform(0, 0.035, rank.shape)
        else:
            center, radius = face_window
            midpoint = (placement[i, :2] + placement[j, :2]) / 2
            local = (np.abs(midpoint - center) <= radius).all(axis=1)
            rank[local] += rng.uniform(0, 0.035, (int(local.sum()), rank.shape[1]))
    choice = np.argmax(rank, axis=1)
    row = np.arange(len(i))
    direction = np.where(dot[row, choice] >= 0, 1.0, -1.0)
    ax = ax[row, choice] * direction
    ay = ay[row, choice] * direction
    projection = dx * ax + dy * ay
    projection_prime = -dx * ay + dy * ax

    rhs = []
    matrix_rows, matrix_cols, matrix_values = [], [], []

    def constraints(bound, columns, coefficients):
        start = sum(len(part) for part in rhs)
        indexes = np.arange(start, start + len(bound))
        rhs.append(bound)
        for column, coefficient in zip(columns, coefficients, strict=True):
            matrix_rows.append(indexes)
            matrix_cols.append(np.broadcast_to(column, indexes.shape))
            matrix_values.append(np.broadcast_to(coefficient, indexes.shape))

    cosine, sine = np.cos(relative), np.sin(relative)
    for sign_cosine in (-1, 1):
        for sign_sine in (-1, 1):
            near = ((sign_cosine * cosine >= -2 * angle_trust)
                    & (sign_sine * sine >= -2 * angle_trust))
            ii, jj = i[near], j[near]
            cos_near, sin_near = cosine[near], sine[near]
            support_branch = (1 + sign_cosine * cos_near + sign_sine * sin_near) / 2
            support_prime = (-sign_cosine * sin_near + sign_sine * cos_near) / 2
            grad_i = (choice[near] < 2) * projection_prime[near] + support_prime
            grad_j = (choice[near] >= 2) * projection_prime[near] - support_prime
            cols = (ii, jj, n + ii, n + jj, 2 * n + ii, 2 * n + jj)
            values = (ax[near], -ax[near], ay[near], -ay[near], -grad_i, -grad_j)
            if elastic:
                # The last variable relaxes every contact or wall by a common amount.
                cols, values = (*cols, side_index), (*values, -1)
            constraints(projection[near] - support_branch - CLEARANCE, cols, values)

    for axis, coord in enumerate((x, y)):
        columns = left + axis * n
        for half, half_prime in wall_support:
            if elastic:
                constraints(coord[left] - half[left], (columns, 2 * n + left, side_index),
                            (-1, half_prime[left], -1))
            else:
                constraints(coord[left] - half[left], (columns, 2 * n + left), (-1, half_prime[left]))
            constraints(dimensions[axis] + side - coord[left] - half[left], (columns, 2 * n + left, side_index),
                        (1, half_prime[left], -1))

    b = np.concatenate(rhs)
    matrix = coo_matrix(
        (np.concatenate(matrix_values), (np.concatenate(matrix_rows), np.concatenate(matrix_cols))),
        shape=(len(b), 3 * n + 1),
    ).tocsc()
    matrix.eliminate_zeros()
    cost = np.zeros(3 * n + 1)
    cost[-1] = 1
    angle_limits = np.full(n, angle_trust) if release_upright else np.minimum(angle_trust, np.abs(angle) / 2)
    if fixed_angles is not None:
        angle_limits[fixed_angles] = 0.0
    position_limits = np.full(n, position_trust)
    if movable is not None:
        angle_limits[~movable] = 0.0
        position_limits[~movable] = 0.0
    last_bound = (0, None) if elastic else (-0.15, 0.04)
    limits = ([(-limit, limit) for limit in position_limits] * 2
              + [(-limit, limit) for limit in angle_limits] + [last_bound])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        solution = linprog(cost, A_ub=matrix, b_ub=b, bounds=limits, method=method,
                           options={"primal_feasibility_tolerance": 1e-9, "threads": 1,
                                    "time_limit": time_limit})
    if solution.success:
        return solution.x[:-1].reshape(3, n).T
    return None


def try_step(placement, angle_trust, rng=None, dimensions=(0, 0), *,
             release_upright=False, method="highs-ds"):
    delta = linear_step(placement, angle_trust, rng, dimensions, release_upright=release_upright, method=method)
    if delta is None:
        return placement
    best_side = max(spans(placement) - dimensions)
    best = placement
    for fraction in (1, 0.5, 0.25, 0.125):
        trial = add_clearance(normalize(placement + fraction * delta))
        if trial is None:
            continue
        length = max(spans(trial) - dimensions)
        if length < best_side - GAIN_FLOOR:
            best_side, best = length, trial
        if fraction == 1 and best is trial and angle_trust == 0:
            break
    return best


def polish(job):
    n, original, rounds = job
    initial = np.asarray(original, dtype=float)
    original_side = min(grid_side(n), max(spans(initial)))
    current = add_clearance(normalize(initial))
    if current is None:
        return n, original_side, original_side, original_side, None
    aligned = try_step(normalize(current), 0)
    fixed_side = min(original_side, max(spans(aligned)))
    best = aligned
    rng = np.random.default_rng(n)
    for index in range(rounds):
        trust = (0.008, 0.004, 0.002, 0.001)[min(index, 3)]
        trial = try_step(normalize(best), trust)
        if max(spans(trial)) >= max(spans(best)) - GAIN_FLOOR:
            trial = try_step(normalize(best), trust, rng)
        if max(spans(trial)) < max(spans(best)) - GAIN_FLOOR:
            best = trial
    new_side = max(spans(best))
    if new_side >= original_side - GAIN_FLOOR:
        return n, original_side, fixed_side, original_side, None
    return n, original_side, fixed_side, new_side, best


def decimal_rows(placement):
    return (tuple(f"{value:.15f}" for value in row) for row in placement)

