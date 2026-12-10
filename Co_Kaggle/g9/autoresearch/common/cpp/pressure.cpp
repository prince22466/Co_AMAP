// Analytic overlap and wall gradients for the fixed-box search.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct Axes {
    double c, s;
};

struct Workspace {
    std::vector<Axes> axes;
    std::vector<int> head;
    std::vector<int> next;
};

thread_local Workspace workspace;
constexpr double cell_width = 1.5;

int cell_index(double x, int count) {
    return std::clamp(int(std::floor(x / cell_width)), 0, count - 1);
}
}  // namespace

#ifdef _WIN32
#define PACKING_EXPORT __declspec(dllexport)
#else
#define PACKING_EXPORT
#endif

extern "C" PACKING_EXPORT double packing_rectangle_energy(
    const double* positions, int n, double width, double height, double clearance, double* gradient,
    double* max_violation) {
    const double sides[2] = {width, height};
    const int columns = int(width / cell_width) + 2;
    const int rows = int(height / cell_width) + 2;
    auto& [axes, head, next] = workspace;
    axes.resize(n);
    head.assign(columns * rows, -1);
    next.resize(n);
    std::fill(gradient, gradient + 3 * n, 0.0);
    double energy = 0.0;
    double worst = 0.0;
    for (int i = 0; i < n; ++i) {
        const auto* tile = positions + 3*i;
        const double x = tile[0], y = tile[1], a = tile[2];
        const double c = std::cos(a), s = std::sin(a);
        axes[i] = {c, s};
        const double extent = (std::abs(c) + std::abs(s)) * 0.5;
        const double derivative = (-std::copysign(1.0, c) * s + std::copysign(1.0, s) * c) * 0.5;
        for (int axis = 0; axis < 2; ++axis) {
            const double side = sides[axis];
            for (double sign : {-1.0, 1.0}) {
                const double distance = extent + sign * (tile[axis] - side * 0.5) - side * 0.5;
                if (distance > 0) {
                    worst = std::max(worst, distance);
                    energy += distance * distance;
                    gradient[3*i + axis] += 2.0 * distance * sign;
                    gradient[3*i + 2] += 2.0 * distance * derivative;
                }
            }
        }
        const int col = cell_index(x, columns);
        const int row = cell_index(y, rows);
        for (int r = std::max(0, row - 1); r <= std::min(rows - 1, row + 1); ++r) {
            for (int k = std::max(0, col - 1); k <= std::min(columns - 1, col + 1); ++k) {
                for (int j = head[r * columns + k]; j >= 0; j = next[j]) {
                    const double dx = positions[3*j] - x;
                    const double dy = positions[3*j + 1] - y;
                    if (std::max(std::abs(dx), std::abs(dy)) >= cell_width) {
                        continue;
                    }
                    const auto [cj, sj] = axes[j];
                    const double cosine = cj * c + sj * s;
                    const double sine = sj * c - cj * s;
                    const double support = (1 + std::abs(cosine) + std::abs(sine)) * 0.5;
                    const double projections[4] = {c * dx + s * dy, -s * dx + c * dy,
                                                   cj * dx + sj * dy, -sj * dx + cj * dy};
                    int best = 0;
                    for (int axis = 1; axis < 4; ++axis) {
                        if (std::abs(projections[axis]) > std::abs(projections[best])) {
                            best = axis;
                        }
                    }
                    const double violation = support - std::abs(projections[best]) + clearance;
                    if (violation <= 0) {
                        continue;
                    }
                    const double sign = std::copysign(1.0, projections[best]);
                    const double ux[4] = {c, -s, cj, -sj};
                    const double uy[4] = {s, c, sj, cj};
                    const double vx = sign * ux[best];
                    const double vy = sign * uy[best];
                    const double dq = -vy * dx + vx * dy;
                    const double ds = (-std::copysign(1.0, cosine) * sine
                                     + std::copysign(1.0, sine) * cosine) * 0.5;
                    const double weight = 2.0 * violation;
                    gradient[3*i] += weight * vx;
                    gradient[3*j] -= weight * vx;
                    gradient[3*i + 1] += weight * vy;
                    gradient[3*j + 1] -= weight * vy;
                    gradient[3*i + 2] += weight * (-ds - (best < 2 ? dq : 0));
                    gradient[3*j + 2] += weight * (ds - (best >= 2 ? dq : 0));
                    energy += violation * violation;
                    worst = std::max(worst, violation);
                }
            }
        }
        const int cell = row * columns + col;
        next[i] = head[cell];
        head[cell] = i;
    }
    *max_violation = worst;
    return energy;
}

extern "C" PACKING_EXPORT double packing_energy(
    const double* positions, int n, double side, double clearance, double* gradient,
    double* max_violation) {
    return packing_rectangle_energy(positions, n, side, side, clearance, gradient, max_violation);
}
