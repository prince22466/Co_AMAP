// Extend the shared unit-square objective with a few temporarily resized squares.
#include "../common/cpp/pressure.cpp"

extern "C" PACKING_EXPORT double mixed_energy(
    const double* pose, int n, int unit_count, const double* sizes, double box,
    double clearance, double* gradient, double* max_violation) {
    double worst = 0.0;
    double energy = packing_energy(pose, unit_count, box, clearance, gradient, &worst);
    std::fill(gradient + 3 * unit_count, gradient + 3 * n, 0.0);
    for (int i = unit_count; i < n; ++i) {
        const auto* tile = pose + 3*i;
        const double size = sizes[i - unit_count];
        const double c = std::cos(tile[2]), s = std::sin(tile[2]);
        const double extent = (std::abs(c) + std::abs(s)) * size/2;
        const double slope = (-std::copysign(1.0, c)*s + std::copysign(1.0, s)*c) * size/2;
        for (int axis = 0; axis < 2; ++axis) {
            for (double sign : {-1.0, 1.0}) {
                const double overlap = extent + sign * (tile[axis] - box/2) - box/2;
                if (overlap <= 0) {
                    continue;
                }
                energy += overlap * overlap;
                worst = std::max(worst, overlap);
                gradient[3*i + axis] += 2 * overlap * sign;
                gradient[3*i + 2] += 2 * overlap * slope;
            }
        }
        for (int j = 0; j < i; ++j) {
            const auto* other = pose + 3*j;
            const double dx = other[0] - tile[0], dy = other[1] - tile[1];
            if (std::max(std::abs(dx), std::abs(dy)) >= cell_width) {
                continue;
            }
            const double size_j = j < unit_count ? 1.0 : sizes[j - unit_count];
            const double cj = std::cos(other[2]), sj = std::sin(other[2]);
            const double cosine = cj*c + sj*s, sine = sj*c - cj*s;
            const double height = std::abs(cosine) + std::abs(sine);
            const double derivative = -std::copysign(1.0, cosine)*sine + std::copysign(1.0, sine)*cosine;
            const double axis_x[4] = {c, -s, cj, -sj};
            const double axis_y[4] = {s, c, sj, cj};
            const double support[2] = {(size + size_j*height)/2, (size_j + size*height)/2};
            int face = 0;
            double projection = axis_x[0]*dx + axis_y[0]*dy;
            double overlap = support[0] - std::abs(projection) + clearance;
            for (int k = 1; k < 4; ++k) {
                const double p = axis_x[k]*dx + axis_y[k]*dy;
                const double trial = support[k/2] - std::abs(p) + clearance;
                if (trial < overlap) {
                    face = k;
                    projection = p;
                    overlap = trial;
                }
            }
            if (overlap <= 0) {
                continue;
            }
            const double weight = 2*overlap;
            const double vx = std::copysign(1.0, projection) * axis_x[face];
            const double vy = std::copysign(1.0, projection) * axis_y[face];
            const double rotating_axis = -vy*dx + vx*dy;
            const double rotating_support = derivative * (face < 2 ? size_j : size)/2;
            gradient[3*i] += weight*vx;
            gradient[3*j] -= weight*vx;
            gradient[3*i + 1] += weight*vy;
            gradient[3*j + 1] -= weight*vy;
            gradient[3*i + 2] += weight * (-rotating_support - (face < 2 ? rotating_axis : 0));
            gradient[3*j + 2] += weight * (rotating_support - (face >= 2 ? rotating_axis : 0));
            energy += overlap * overlap;
            worst = std::max(worst, overlap);
        }
    }
    *max_violation = worst;
    return energy;
}
