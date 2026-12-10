// Short pressure refits for large restart sweeps. Link with pressure.cpp.
#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _WIN32
#define PACKING_EXPORT __declspec(dllexport)
#else
#define PACKING_EXPORT
#endif

extern "C" double packing_energy(const double* positions, int n, double side,
                                 double clearance, double* gradient, double* max_violation);

namespace {
struct Workspace {
    std::vector<double> gradient, trial, trial_gradient;
};

thread_local Workspace workspace;

void shift(double* positions, int n, double amount) {
    for (int i = 0; i < n; ++i) {
        positions[3 * i] += amount;
        positions[3 * i + 1] += amount;
    }
}

int repair(double* positions, int n, double side, double clearance, int iterations,
           double& loss, double& violation) {
    auto& [gradient, trial, trial_gradient] = workspace;
    const int size = 3 * n;
    gradient.resize(size);
    trial.resize(size);
    trial_gradient.resize(size);
    loss = packing_energy(positions, n, side, clearance, gradient.data(), &violation);
    int evaluations = 1;
    double step = 0.11;

    for (int iteration = 0; iteration < iterations && loss > 1e-23; ++iteration) {
        bool improved = false;
        for (int backtrack = 0; backtrack < 5; ++backtrack) {
            for (int i = 0; i < size; ++i) {
                trial[i] = positions[i] - step * gradient[i];
            }
            double next_violation = 0;
            const double next_loss = packing_energy(trial.data(), n, side, clearance,
                                                    trial_gradient.data(), &next_violation);
            ++evaluations;
            if (next_loss < loss) {
                double displacement_sq = 0;
                double curvature = 0;
                for (int i = 0; i < size; ++i) {
                    const double displacement = trial[i] - positions[i];
                    displacement_sq += displacement * displacement;
                    curvature += displacement * (trial_gradient[i] - gradient[i]);
                }
                std::copy(trial.begin(), trial.end(), positions);
                gradient.swap(trial_gradient);
                loss = next_loss;
                violation = next_violation;
                step = curvature > 0 ? std::clamp(displacement_sq / curvature, 0.015, 0.40)
                                     : std::min(0.40, 1.25 * step);
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if (!improved) break;
    }
    return evaluations;
}
}  // namespace

extern "C" PACKING_EXPORT void screen_pose(double* positions, int n, double aim, double warm_extra,
                                         double clearance, int warm_iterations, int iterations,
                                         double* stats) {
    double loss = 0;
    double violation = 0;
    shift(positions, n, warm_extra / 2);
    int evaluations = repair(positions, n, aim + warm_extra, clearance, warm_iterations, loss, violation);
    shift(positions, n, -warm_extra / 2);
    evaluations += repair(positions, n, aim, clearance, iterations, loss, violation);
    stats[0] = loss;
    stats[1] = violation;
    stats[2] = evaluations;
}
