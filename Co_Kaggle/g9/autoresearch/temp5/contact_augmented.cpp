// Augmented-Lagrangian penalties for exact square contacts and movable walls.
#include "../common/cpp/pressure.cpp"

namespace {
double signum(double value) { return (value > 0) - (value < 0); }
} // namespace

extern "C" PACKING_EXPORT double augmented_contacts(
    const double* pose, int n, double box, const int* pairs, int count,
    int switched, int alternate, int original, double dip, const double* multipliers,
    double penalty, double clearance, double temperature, double* gradient, double* residual) {
    auto& axes = workspace.axes;
    axes.resize(n);
    std::fill(gradient, gradient+3*n+1, 0.0);
    double value = 0.0;
    const auto weight = [&](int index, double h) {
        const double before = multipliers[index];
        const double after = std::max(0.,before+penalty*h);
        residual[index] = h;
        value += (after-before)*(after+before)/(2*penalty);
        return after;
    };
    for (int i = 0; i < n; ++i) {
        const auto* t = pose+3*i;
        const double c = std::cos(t[2]), s = std::sin(t[2]);
        axes[i] = {c,s};
        const double extent = (std::abs(c)+std::abs(s))/2;
        const double derivative = (-signum(c)*s+signum(s)*c)/2;
        for (int axis = 0; axis < 2; ++axis) {
            const int start = count+4*i+2*axis;
            const double lower = weight(start,extent-t[axis]);
            const double upper = weight(start+1,t[axis]+extent-box);
            gradient[3*i+axis] += upper-lower;
            gradient[3*i+2] += derivative*(upper+lower);
            gradient[3*n] -= upper;
        }
    }
    for (int k = 0; k < count; ++k) {
        const int i = pairs[2*k], j = pairs[2*k+1];
        const auto [ci,si] = axes[i];
        const auto [cj,sj] = axes[j];
        const double dx = pose[3*j]-pose[3*i], dy = pose[3*j+1]-pose[3*i+1];
        const double cosine = ci*cj+si*sj, sine = ci*sj-si*cj;
        const double support = (1+std::abs(cosine)+std::abs(sine))/2;
        const double ds = (-signum(cosine)*sine+signum(sine)*cosine)/2;
        const double x[4] = {ci,-si,cj,-sj};
        const double y[4] = {si,ci,sj,cj};
        double p[4], a[4];
        int best = 0;
        for (int face = 0; face < 4; ++face) {
            p[face] = x[face]*dx+y[face]*dy;
            a[face] = std::abs(p[face]);
            if (a[face]>a[best]) best = face;
        }
        const auto derivative = [&](int face, double scale) {
            const double vx = signum(p[face])*x[face], vy = signum(p[face])*y[face];
            const double dq = -vy*dx+vx*dy;
            gradient[3*i] += scale*vx;
            gradient[3*j] -= scale*vx;
            gradient[3*i+1] += scale*vy;
            gradient[3*j+1] -= scale*vy;
            gradient[3*i+2] += scale*(-ds-(face<2 ? dq : 0.));
            gradient[3*j+2] += scale*(ds-(face>=2 ? dq : 0.));
        };
        if (k == switched) {
            derivative(alternate,weight(k,support+clearance-a[alternate]));
            const double crossing = weight(count+4*n,a[original]-support+dip);
            derivative(original,-crossing);
        } else if (temperature > 0.) {
            double slopes[4],total = 0.;
            for (int face = 0; face < 4; ++face) {
                slopes[face] = std::exp((a[face]-a[best])/temperature);
                total += slopes[face];
            }
            const double smooth = a[best]+temperature*std::log(total/4);
            const double w = weight(k,support+clearance-smooth)/total;
            if (w!=0.) for (int face = 0; face < 4; ++face) derivative(face,w*slopes[face]);
        } else {
            const double w = weight(k,support+clearance-a[best]);
            if (w!=0.) derivative(best,w);
        }
    }
    return value;
}
