// Exact contact penalties for one variable-sized square in an otherwise unit packing.
#include "../common/cpp/pressure.cpp"

namespace {
double sgn(double value) { return (value>0.)-(value<0.); }
} // namespace

extern "C" PACKING_EXPORT double augmented_insertion(
    const double* pose, int n, double box, double side, const int* pairs, int count,
    const double* multipliers, double penalty, double gap, double temperature,
    double* gradient, double* residual) {
    auto& axes = workspace.axes;
    axes.resize(n);
    std::fill(gradient, gradient+3*n+1, 0.0);
    double value = 0.;
    const int variable = n-1;
    const auto weight = [&](int index,double constraint) {
        const double before = multipliers[index];
        const double after = std::max(0.,before+penalty*constraint);
        residual[index] = constraint;
        value += (after-before)*(after+before)/(2*penalty);
        return after;
    };
    for (int i=0;i<n;++i) {
        const auto* t = pose+3*i;
        const double c = std::cos(t[2]), s = std::sin(t[2]);
        axes[i] = {c,s};
        const double unit_extent = (std::abs(c)+std::abs(s))/2;
        const double scale = i==variable ? side : 1.;
        const double extent = unit_extent*scale;
        const double slope = (-sgn(c)*s+sgn(s)*c)*scale/2;
        for (int axis=0;axis<2;++axis) {
            const int index = count+4*i+2*axis;
            const double lower = weight(index,extent-t[axis]+gap);
            const double upper = weight(index+1,t[axis]+extent-box+gap);
            gradient[3*i+axis] += upper-lower;
            gradient[3*i+2] += slope*(upper+lower);
            if (i==variable) gradient[3*n] += unit_extent*(upper+lower);
        }
    }
    for (int k=0;k<count;++k) {
        const int i = pairs[2*k], j = pairs[2*k+1];
        const double scale_i = i==variable ? side : 1., scale_j = j==variable ? side : 1.;
        const auto [ci,si] = axes[i];
        const auto [cj,sj] = axes[j];
        const double dx = pose[3*j]-pose[3*i], dy = pose[3*j+1]-pose[3*i+1];
        const double cosine = ci*cj+si*sj, sine = ci*sj-si*cj;
        const double extent = (std::abs(cosine)+std::abs(sine))/2;
        const double ds = (-sgn(cosine)*sine+sgn(sine)*cosine)/2;
        const double x[4] = {ci,-si,cj,-sj};
        const double y[4] = {si,ci,sj,cj};
        double p[4], clearance[4];
        int best = 0;
        for (int face=0;face<4;++face) {
            p[face] = x[face]*dx+y[face]*dy;
            const double needed = face<2 ? scale_i/2+extent*scale_j : scale_j/2+extent*scale_i;
            clearance[face] = std::abs(p[face])-needed;
            if (clearance[face]>clearance[best]) best = face;
        }
        const auto derivative = [&](int face,double factor) {
            const double vx = sgn(p[face])*x[face], vy = sgn(p[face])*y[face];
            const double angular = -vy*dx+vx*dy;
            const double support = ds*(face<2 ? scale_j : scale_i);
            gradient[3*i] += factor*vx;
            gradient[3*j] -= factor*vx;
            gradient[3*i+1] += factor*vy;
            gradient[3*j+1] -= factor*vy;
            gradient[3*i+2] += factor*(-support-(face<2 ? angular : 0.));
            gradient[3*j+2] += factor*(support-(face>=2 ? angular : 0.));
            if (i==variable) gradient[3*n] += factor*(face<2 ? .5 : extent);
            if (j==variable) gradient[3*n] += factor*(face<2 ? extent : .5);
        };
        if (temperature>0.) {
            double slopes[4],total = 0.;
            for (int face=0;face<4;++face) {
                slopes[face] = std::exp((clearance[face]-clearance[best])/temperature);
                total += slopes[face];
            }
            const double smooth = clearance[best]+temperature*std::log(total/4.);
            const double factor = weight(k,gap-smooth)/total;
            if (factor!=0.) for (int face=0;face<4;++face) derivative(face,factor*slopes[face]);
        } else {
            const double factor = weight(k,gap-clearance[best]);
            if (factor!=0.) derivative(best,factor);
        }
    }
    return value;
}
