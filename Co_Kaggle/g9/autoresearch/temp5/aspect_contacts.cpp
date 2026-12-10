// Contact penalties for area-one rectangles whose aspects can return to one.
#include "../common/cpp/pressure.cpp"

namespace {
struct Shape { double c,s,w,h; };
thread_local std::vector<Shape> shapes;
double sgn(double value) { return (value>0.)-(value<0.); }
} // namespace

extern "C" PACKING_EXPORT double aspect_contacts(
    const double* pose, int n, double box, const int* pairs, int count,
    const double* multipliers, double penalty, double gap, double temperature,
    double* gradient, double* residual) {
    shapes.resize(n);
    std::fill(gradient,gradient+4*n,0.);
    double value = 0.;
    const auto weight = [&](int index,double constraint) {
        const double before = multipliers[index], after = std::max(0.,before+penalty*constraint);
        residual[index] = constraint;
        value += (after-before)*(after+before)/(2*penalty);
        return after;
    };
    for (int i=0;i<n;++i) {
        const auto* t = pose+3*i;
        const double c = std::cos(t[2]), s = std::sin(t[2]);
        const double r = std::exp(pose[3*n+i]), w = r/2,h = .5/r;
        shapes[i] = {c,s,w,h};
        for (int axis=0;axis<2;++axis) {
            const double a = axis ? s : c,b = axis ? c : s;
            const double da = axis ? c : -s,db = axis ? -s : c;
            const double extent = w*std::abs(a)+h*std::abs(b);
            const int index = count+4*i+2*axis;
            const double lower = weight(index,extent-t[axis]+gap);
            const double upper = weight(index+1,t[axis]+extent-box+gap);
            gradient[3*i+axis] += upper-lower;
            gradient[3*i+2] += (w*sgn(a)*da+h*sgn(b)*db)*(upper+lower);
            gradient[3*n+i] += (w*std::abs(a)-h*std::abs(b))*(upper+lower);
        }
    }
    for (int k=0;k<count;++k) {
        const int i = pairs[2*k], j = pairs[2*k+1];
        const auto a = shapes[i], b = shapes[j];
        const double dx = pose[3*j]-pose[3*i],dy = pose[3*j+1]-pose[3*i+1];
        const double c = a.c*b.c+a.s*b.s,s = a.c*b.s-a.s*b.c;
        const double ac = std::abs(c),as = std::abs(s);
        const double dc = -sgn(c)*s,ds = sgn(s)*c;
        const double x[4] = {a.c,-a.s,b.c,-b.s};
        const double y[4] = {a.s,a.c,b.s,b.c};
        const double support[4] = {a.w+b.w*ac+b.h*as,a.h+b.w*as+b.h*ac,
                                   b.w+a.w*ac+a.h*as,b.h+a.w*as+a.h*ac};
        const double turn[4] = {b.w*dc+b.h*ds,b.w*ds+b.h*dc,a.w*dc+a.h*ds,a.w*ds+a.h*dc};
        const double aspect_i[4] = {a.w,-a.h,a.w*ac-a.h*as,a.w*as-a.h*ac};
        const double aspect_j[4] = {b.w*ac-b.h*as,b.w*as-b.h*ac,b.w,-b.h};
        double p[4],clearance[4];
        int best = 0;
        for (int face=0;face<4;++face) {
            p[face] = x[face]*dx+y[face]*dy;
            clearance[face] = std::abs(p[face])-support[face];
            if (clearance[face]>clearance[best]) best = face;
        }
        const auto derivative = [&](int face,double factor) {
            const double vx = sgn(p[face])*x[face],vy = sgn(p[face])*y[face];
            const double rotation = -vy*dx+vx*dy;
            gradient[3*i] += factor*vx;
            gradient[3*j] -= factor*vx;
            gradient[3*i+1] += factor*vy;
            gradient[3*j+1] -= factor*vy;
            gradient[3*i+2] += factor*(-turn[face]-(face<2 ? rotation : 0.));
            gradient[3*j+2] += factor*(turn[face]-(face>=2 ? rotation : 0.));
            gradient[3*n+i] += factor*aspect_i[face];
            gradient[3*n+j] += factor*aspect_j[face];
        };
        if (temperature>0.) {
            double slopes[4], total = 0.;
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
