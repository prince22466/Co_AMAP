// Pair and wall pressure for square cores expanded by circular disks.
#include "../common/cpp/pressure.cpp"

namespace {

struct Vec {
    double x,y;
    Vec operator+(Vec p) const { return {x+p.x,y+p.y}; }
    Vec operator-(Vec p) const { return {x-p.x,y-p.y}; }
    Vec operator*(double k) const { return {k*x,k*y}; }
    Vec turn() const { return {-y,x}; }
    double dot(Vec p) const { return x*p.x+y*p.y; }
};

struct RoundedSquare {
    Vec u,v;
    double half_core, radius;

    double support(Vec direction) const {
        return half_core*(std::abs(direction.dot(u))+std::abs(direction.dot(v)));
    }

    double angle_derivative(Vec direction) const {
        const double a = direction.dot(u), b = direction.dot(v);
        const double sa = (a>0.)-(a<0.), sb = (b>0.)-(b<0.);
        return half_core*(sa*b-sb*a);
    }

    Vec outward_vertex(Vec normal) const {
        // A tiny positive turn of the normal resolves collinear faces.
        const auto sign = [&](Vec axis) {
            double alignment = normal.dot(axis);
            if (std::abs(alignment)<1e-14) alignment = normal.turn().dot(axis);
            return std::copysign(half_core,alignment);
        };
        return u*sign(u)+v*sign(v);
    }
};

struct Separation {
    Vec normal;
    int owner;
    double inner_gap;
};

thread_local std::vector<RoundedSquare> shape;

Separation closest_axis(const RoundedSquare& a, const RoundedSquare& b, Vec delta, double clearance) {
    const Vec axes[4] = {a.u,a.v,b.u,b.v};
    Separation best{{0.,0.},-1,-1e10};
    double total_radius = a.radius+b.radius;
    for (int k=0;k<4;++k) {
        Vec normal = axes[k];
        const double projection = normal.dot(delta);
        const auto& own = k<2 ? a : b;
        const auto& other = k<2 ? b : a;
        const double inner_gap = std::abs(projection)-own.half_core-other.support(normal);
        if (inner_gap>best.inner_gap) {
            best = {normal*std::copysign(1.,projection),k/2,inner_gap};
        }
    }
    if (best.inner_gap<=0. || best.inner_gap>=total_radius+clearance || total_radius==0.) {
        return best;
    }
    // The Minkowski sum of the two cores has up to eight vertices. A nearest
    // point outside that polygon is either on a face or at one of its vertices.
    for (Vec axis : axes) {
        const Vec vertex = a.outward_vertex(axis)+b.outward_vertex(axis);
        for (double sign : {-1.,1.}) {
            const Vec offset = delta-vertex*sign;
            const double length2 = offset.dot(offset);
            if (length2<1e-28) continue;
            const Vec normal = offset*(1./std::sqrt(length2));
            const double inner_gap = normal.dot(delta)-a.support(normal)-b.support(normal);
            if (inner_gap>best.inner_gap+1e-14) best = {normal,-1,inner_gap};
        }
    }
    return best;
}

}  // namespace

extern "C" PACKING_EXPORT double rounded_energy(
    const double* pose, int n, const double* width, const double* diameter, double box, double gap,
    double* gradient, double* max_violation) {
    if (std::all_of(width,width+n,[](double w) { return w==1.; }) &&
        std::all_of(diameter,diameter+n,[](double d) { return d==0.; })) {
        return packing_energy(pose,n,box,gap,gradient,max_violation);
    }

    const int count = int(box/cell_width)+2;
    auto& head = workspace.head;
    auto& next = workspace.next;
    shape.resize(n);
    head.assign(count*count,-1);
    next.resize(n);
    std::fill(gradient,gradient+3*n,0.);
    double loss = 0., worst = 0.;
    const auto penalty = [&](double penetration) {
        if (penetration<=0.) return 0.;
        loss += penetration*penetration;
        worst = std::max(worst,penetration);
        return 2.*penetration;
    };
    for (int i=0;i<n;++i) {
        const auto* tile = pose+3*i;
        const Vec u{std::cos(tile[2]),std::sin(tile[2])};
        shape[i] = {u,u.turn(),(width[i]-diameter[i])/2.,diameter[i]/2.};
        const auto& a = shape[i];
        for (int k=0;k<2;++k) {
            const Vec normal = k ? Vec{0.,1.} : Vec{1.,0.};
            const double extent = a.support(normal)+a.radius;
            const double lower = penalty(extent-tile[k]);
            const double upper = penalty(extent+tile[k]-box);
            gradient[3*i+k] += upper-lower;
            gradient[3*i+2] += a.angle_derivative(normal)*(upper+lower);
        }
        const int col = cell_index(tile[0],count), row = cell_index(tile[1],count);
        for (int r=std::max(0,row-1);r<=std::min(count-1,row+1);++r) {
            for (int c=std::max(0,col-1);c<=std::min(count-1,col+1);++c) {
                for (int j=head[r*count+c];j>=0;j=next[j]) {
                    const Vec delta{pose[3*j]-tile[0],pose[3*j+1]-tile[1]};
                    if (std::max(std::abs(delta.x),std::abs(delta.y))>=cell_width) continue;
                    const auto& b = shape[j];
                    const auto [normal,owner,inner_gap] = closest_axis(a,b,delta,gap);
                    const double weight = penalty(a.radius+b.radius+gap-inner_gap);
                    if (weight==0.) continue;
                    const double da = owner==0 ? 0. : a.angle_derivative(normal);
                    const double db = owner==1 ? 0. : b.angle_derivative(normal);
                    const double turn = -normal.turn().dot(delta)-da-db;
                    gradient[3*i] += weight*normal.x;
                    gradient[3*j] -= weight*normal.x;
                    gradient[3*i+1] += weight*normal.y;
                    gradient[3*j+1] -= weight*normal.y;
                    gradient[3*i+2] += weight*(da+(owner==0 ? turn : 0.));
                    gradient[3*j+2] += weight*(db+(owner==1 ? turn : 0.));
                }
            }
        }
        const int cell = row*count+col;
        next[i] = head[cell];
        head[cell] = i;
    }
    *max_violation = worst;
    return loss;
}
