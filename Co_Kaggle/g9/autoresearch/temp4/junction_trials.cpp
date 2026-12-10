// Bounded local repairs for millions of full-layout restart seeds.
#include "../common/cpp/packing_geometry.hpp"

#include <bit>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <tuple>

extern "C" double packing_energy(const double*, int, double, double, double*, double*);

namespace {
using packing::Tile;
constexpr int family_count = 6;
constexpr int max_movers = 7;
constexpr int keep = 3;
constexpr double clearance = 2.5e-8;
constexpr double offset_limit = .58;
constexpr double possible_contact = 1.415;
constexpr double wide_contact = possible_contact + offset_limit;

std::uint64_t mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct Random {
    std::uint64_t state;
    std::uint64_t next() { return mix(state += 0x9e3779b97f4a7c15ull); }
    int choose(int count) { return static_cast<int>(next() % count); }
    double unit() { return static_cast<double>(next() >> 11) * 0x1p-53; }
    double signed_unit() { return 2 * unit() - 1; }
};

struct Force { double x = 0, y = 0, angle = 0; };

double contact(const Tile& a, const Tile& b, Force& ga, Force& gb) {
    const double dx = b.x - a.x, dy = b.y - a.y;
    if (dx*dx + dy*dy >= possible_contact*possible_contact) return 0;
    const double cosine = a.c*b.c + a.s*b.s, sine = a.c*b.s - a.s*b.c;
    const double support = (1 + std::abs(cosine) + std::abs(sine)) * .5;
    const double ux[] = {a.c, -a.s, b.c, -b.s};
    const double uy[] = {a.s, a.c, b.s, b.c};
    double selected = 0;
    int best = 0;
    for (int k = 0; k < 4; ++k) {
        const double projection = ux[k]*dx + uy[k]*dy;
        if (std::abs(projection) > std::abs(selected)) {
            selected = projection;
            best = k;
        }
    }
    const double violation = support - std::abs(selected) + clearance;
    if (violation <= 0) return 0;
    const double sign = std::copysign(1., selected);
    const double vx = sign * ux[best], vy = sign * uy[best];
    const double dq = -vy*dx + vx*dy;
    const double ds = (-std::copysign(1., cosine)*sine + std::copysign(1., sine)*cosine)*.5;
    const double weight = 2*violation;
    ga.x += weight*vx;
    ga.y += weight*vy;
    gb.x -= weight*vx;
    gb.y -= weight*vy;
    ga.angle += weight*(-ds - (best < 2 ? dq : 0));
    gb.angle += weight*(ds - (best >= 2 ? dq : 0));
    return violation;
}

double wall(const Tile& tile, double side, Force& force, double& maximum) {
    double energy = 0;
    const double derivative = (-std::copysign(1., tile.c)*tile.s + std::copysign(1., tile.s)*tile.c)*.5;
    for (const double sign : {-1., 1.}) {
        const double x = std::max(tile.half + sign*(tile.x - side*.5) - side*.5, 0.);
        const double y = std::max(tile.half + sign*(tile.y - side*.5) - side*.5, 0.);
        maximum = std::max({maximum, x, y});
        energy += x*x + y*y;
        force.x += 2 * x * sign;
        force.y += 2 * y * sign;
        force.angle += 2 * (x+y) * derivative;
    }
    return energy;
}

struct Anchor {
    int first, second, zone;
    double nx, ny;
    std::array<int, 12> nearby;
};

struct Neighbor { int index; double initial_loss; };
struct Box { packing::Layout pose; std::vector<double> wall_losses; double side, total; };
struct Parent {
    std::vector<Anchor> anchors;
    std::vector<std::vector<Neighbor>> neighbors;
    std::vector<Box> boxes;
    bool wide = false;
};

std::vector<Parent> read_bank(const std::string& path, int& aims) {
    std::ifstream input(path);
    int models, n;
    if (!(input >> models >> n >> aims) || models < 1 || n < 12 || aims < 1) {
        throw std::runtime_error("Invalid parent bank header");
    }
    std::vector<double> sides(aims);
    for (double& side : sides) input >> side;
    std::vector<Parent> parents(models);
    for (auto& parent : parents) {
        packing::Layout pose;
        int seams;
        if (!(input >> seams) || seams < 1) throw std::runtime_error("Parent has no contact anchors");
        for (int i = 0; i < n; ++i) {
            double x, y, a;
            if (!(input >> x >> y >> a)) throw std::runtime_error("Incomplete parent layout");
            pose.push_back(packing::tile(x, y, a));
        }
        const auto bounds = packing::bounds(pose);
        parent.wide = std::max(bounds[2]-bounds[0],bounds[3]-bounds[1]) > 19.72;
        for (int k = 0; k < seams; ++k) {
            int i, j;
            if (!(input >> i >> j) || i < 0 || j < 0 || i >= n || j >= n || i == j) {
                throw std::runtime_error("Invalid contact anchor");
            }
            const auto& a = pose[i];
            const auto& b = pose[j];
            const double distance = std::hypot(b.x-a.x, b.y-a.y);
            if (distance == 0) throw std::runtime_error("Coincident contact centers");
            const double x = (a.x+b.x)*.5, y = (a.y+b.y)*.5;
            const int zone = std::clamp(int(3 * (x - bounds[0]) / (bounds[2] - bounds[0])), 0, 2);
            Anchor anchor{i,j,zone,(b.x-a.x)/distance,(b.y-a.y)/distance,{}};
            std::vector<std::pair<double, int>> nearby;
            for (int p = 0; p < n; ++p) {
                const double dx = pose[p].x-x, dy = pose[p].y-y;
                nearby.emplace_back(dx*dx+dy*dy,p);
            }
            std::partial_sort(nearby.begin(), nearby.begin()+anchor.nearby.size(), nearby.end());
            for (std::size_t p = 0; p < anchor.nearby.size(); ++p) anchor.nearby[p] = nearby[p].second;
            parent.anchors.push_back(anchor);
        }
        parent.neighbors.resize(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                const double dx = pose[i].x-pose[j].x, dy = pose[i].y-pose[j].y;
                if (dx*dx + dy*dy > wide_contact*wide_contact) continue;
                Force a, b;
                const double overlap = contact(pose[i],pose[j],a,b);
                parent.neighbors[i].push_back({j,overlap*overlap});
                parent.neighbors[j].push_back({i,overlap*overlap});
            }
        }
        for (const double side : sides) {
            Box box{pose,std::vector<double>(n),side,0};
            const double shift_x = (side-bounds[0]-bounds[2])*.5;
            const double shift_y = (side-bounds[1]-bounds[3])*.5;
            std::vector<double> coordinates, gradient(3*n);
            coordinates.reserve(3*n);
            for (int i = 0; i < n; ++i) {
                auto& tile = box.pose[i];
                tile.x += shift_x;
                tile.y += shift_y;
                coordinates.insert(coordinates.end(), {tile.x,tile.y,tile.angle});
                Force dummy;
                double maximum = 0;
                box.wall_losses[i] = wall(tile,side,dummy,maximum);
            }
            double maximum = 0;
            box.total = packing_energy(coordinates.data(),n,side,clearance,gradient.data(),&maximum);
            parent.boxes.push_back(std::move(box));
        }
    }
    return parents;
}

struct Trial {
    std::uint64_t id = 0;
    int parent = 0, aim = 0, family = 0, zone = 0, moved = 0, count = 0;
    double loss = 0, local_max = 0, displacement = 0;
    std::array<int,max_movers> ids{};
    std::array<Tile,max_movers> tiles{};
};

void choose_tiles(Trial& trial, const Anchor& first, const Anchor& other, Random& rng) {
    const auto add = [&](int index) {
        const auto end = trial.ids.begin()+trial.count;
        if (std::find(trial.ids.begin(),end,index) == end) trial.ids[trial.count++] = index;
    };
    if (trial.family == 0) {
        add(rng.choose(2) ? first.first : first.second);
    } else {
        add(first.first);
        add(first.second);
        if (trial.family == 4) {
            add(other.first);
            add(other.second);
        }
        const int counts[] = {1,2,3,5,4,7};
        const int start = rng.choose(7);
        for (int j = 0; trial.count < counts[trial.family]; ++j) {
            add(first.nearby[(start+j) % first.nearby.size()]);
        }
    }
    std::sort(trial.ids.begin(),trial.ids.begin()+trial.count);
}

Tile bounded_tile(const Tile& base, double x, double y, double angle) {
    const double dx = x-base.x, dy = y-base.y;
    const double length_sq = dx*dx + dy*dy;
    if (length_sq > offset_limit*offset_limit) {
        const double scale = offset_limit / std::sqrt(length_sq);
        x = base.x + dx*scale;
        y = base.y + dy*scale;
    }
    return packing::tile(x,y,angle);
}

void propose(Trial& trial, const Box& box, const Anchor& first, const Anchor& other, Random& rng) {
    const double amplitude = .042 + .52*rng.unit();
    const double direction = rng.choose(2) ? 1. : -1.;
    for (int k = 0; k < trial.count; ++k) {
        const auto& tile = box.pose[trial.ids[k]];
        const auto& a = (trial.family == 4 && (trial.ids[k] == other.first || trial.ids[k] == other.second))
                        ? other : first;
        const double tx = -a.ny, ty = a.nx;
        const auto& left = box.pose[a.first];
        const auto& right = box.pose[a.second];
        const double dx = tile.x - (left.x+right.x)*.5, dy = tile.y - (left.y+right.y)*.5;
        const double cross = dx*a.nx + dy*a.ny;
        const double sign = std::copysign(direction,cross*direction);
        double slide = amplitude*direction*(.55 + .45*rng.unit());
        double normal = .5*amplitude*rng.signed_unit();
        double angle = tile.angle + amplitude*.45*rng.signed_unit();
        if (trial.family == 0 || trial.family == 5) {
            const double choices[] = {tile.angle,left.angle,right.angle,0.,packing::pi/4,-packing::pi/4};
            angle = choices[rng.choose(6)] + .33*amplitude*rng.signed_unit();
        } else if (trial.family == 1) {
            slide *= sign;
            angle += sign*.58*amplitude;
        } else if (trial.family == 2) {
            normal -= sign*.44*amplitude;
        } else if (trial.family == 3) {
            slide *= (std::abs(tile.angle) > .12 ? 1. : -.68);
            normal += sign*.38*amplitude;
        } else if (&a == &other) {
            slide *= -1;
            angle -= .6*direction*amplitude;
        }
        trial.tiles[k] = bounded_tile(tile,tile.x+slide*tx+normal*a.nx,tile.y+slide*ty+normal*a.ny,angle);
    }
}

struct Pair { int first, second; };

struct Screen {
    std::vector<int> slots;
    std::vector<Pair> pairs;
    std::uint64_t evaluations = 0;

    double prepare(const Trial& trial, const Parent& parent, const Box& box) {
        slots.assign(box.pose.size(),-1);
        pairs.clear();
        double initial = 0;
        for (int k = 0; k < trial.count; ++k) slots[trial.ids[k]] = k;
        for (int k = 0; k < trial.count; ++k) {
            const int index = trial.ids[k];
            initial += box.wall_losses[index];
            for (const auto& neighbor : parent.neighbors[index]) {
                if (slots[neighbor.index] < 0) {
                    pairs.push_back({k,-1-neighbor.index});
                    initial += neighbor.initial_loss;
                }
            }
            for (int j = 0; j < k; ++j) {
                Force a,b;
                const double overlap = contact(box.pose[index],box.pose[trial.ids[j]],a,b);
                initial += overlap*overlap;
                pairs.push_back({k,j});
            }
        }
        return initial;
    }

    double evaluate(const Trial& trial, const Box& box, std::array<Force,max_movers>& gradients, double& maximum) {
        ++evaluations;
        gradients.fill({});
        double total = 0;
        maximum = 0;
        for (int i = 0; i < trial.count; ++i) total += wall(trial.tiles[i],box.side,gradients[i],maximum);
        for (const auto p : pairs) {
            Force dummy;
            const bool both_move = p.second >= 0;
            const auto& target = both_move ? trial.tiles[p.second] : box.pose[-p.second-1];
            auto& target_gradient = both_move ? gradients[p.second] : dummy;
            const double overlap = contact(trial.tiles[p.first],target,gradients[p.first],target_gradient);
            total += overlap*overlap;
            maximum = std::max(maximum,overlap);
        }
        return total;
    }

    void repair(Trial& trial, const Parent& parent, const Box& box) {
        const double old = prepare(trial,parent,box);
        std::array<Force,max_movers> gradients, trial_gradients;
        double energy = evaluate(trial,box,gradients,trial.local_max);
        for (const double step : {.085,.055}) {
            Trial next = trial;
            for (int i = 0; i < trial.count; ++i) {
                const auto& tile = trial.tiles[i];
                const auto& g = gradients[i];
                next.tiles[i] = bounded_tile(box.pose[trial.ids[i]],tile.x-step*g.x,tile.y-step*g.y,
                                             tile.angle-step*.78*g.angle);
            }
            const double reduced = evaluate(next,box,trial_gradients,next.local_max);
            if (reduced < energy) {
                energy = reduced;
                trial = next;
                gradients = trial_gradients;
            }
        }
        trial.loss = std::max(0.,box.total - old + energy);
        for (int i = 0; i < trial.count; ++i) {
            const auto& tile = trial.tiles[i];
            const auto& base = box.pose[trial.ids[i]];
            const double dx = tile.x-base.x, dy = tile.y-base.y;
            const double rotation = std::abs(std::remainder(tile.angle-base.angle,packing::pi/2));
            trial.moved += dx*dx + dy*dy > .10*.10 || rotation > .095;
            trial.displacement += dx*dx + dy*dy + rotation*rotation*.25;
        }
    }
};

std::uint64_t fingerprint(const Trial& trial) {
    std::uint64_t hash = mix(static_cast<std::uint64_t>(1 + trial.parent));
    for (int i = 0; i < trial.count; ++i) {
        const auto& t = trial.tiles[i];
        for (const double value : {double(trial.ids[i]),t.x,t.y,t.angle}) {
            hash = mix(hash ^ std::bit_cast<std::uint64_t>(value));
        }
    }
    return hash;
}

auto rank(const Trial& trial) { return std::tuple(trial.loss,trial.local_max,trial.id); }

void save_trial(std::ostream& out, const Trial& trial) {
    out << trial.id << ',' << trial.parent << ',' << trial.aim << ',' << trial.family << ',' << trial.zone
        << ',' << trial.count << ',' << trial.moved << ',' << trial.displacement << ',' << trial.loss
        << ',' << trial.local_max;
    for (int i = 0; i < trial.count; ++i) {
        const auto& t = trial.tiles[i];
        out << ',' << trial.ids[i] << ',' << t.x << ',' << t.y << ',' << t.angle;
    }
    out << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "Usage: junction_trials parents.txt first count seed shortlist.csv fingerprints.bin\n";
        return 2;
    }
    try {
        int aims;
        const auto parents = read_bank(argv[1],aims);
        const auto first = std::stoull(argv[2]), count = std::stoull(argv[3]), seed = std::stoull(argv[4]);
        std::ofstream out(argv[5]);
        std::ofstream fingerprints(argv[6],std::ios::binary);
        if (!out || !fingerprints || !count) throw std::runtime_error("Invalid shard outputs or count");
        std::vector<std::vector<Trial>> leaders(aims*family_count*3*2*2);
        std::vector<std::uint64_t> hashes;
        hashes.reserve(count);
        std::array<std::uint64_t,family_count> frequencies{};
        Screen screen;
        std::uint64_t moved = 0;
        for (std::uint64_t i = first; i-first < count; ++i) {
            Trial t;
            t.id = i;
            t.parent = static_cast<int>(i % parents.size());
            t.family = static_cast<int>((i / parents.size()) % family_count);
            t.aim = static_cast<int>((i / (parents.size()*family_count)) % aims);
            const auto& p = parents[t.parent];
            const auto& box = p.boxes[t.aim];
            Random rng{mix(i ^ seed)};
            const auto& anchor = p.anchors[rng.choose(static_cast<int>(p.anchors.size()))];
            const auto& other = p.anchors[rng.choose(static_cast<int>(p.anchors.size()))];
            t.zone = anchor.zone;
            choose_tiles(t,anchor,other,rng);
            propose(t,box,anchor,other,rng);
            hashes.push_back(fingerprint(t));
            screen.repair(t,p,box);
            ++frequencies[t.family];
            moved += t.moved >= 2;
            const int key = ((((t.aim*family_count+t.family)*3 + t.zone)*2 + (t.moved >= 2))*2
                             + p.wide);
            auto& top = leaders[key];
            if (top.size() < keep || rank(t) < rank(top.back())) {
                top.push_back(t);
                std::sort(top.begin(),top.end(),[](const Trial& a,const Trial& b) { return rank(a)<rank(b); });
                if (top.size() > keep) top.pop_back();
            }
        }
        out << std::setprecision(17);
        for (const auto& top : leaders) for (const auto& trial : top) save_trial(out,trial);
        fingerprints.write(reinterpret_cast<const char*>(hashes.data()),static_cast<std::streamsize>(hashes.size()*sizeof(hashes[0])));
        out.close();
        fingerprints.close();
        if (!out || !fingerprints) throw std::runtime_error("Could not finish writing the shard");
        std::cout << first << ' ' << count << ' ' << screen.evaluations << ' ' << moved;
        for (const auto f : frequencies) std::cout << ' ' << f;
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
