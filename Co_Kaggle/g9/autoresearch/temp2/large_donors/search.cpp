// Search every translated square crop of the published large layouts.
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string_view>

#include "crop_windows.hpp"

namespace {
using namespace packing;
constexpr double dilation = 1.0 + 5e-9;

struct Window {
    int count = 0;
    double x = 0, y = 0;
};

Window densest(const CropEdges& edges, double width, double height) {
    Window best;
    visit_crop_windows(edges, width, height, [&](int count, double x, double y) {
        if (count > best.count) best = {count, x, y};
    });
    return best;
}

std::vector<double> orientations(const Layout& pose, bool fine) {
    std::map<int, std::pair<int, double>> frequency;
    for (const auto& t : pose) {
        const double angle = std::remainder(t.angle, pi / 2);
        if (std::abs(angle) < 0.025) continue;
        auto& [count, sum] = frequency[int(std::round(angle / 0.002))];
        ++count;
        sum += angle;
    }
    std::vector<std::pair<int, double>> ranked;
    for (const auto& [_, hit] : frequency) {
        if (hit.first >= 6) ranked.emplace_back(hit.first, -hit.second / hit.first);
    }
    std::sort(ranked.rbegin(), ranked.rend());
    std::vector<double> result{0};
    for (auto [_, angle] : ranked) {
        if (std::all_of(result.begin(), result.end(), [&](double old) {
            return std::abs(std::remainder(old - angle, pi / 2)) > 0.02;
        })) result.push_back(angle);
        if (result.size() == 3) break;
    }
    if (fine) {
        for (double offset = 0.00015; offset <= 0.20; offset *= 1.5) {
            result.push_back(offset);
            result.push_back(-offset);
        }
    }
    return result;
}

Layout rotate(const Layout& pose, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    Layout result;
    result.reserve(pose.size());
    for (const auto& t : pose) {
        result.push_back(tile(c * t.x - s * t.y, s * t.x + c * t.y, t.angle + angle));
    }
    return result;
}

bool feasible(const Layout& pose) {
    for (int i = 0; i < int(pose.size()); ++i) {
        for (int j = 0; j < i; ++j) {
            if (conflict(pose[i], pose[j])) return false;
        }
    }
    return true;
}

void write_pose(std::ostream& output, int n, const Layout& pose) {
    for (int i = 0; i < int(pose.size()); ++i) {
        const auto& t = pose[i];
        output << n * (n - 1) / 2 + i << ',' << n << ',' << i << ','
               << t.x << ',' << t.y << ',' << t.angle << '\n';
    }
}

Layout fit(const Layout& pose, const CropEdges& edges, Window best, double length, int n) {
    double low = std::sqrt(n), high = length;
    for (int i = 0; i < 17 && high - low > 1e-8; ++i) {
        const double middle = (low + high) / 2;
        const auto candidate = densest(edges, middle, middle);
        if (candidate.count >= n) {
            high = middle;
            best = candidate;
        } else {
            low = middle;
        }
    }
    auto result = extract_crop(pose, edges, best.x, best.y, high, high);
    if (int(result.size()) < n) throw std::logic_error("Crop count could not be reconstructed");
    result.resize(n);
    const auto box = bounds(result);
    for (auto& t : result) {
        t.x = (t.x - box[0]) * dilation;
        t.y = (t.y - box[1]) * dilation;
    }
    return result;
}

double trial_width(double previous) {
    return std::floor((previous / dilation - 2e-8) * 1e8) / 1e8;
}

void export_near_misses(const char* donor_path, const char* trial_path, const char* output_path) {
    std::ifstream input(donor_path), trials(trial_path);
    std::ofstream output(output_path);
    if (!input || !trials || !output) throw std::runtime_error("Unable to open the near-miss inputs or output");
    std::map<int, Layout> donors;
    Layout donor;
    while (read_crop_donor(input, donor)) {
        donors.emplace(int(donor.size()), std::move(donor));
    }
    output << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(16);
    std::string line;
    std::getline(trials, line);
    int saved = 0;
    while (std::getline(trials, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        int n, count, deficit, source;
        double previous, rotation, offer;
        if (!(row >> n >> previous >> count >> deficit >> source >> rotation >> offer)) {
            throw std::runtime_error("Invalid crop trial row");
        }
        const double width = trial_width(previous);
        const int upright = int(width);
        if (n < 500 || deficit != 1 || count <= upright * upright) continue;
        const auto pose = rotate(donors.at(source), rotation);
        const CropEdges edges(pose);
        const auto window = densest(edges, width, width);
        if (window.count != count) throw std::logic_error("Near crop could not be reconstructed");
        const auto seed = fit(pose, edges, window, width, count);
        if (!feasible(seed)) throw std::logic_error("Near crop has overlaps");
        write_pose(output, count, seed);
        ++saved;
    }
    std::cout << "Saved " << saved << " crops with one square missing\n";
}

struct Trial {
    int count = 0, donor = 0;
    double angle = 0, old = 0, best_side = 100;
    Layout best;
};

void check() {
    std::mt19937 rng(2093);
    std::uniform_real_distribution<double> coordinate(-2, 2), angle(-pi / 4, pi / 4);
    for (double width : {0.7, 1.05, 2.45, 3.2, 5.2}) {
        for (int sample = 0; sample < 16; ++sample) {
            Layout data;
            for (int i = 0; i < 18; ++i) data.push_back(tile(coordinate(rng), coordinate(rng), angle(rng)));
            const CropEdges edges(data);
            const auto result = densest(edges, width, width);
            int best = 0;
            for (double x : edges.left) for (double y : edges.bottom) {
                best = std::max(best, int(extract_crop(data, edges, x, y, width, width).size()));
            }
            if (best != result.count || best != int(extract_crop(data, edges, result.x, result.y, width, width).size())) {
                throw std::logic_error("Crop count differs from exhaustive edge enumeration");
            }
        }
    }
    std::cout << "Crop sweep matched 80 exhaustive controls\n";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--check") {
        check();
        return 0;
    }
    if (argc == 5 && std::string_view(argv[1]) == "--near") {
        export_near_misses(argv[2], argv[3], argv[4]);
        return 0;
    }
    if (argc != 6 && (argc != 7 || std::string_view(argv[6]) != "--fine")) {
        std::cerr << "Usage: large_donor_search donors.txt sides.tsv trials.csv candidate.csv minimum_n [--fine]\n";
        return 2;
    }
    std::ifstream input(argv[1]), sides(argv[2]);
    std::ofstream trials(argv[3]), output(argv[4]);
    if (!input || !sides || !trials || !output) throw std::runtime_error("Unable to open inputs or outputs");
    std::array<Trial, max_n + 1> targets;
    std::map<double, std::vector<int>> widths;
    const int minimum = std::stoi(argv[5]);
    int n = 0;
    double previous = 0;
    while (sides >> n >> previous) {
        if (n < minimum) continue;
        auto& result = targets.at(n);
        result.old = previous;
        const double width = trial_width(previous);
        widths[width].push_back(n);
    }

    int checks = 0, donors = 0;
    Layout source;
    while (read_crop_donor(input, source)) {
        const int count = int(source.size());
        for (double rotation : orientations(source, argc == 7)) {
            const auto pose = rotate(source, rotation);
            const CropEdges edges(pose);
            for (const auto& [width, sizes] : widths) {
                const auto window = densest(edges, width, width);
                ++checks;
                for (int size : sizes) {
                    auto& result = targets[size];
                    if (window.count > result.count) {
                        result.count = window.count;
                        result.donor = count;
                        result.angle = rotation;
                    }
                    if (window.count < size) continue;
                    auto seed = fit(pose, edges, window, width, size);
                    const double candidate = side(seed);
                    if (candidate < result.old - 1e-8 && candidate < result.best_side && feasible(seed)) {
                        result.best_side = candidate;
                        result.best = std::move(seed);
                        std::cout << "n=" << size << " offer from " << count << ' ' << std::setprecision(15)
                                  << candidate << '\n' << std::flush;
                    }
                }
            }
        }
        if (++donors % 20 == 0) std::cout << "Searched " << donors << " donors\n" << std::flush;
    }
    trials << "n,old_side,best_count,deficit,donor,rotation,offer\n" << std::setprecision(15);
    output << "id,n,square_id,x,y,angle\n" << std::fixed << std::setprecision(16);
    int wins = 0;
    for (int n = minimum; n <= max_n; ++n) {
        const auto& result = targets[n];
        if (result.old == 0) continue;
        trials << n << ',' << result.old << ',' << result.count << ',' << n - result.count << ','
               << result.donor << ',' << result.angle << ',' << (result.best.empty() ? 0 : result.best_side) << '\n';
        if (!result.best.empty()) ++wins;
        write_pose(output, n, result.best);
    }
    std::cout << donors << " donors, " << checks << " distinct side and orientation trials, "
              << wins << " floating-point offers\n";
}
