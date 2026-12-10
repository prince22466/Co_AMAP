// Find near-square rectangles in existing packings before continuous repair.
#include "crop_windows.hpp"

#include <iomanip>
#include <iostream>

namespace {
using namespace packing;
constexpr double dilation = 1.+8e-9;

struct Trial {
    int n = 0, donor = 0;
    std::string label, portfolio;
    double width = 0.,height = 0.,angle = 0.;
    double measured_width = 0.,measured_height = 0.;
    Layout result;
    std::size_t visits = 0;
};

Layout rotate(const Layout& input,double angle) {
    const double c = std::cos(angle),s = std::sin(angle);
    Layout result;
    result.reserve(input.size());
    for (const auto& t : input) {
        result.push_back(tile(dilation*(c*t.x-s*t.y),dilation*(s*t.x+c*t.y),t.angle+angle));
    }
    return result;
}

void sweep(Trial& trial,const Layout& pose,const CropEdges& edges,int donor,
           const std::string& portfolio,double angle) {
    constexpr double reserve = 1e-7;
    const double width = trial.width-reserve,height = trial.height-reserve;
    int best = int(trial.result.size());
    double bx = 0.,by = 0.;
    bool changed = false;
    visit_crop_windows(edges,width,height,[&](int count,double x,double y) {
        ++trial.visits;
        if (count<=best) return;
        best = count; bx = x; by = y; changed = true;
    });
    if (!changed) return;
    auto result = extract_crop(pose,edges,bx,by,width,height);
    if (result.size()!=std::size_t(best)) throw std::logic_error("Crop could not be reconstructed");
    const auto extent = bounds(result);
    for (auto& t : result) {
        t.x -= extent[0];
        t.y -= extent[1];
    }
    trial.donor = donor;
    trial.portfolio = portfolio;
    trial.angle = angle;
    trial.measured_width = extent[2]-extent[0];
    trial.measured_height = extent[3]-extent[1];
    trial.result = std::move(result);
}

void save(std::ostream& report,const std::string& root,const Trial& trial) {
    report << trial.n << ',' << trial.label << ',' << trial.width << ',' << trial.height
           << ',' << trial.visits << ',' << trial.result.size() << ',' << trial.donor
           << ',' << trial.portfolio << ',' << trial.angle << ',' << trial.measured_width
           << ',' << trial.measured_height << '\n';
    if (int(trial.result.size())<trial.n-1) return;
    std::ofstream out(root+"/seats_"+trial.label+".txt");
    if (!out) throw std::runtime_error("Can't save rectangular crop");
    const int count = std::min(int(trial.result.size()),trial.n);
    out << std::setprecision(17) << trial.n << ' ' << std::max(trial.width,trial.height)
        << " rectangle_crop " << count << '\n';
    for (int i=0;i<count;++i) {
        const auto& t = trial.result[i];
        out << t.x << ' ' << t.y << ' ' << t.angle << '\n';
    }
}
}  // namespace

int main(int argc,char** argv) {
    if (argc<4) {
        std::cerr << "Usage: rectangle_crops shapes.csv output_directory donor.csv [more_donors.csv ...]\n";
        return 2;
    }
    std::ifstream shapes(argv[1]);
    std::ofstream report(std::string(argv[2])+"/summary.csv");
    if (!shapes || !report) throw std::runtime_error("Can't open rectangular crop input or output");
    std::vector<Trial> cases;
    std::string line;
    std::getline(shapes,line);
    while (std::getline(shapes,line)) {
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        Trial trial;
        if (!(row>>trial.n>>trial.label>>trial.width>>trial.height)
            || trial.n<1 || trial.n>max_n || trial.width<1. || trial.height<1.) {
            throw std::runtime_error("Invalid rectangle in " + line);
        }
        cases.push_back(std::move(trial));
    }
    if (cases.empty()) throw std::runtime_error("No rectangles were supplied");

    for (int source=3;source<argc;++source) {
        const auto layouts = read_layouts(argv[source]);
        for (int n=1;n<=max_n;++n) {
            const auto& initial = layouts[n];
            if (initial.empty()) continue;
            std::vector<Trial*> relevant;
            for (auto& trial : cases) if (n>=trial.n-1) relevant.push_back(&trial);
            if (relevant.empty()) continue;
            for (int swap=0;swap<2;++swap) {
                for (double offset : {0.,-.0012,.0012,-.004,.004,-.012,.012,-.026,.026,-.058,.058}) {
                    const double angle = swap*pi/2+offset;
                    const Layout pose = rotate(initial,angle);
                    const CropEdges edges(pose);
                    for (auto* trial : relevant) sweep(*trial,pose,edges,n,std::to_string(source-3),angle);
                }
            }
        }
    }
    report << "n,profile,width,height,window_positions,count,donor,portfolio,rotation,actual_width,actual_height\n"
           << std::setprecision(16);
    for (const auto& trial : cases) save(report,argv[2],trial);
}
