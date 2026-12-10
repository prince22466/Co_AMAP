// Pack exact fractional rectangles using translated donor crops and recursive cuts.
#include <iomanip>
#include <iostream>
#include <string_view>

#include "corner_geometry.hpp"
#include "crop_windows.hpp"

namespace {
using namespace corner_packing;
constexpr double room = 3e-8;

struct Dimensions {
    int w,h,fx,fy;
};

struct Cell {
    int count = 0, donor = 0, left = -1, right = -1, axis = 0;
    Dimensions size{};
    Layout crop;
};

class Composition {
    int width_limit,height_limit,stride;
    std::vector<Cell> table;
    std::array<double,2> fraction;

    int key(int w,int h,int fx,int fy) const { return (w*stride+h)*4+2*fx+fy; }
    double span(int axis,int count,int fractional) const { return count*pitch+fractional*fraction[axis]; }

public:
    Composition(int w_max,int h_max,double fx,double fy)
        : width_limit(w_max),height_limit(h_max),stride(h_max+1),
          table((w_max+1)*stride*4),fraction{fx,fy} {
        for (int w=1;w<=width_limit;++w) for (int h=1;h<=height_limit;++h) {
            for (int fx : {0,1}) for (int fy : {0,1}) {
                auto& cell = table[key(w,h,fx,fy)];
                cell.count = w*h;
                cell.size = {w,h,fx,fy};
            }
        }
    }

    std::size_t add(const Layout& source,int donor) {
        Layout layout = source;
        const auto src = bounds(layout);
        for (auto& t : layout) {
            t.x = (t.x-src[0])*pitch;
            t.y = (t.y-src[1])*pitch;
        }
        const auto physical = bounds(layout);
        const int max_w = std::min(width_limit,int(std::ceil((physical[2]-physical[0])/pitch)));
        const int max_h = std::min(height_limit,int(std::ceil((physical[3]-physical[1])/pitch)));
        const CropEdges edges(layout);
        std::size_t checked = 0;
        for (int w=1;w<=max_w;++w) for (int h=1;h<=max_h;++h) {
            for (auto [fx,fy] : {std::pair{0,1},std::pair{1,0},std::pair{1,1}}) {
                auto& cell = table[key(w,h,fx,fy)];
                const double width = span(0,w,fx)-2*room,height = span(1,h,fy)-2*room;
                const int necessary = cell.count+1;
                if (necessary>int(layout.size()) || width*height<necessary) continue;
                int count = cell.count;
                double cx = 0.,cy = 0.;
                visit_crop_windows(edges,width,height,[&](int size,double x,double y) {
                    if (size>count) { count=size; cx=x; cy=y; }
                });
                ++checked;
                if (count<=cell.count) continue;
                Layout slice = extract_crop(layout,edges,cx,cy,width,height);
                if (slice.size()!=std::size_t(count)) throw std::logic_error("Fractional crop count mismatch");
                const auto box = bounds(slice);
                for (auto& t : slice) {
                    t.x += room-box[0];
                    t.y += room-box[1];
                }
                cell.count = count;
                cell.donor = donor;
                cell.crop = std::move(slice);
            }
        }
        return checked;
    }

    void solve() {
        for (int w=1;w<=width_limit;++w) for (int h=1;h<=height_limit;++h) {
            for (int fx : {0,1}) for (int fy : {0,1}) {
                auto& cell = table[key(w,h,fx,fy)];
                const auto test = [&](int a,int b,int axis) {
                    const int count = table[a].count+table[b].count;
                    if (count<=cell.count) return;
                    cell.count = count;
                    cell.left = a;
                    cell.right = b;
                    cell.axis = axis;
                    cell.donor = 0;
                    cell.crop.clear();
                };
                for (int cut=1;cut<w;++cut) for (int low=0;low<=fx;++low) {
                    test(key(cut,h,low,fy),key(w-cut,h,fx-low,fy),0);
                }
                for (int cut=1;cut<h;++cut) for (int low=0;low<=fy;++low) {
                    test(key(w,cut,fx,low),key(w,h-cut,fx,fy-low),1);
                }
            }
        }
    }

    int capacity() const { return table[key(width_limit,height_limit,1,1)].count; }

    void emit(int id,double origin_x,double origin_y,Layout& result,std::ostream& log) const {
        const auto& cell = table[id];
        if (cell.left>=0) {
            const auto& first = table[cell.left].size;
            emit(cell.left,origin_x,origin_y,result,log);
            emit(cell.right,origin_x+(cell.axis==0 ? span(0,first.w,first.fx) : 0.),
                 origin_y+(cell.axis==1 ? span(1,first.h,first.fy) : 0.),result,log);
            return;
        }
        const auto& [w,h,fx,fy] = cell.size;
        log << w << ',' << h << ',' << fx << ',' << fy << ',' << origin_x << ',' << origin_y << ','
            << cell.count << ',' << cell.donor << '\n';
        if (cell.donor) {
            for (auto t : cell.crop) {
                t.x += origin_x;
                t.y += origin_y;
                result.push_back(t);
            }
        } else {
            for (int x=0;x<w;++x) for (int y=0;y<h;++y) {
                result.push_back(tile(origin_x+x*pitch+.5,origin_y+y*pitch+.5,0.));
            }
        }
    }

    Layout construct(std::ostream& log) const {
        Layout result;
        emit(key(width_limit,height_limit,1,1),room,room,result,log);
        if (int(result.size())!=capacity()) throw std::logic_error("Fractional DP count mismatch");
        return result;
    }
};

void check() {
    const double box = 2.708;
    const Layout source{tile(.5,.5,0),tile(box-.5,.5,0),tile(.5,box-.5,0),tile(box-.5,box-.5,0),
                        tile(box/2,box/2,pi/4)};
    Composition table(4,4,.711,.711);
    table.add(source,5);
    table.solve();
    std::ostringstream log;
    const auto layout = table.construct(log);
    if (table.capacity()!=17 || !legal(layout,4.712)) throw std::logic_error("Fractional DP control failed");
    Composition rectangle(2,3,.711,.723);
    rectangle.add(source,5);
    rectangle.solve();
    const auto rectangular = rectangle.construct(log);
    const auto extent = bounds(rectangular);
    if (rectangle.capacity()!=7 || extent[2]>2.712 || extent[3]>3.724 || !legal(rectangular,3.724)) {
        throw std::logic_error("Asymmetric fractional DP control failed");
    }
    std::cout << "Fractional crop and guillotine controls passed\n";
}
} // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
    if (argc!=8 && argc!=9) {
        std::cerr << "Usage: fractional_composition donors.csv n width stride layout.txt pieces.csv summary.csv [height]\n";
        return 2;
    }
    const int n = std::stoi(argv[2]), stride = std::stoi(argv[4]);
    const double width = std::stod(argv[3]);
    const double height = argc==9 ? std::stod(argv[8]) : width;
    const double box = std::max(width,height);
    const int w = int(std::floor(width)),h = int(std::floor(height));
    const double fx = width-w*pitch-5e-7,fy = height-h*pitch-5e-7;
    if (n<1 || n>max_n || w<2 || h<2 || w>33 || h>33 || !(fx>0. && fx<1. && fy>0. && fy<1.) || stride<1) {
        throw std::runtime_error("Invalid fractional rectangle experiment bounds");
    }
    const auto input = read_layouts(argv[1]);
    Composition table(w,h,fx,fy);
    int donors = 0;
    std::size_t slices = 0;
    for (int m=1;m<=max_n;++m) {
        if (m%stride && std::abs(m-n)>12 && m>88) continue;
        if (input[m].empty()) continue;
        slices += table.add(input[m],m);
        if (width!=height) {
            Layout rotated;
            rotated.reserve(input[m].size());
            for (const auto& t : input[m]) rotated.push_back(tile(t.y,t.x,-t.angle));
            slices += table.add(rotated,m);
        }
        ++donors;
    }
    table.solve();
    std::ofstream out(argv[5]),pieces(argv[6]),summary(argv[7]);
    if (!out || !pieces || !summary) throw std::runtime_error("Unable to write fractional rectangle experiment");
    pieces << "width,height,fraction_x,fraction_y,origin_x,origin_y,count,donor\n" << std::setprecision(16);
    auto layout = table.construct(pieces);
    const auto extent = bounds(layout);
    if (extent[0]<0. || extent[1]<0. || extent[2]>width || extent[3]>height || !legal(layout,box)) {
        throw std::logic_error("Fractional composition overlaps or exceeds the box");
    }
    summary << "n,box,donors,crops,count,side";
    if (width!=height) summary << ",width,height";
    summary << '\n' << std::setprecision(16) << n << ',' << box << ',' << donors
            << ',' << slices << ',' << layout.size() << ',' << side(layout);
    if (width!=height) summary << ',' << width << ',' << height;
    summary << '\n';
    out << std::setprecision(16) << n << ' ' << box << " fractional_composition "
        << std::min(n,int(layout.size())) << '\n';
    for (int i=0;i<std::min(n,int(layout.size()));++i) {
        out << layout[i].x << ' ' << layout[i].y << ' ' << layout[i].angle << '\n';
    }
    std::cout << "n=" << n << " donors=" << donors << " windows=" << slices
              << " full=" << table.capacity() << std::endl;
}
