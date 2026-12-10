// Catalogue translated interior crops and compose a monotone fault chain.
#include <iomanip>
#include <iostream>
#include <string_view>
#include <tuple>

#include "corner_geometry.hpp"
#include "crop_windows.hpp"

namespace {
using namespace corner_packing;
constexpr double room = 3e-8;

struct Gadget {
    int w = 0, h = 0, bonus = 0, source = 0, mask = 0;
    Layout pose;
};

struct Library {
    int size;
    double fraction;
    std::vector<Gadget> items;

    Library(int k,double f) : size(k),fraction(f),items((k+1)*(k+1)*4) {}

    int key(int w,int h,int tips) const { return (w*(size+1)+h)*4+tips; }

    void insert(const Layout& pose,int w,int h,int source) {
        const int gain = int(pose.size())-w*h;
        if (gain<=0) return;
        const auto bounds_original = bounds(pose);
        const double width = bounds_original[2]-bounds_original[0];
        const double height = bounds_original[3]-bounds_original[1];
        for (bool transposed : {false,true}) {
            const int a = transposed ? h : w, b = transposed ? w : h;
            const double patch_width = transposed ? height : width;
            const double patch_height = transposed ? width : height;
            const double spare_x = a*pitch+fraction-patch_width-room;
            const double spare_y = b*pitch+fraction-patch_height-room;
            if (spare_x<0 || spare_y<0) continue;
            for (int reflect : {0,1,2,3}) {
                Layout turned;
                turned.reserve(pose.size());
                for (auto t : pose) {
                    double x = t.x-bounds_original[0], y = t.y-bounds_original[1], angle = t.angle;
                    if (transposed) { std::swap(x,y); angle = -angle; }
                    if (reflect&1) { x = patch_width-x; angle = -angle; }
                    if (reflect&2) { y = patch_height-y; angle = -angle; }
                    turned.push_back(tile(x,y,angle));
                }
                for (double dx : {room*.4,spare_x}) for (double dy : {room*.4,spare_y}) {
                    int tips = 3;
                    for (const auto& t : turned) {
                        if (t.x+dx-t.half<fraction+room && t.y+dy+t.half>b*pitch-room) tips &= ~1;
                        if (t.x+dx+t.half>a*pitch-room && t.y+dy-t.half<fraction+room) tips &= ~2;
                    }
                    auto& current = items[key(a,b,tips)];
                    if (gain<=current.bonus) continue;
                    current = {a,b,gain,source,tips,turned};
                    for (auto& t : current.pose) { t.x += dx; t.y += dy; }
                }
            }
        }
    }
};

struct Window { int count; double x,y; };

std::vector<Window> shortlist(const CropEdges& edges,double width,double height,int need) {
    std::vector<Window> best;
    visit_crop_windows(edges,width,height,[&](int count,double x,double y) {
        if (count<need || (best.size()==3 && count<best.back().count)) return;
        const auto same = std::find_if(best.begin(),best.end(),[&](const auto& item) {
            return std::abs(item.x-x)<.25 && std::abs(item.y-y)<.25;
        });
        if (same!=best.end()) {
            if (same->count>=count) return;
            *same = {count,x,y};
        } else best.push_back({count,x,y});
        std::sort(best.begin(),best.end(),[](auto a,auto b) { return a.count>b.count; });
        if (best.size()>3) best.pop_back();
    });
    return best;
}

std::size_t catalogue(Library& library,const Layout& raw,int source) {
    Layout pose = raw;
    const auto old = bounds(pose);
    for (auto& t : pose) {
        t.x = (t.x-old[0])*pitch;
        t.y = (t.y-old[1])*pitch;
    }
    const auto box = bounds(pose);
    const CropEdges edges(pose);
    const int max_w = std::min(int(std::ceil((box[2]-box[0])/pitch)),library.size);
    const int max_h = std::min(int(std::ceil((box[3]-box[1])/pitch)),library.size);
    std::size_t checked = 0;
    for (int w=1;w<=max_w;++w) for (int h=1;h<=max_h;++h) {
        const int area = w*h;
        if (area>=int(pose.size())) continue;
        const double width = w*pitch+library.fraction-4*room;
        const double height = h*pitch+library.fraction-4*room;
        if (width*height < area+1) continue;
        const auto windows = shortlist(edges,width,height,area+1);
        ++checked;
        for (auto window : windows) {
            auto crop = extract_crop(pose,edges,window.x,window.y,width,height);
            if (crop.size()!=std::size_t(window.count)) throw std::logic_error("Crop count mismatch");
            library.insert(crop,w,h,source);
        }
    }
    return checked;
}

struct Entry {
    int bonus = -1, previous = -1, gadget = -1, width = 0, height = 0;
};

struct Choice {
    int bonus;
    std::vector<Entry> chain;
};

Choice chain(const Library& library,bool ignore_tips) {
    const int k = library.size;
    std::vector<Entry> values(2*(k+1)*(k+1));
    const auto index = [k](int w,int h,int free) { return 2*(w*(k+1)+h)+free; };
    std::vector<int> usable;
    for (int id=0;id<int(library.items.size());++id) {
        const auto& g = library.items[id];
        if (!g.bonus) continue;
        const int free = bool(g.mask&2);
        usable.push_back(id);
        auto& root = values[index(g.w,g.h,free)];
        if (g.bonus>root.bonus) root = {g.bonus,-1,id,g.w,g.h};
    }
    int best_id = 0;
    for (int w=1;w<=k;++w) for (int h=1;h<=k;++h) for (int free=0;free<=1;++free) {
        const int node = index(w,h,free);
        const auto parent = values[node];
        if (parent.bonus < 0) continue;
        if (parent.bonus>values[best_id].bonus) best_id = node;
        for (int id : usable) {
            const auto& g = library.items[id];
            for (auto [dx,dy] : {std::pair{0,0},std::pair{1,0},std::pair{0,1}}) {
                if (!ignore_tips && !dx && !dy && !free && !(g.mask&1)) continue;
                const int next_w = w+g.w+dx,next_h = h+g.h+dy;
                if (next_w>k || next_h>k) continue;
                auto& next = values[index(next_w,next_h,bool(g.mask&2))];
                if (parent.bonus+g.bonus>next.bonus) {
                    next = {parent.bonus+g.bonus,node,id,next_w,next_h};
                }
            }
        }
    }
    const int best = std::max(0,values[best_id].bonus);
    std::vector<Entry> path;
    for (int id=best ? best_id : -1;id>=0;id=values[id].previous) path.push_back(values[id]);
    std::reverse(path.begin(),path.end());
    return {best,std::move(path)};
}

Layout compose(const Library& library,const Choice& choice) {
    const int k = library.size;
    std::vector<int> height(k,0);
    std::vector<bool> occupied(k*k,false);
    Layout out;
    int prior = 0,previous_y = k;
    for (const auto& entry : choice.chain) {
        const auto& shape = library.items[entry.gadget];
        const int x = entry.width-shape.w,y = k-entry.height;
        for (int col=prior;col<x;++col) height[col] = previous_y;
        for (int col=x;col<x+shape.w;++col) {
            height[col] = y;
            for (int row=y;row<y+shape.h;++row) occupied[row*k+col] = true;
        }
        for (auto t : shape.pose) {
            t.x += x*pitch+room;
            t.y += y*pitch+room;
            out.push_back(t);
        }
        prior = entry.width;
        previous_y = y;
    }
    for (int col=prior;col<k;++col) height[col] = previous_y;
    for (int col=0;col<k;++col) for (int row=0;row<k;++row) {
        if (occupied[row*k+col]) continue;
        const double jump = row>=height[col] ? library.fraction : 0.;
        out.push_back(tile(col*pitch+.5+jump+room,row*pitch+.5+jump+room,0.));
    }
    if (out.size()!=std::size_t(k*k+choice.bonus)) throw std::logic_error("Fault chain count mismatch");
    return out;
}

void check() {
    const double box = 2.708;
    const Layout source{tile(.5,.5,0),tile(box-.5,.5,0),tile(.5,box-.5,0),tile(box-.5,box-.5,0),
                        tile(box/2,box/2,pi/4)};
    if (!legal(source,box)) throw std::logic_error("Control gadget is invalid");
    Library library(5,.711);
    catalogue(library,source,5);
    const auto path = chain(library,false);
    if (path.bonus!=2 || !legal(compose(library,path),5.711002)) throw std::logic_error("Fault chain control failed");
    std::cout << "Crop and two-gadget chain controls passed\n";
}

void write(std::ostream& out,const Layout& pose,int n,double box) {
    const int count = std::min(n,int(pose.size()));
    out << n << ' ' << box << " fault_chain " << count << '\n';
    for (int i=0;i<count;++i) {
        const auto& t = pose[i];
        out << t.x << ' ' << t.y << ' ' << t.angle << '\n';
    }
}
} // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--check") { check(); return 0; }
    if (argc!=8) {
        std::cerr << "Usage: fault_chain donors.csv n target_side stride catalogue.csv layout.txt chain.csv\n";
        return 2;
    }
    const int n = std::stoi(argv[2]), stride = std::stoi(argv[4]);
    const double box = std::stod(argv[3]);
    const int k = int(std::floor(box));
    const double fraction = box-k*pitch-5e-7;
    if (n<1 || n>max_n || k<2 || k>33 || !(fraction>0. && fraction<1.) || stride<1) {
        throw std::runtime_error("Invalid fault chain experiment bounds");
    }
    const auto input = read_layouts(argv[1]);
    Library library(k,fraction);
    int donors = 0;
    std::size_t windows = 0;
    for (int m=1;m<=max_n;++m) {
        if (m%stride && std::abs(m-n)>12 && m>88) continue;
        if (input[m].empty()) continue;
        windows += catalogue(library,input[m],m);
        ++donors;
    }
    std::ofstream inventory(argv[5]),layout(argv[6]),record(argv[7]);
    if (!inventory || !layout || !record) throw std::runtime_error("Unable to open fault chain outputs");
    inventory << "width,height,bonus,top_left_free,bottom_right_free,donor\n";
    for (const auto& g : library.items) {
        if (g.bonus) inventory << g.w << ',' << g.h << ',' << g.bonus << ',' << bool(g.mask&1) << ','
                               << bool(g.mask&2) << ',' << g.source << '\n';
    }
    const auto certified = chain(library,false), optimistic = chain(library,true);
    const auto selected = compose(library,certified);
    if (!legal(selected,box)) throw std::logic_error("Constructed fault chain overlaps or exceeds the box");
    layout << std::setprecision(16);
    write(layout,selected,n,box);
    record << "width,height,bonus,donor,extent_x,extent_y,achieved_count,optimistic_count,donors,windows\n";
    for (const auto& e : certified.chain) {
        const auto& g = library.items[e.gadget];
        record << g.w << ',' << g.h << ',' << g.bonus << ',' << g.source << ',' << e.width << ',' << e.height << ','
               << selected.size() << ',' << k*k+optimistic.bonus << ',' << donors << ',' << windows << '\n';
    }
    std::cout << "n=" << n << " donors=" << donors << " crop windows=" << windows
              << " full=" << selected.size() << " optimistic=" << k*k+optimistic.bonus << std::endl;
}
