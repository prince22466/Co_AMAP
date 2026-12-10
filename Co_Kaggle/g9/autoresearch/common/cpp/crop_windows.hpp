#pragma once

#include <numeric>

#include "packing_geometry.hpp"

namespace packing {
inline bool read_crop_donor(std::istream& input, Layout& pose) {
    int count = 0;
    if (!(input >> count)) {
        if (input.eof()) return false;
        throw std::runtime_error("Invalid crop donor header");
    }
    if (count < 1) throw std::runtime_error("Crop donor must contain at least one tile");
    pose.clear();
    pose.reserve(count);
    for (int i = 0; i < count; ++i) {
        double x = 0, y = 0, angle = 0;
        if (!(input >> x >> y >> angle) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(angle)) {
            throw std::runtime_error("Invalid crop donor geometry");
        }
        pose.push_back(tile(x, y, angle));
    }
    return true;
}

struct CropEdges {
    std::vector<double> left, right, bottom, top, rows;
    std::vector<int> by_left, by_right, bottom_rank;

    explicit CropEdges(const Layout& pose) {
        for (const auto& t : pose) {
            left.push_back(t.x - t.half);
            right.push_back(t.x + t.half);
            bottom.push_back(t.y - t.half);
            top.push_back(t.y + t.half);
        }
        by_left.resize(pose.size());
        std::iota(by_left.begin(), by_left.end(), 0);
        by_right = by_left;
        std::sort(by_left.begin(), by_left.end(), [&](int a, int b) { return left[a] < left[b]; });
        std::sort(by_right.begin(), by_right.end(), [&](int a, int b) { return right[a] < right[b]; });
        rows = bottom;
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        for (double y : bottom) {
            bottom_rank.push_back(int(std::upper_bound(rows.begin(), rows.end(), y) - rows.begin()));
        }
    }
};

namespace crop_detail {
// Range increments track how many tiles fit for each candidate bottom edge.
class Counter {
    struct Cell { int peak = 0, offset = 0, row = 0; };
    std::vector<Cell> tree;
    int size;

    void add(int i, int x, int y, int lo, int hi, int delta) {
        auto& current = tree[i];
        if (lo <= x && y <= hi) {
            current.peak += delta;
            current.offset += delta;
            return;
        }
        const int mid = (x + y) / 2;
        if (lo < mid) add(i * 2, x, mid, lo, hi, delta);
        if (hi > mid) add(i * 2 + 1, mid, y, lo, hi, delta);
        const auto& left = tree[i * 2];
        const auto& right = tree[i * 2 + 1];
        const auto& best = left.peak >= right.peak ? left : right;
        current.peak = current.offset + best.peak;
        current.row = best.row;
    }

public:
    explicit Counter(int rows) : size(1) {
        while (size < rows) size *= 2;
        tree.resize(2 * size);
        for (int i = 0; i < size; ++i) tree[size + i].row = i;
        for (int i = size - 1; i > 0; --i) tree[i].row = tree[i * 2].row;
    }

    void add(int lo, int hi, int delta) {
        if (lo < hi) add(1, 0, size, lo, hi, delta);
    }
    int peak() const { return tree[1].peak; }
    int row() const { return tree[1].row; }
};
}  // namespace crop_detail

template <typename Visitor>
void visit_crop_windows(const CropEdges& edges, double width, double height, Visitor visitor) {
    crop_detail::Counter counts(int(edges.rows.size()));
    std::vector<int> lower;
    lower.reserve(edges.top.size());
    for (double y : edges.top) {
        lower.push_back(int(std::lower_bound(edges.rows.begin(), edges.rows.end(), y - height) - edges.rows.begin()));
    }
    const int size = int(edges.left.size());
    int enter = 0, leave = 0;
    for (int j : edges.by_left) {
        const double x = edges.left[j];
        while (enter < size && edges.right[edges.by_right[enter]] - width <= x) {
            const int i = edges.by_right[enter++];
            if (edges.right[i] - width <= edges.left[i]) counts.add(lower[i], edges.bottom_rank[i], 1);
        }
        while (leave < size && edges.left[edges.by_left[leave]] < x) {
            const int i = edges.by_left[leave++];
            if (edges.right[i] - width <= edges.left[i]) counts.add(lower[i], edges.bottom_rank[i], -1);
        }
        if (counts.peak() > 0) visitor(counts.peak(), x, edges.rows[counts.row()]);
    }
}

inline Layout extract_crop(const Layout& pose, const CropEdges& edges, double x, double y,
                           double width, double height) {
    Layout result;
    for (int i = 0; i < int(pose.size()); ++i) {
        if (edges.left[i] >= x && edges.right[i] - width <= x &&
            edges.bottom[i] >= y && edges.top[i] - height <= y) {
            result.push_back(pose[i]);
        }
    }
    return result;
}
}  // namespace packing
