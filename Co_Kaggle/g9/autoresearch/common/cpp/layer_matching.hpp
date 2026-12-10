#pragma once

#include <algorithm>
#include <array>
#include <queue>
#include <vector>

struct Edges {
    std::array<int, 16> indexes{};
    int count = 0;
};

class Matching {
    const std::vector<Edges>& graph;
    std::vector<int> left, right, levels;

    bool augment(int a) {
        const auto& edges = graph[a];
        for (int i = 0; i < edges.count; ++i) {
            const int b = edges.indexes[i], mate = right[b];
            if (mate < 0 || (levels[mate] == levels[a] + 1 && augment(mate))) {
                left[a] = b;
                right[b] = a;
                return true;
            }
        }
        levels[a] = -1;
        return false;
    }

    bool layer() {
        std::queue<int> queue;
        for (int a = 0; a < int(left.size()); ++a) {
            levels[a] = left[a] < 0 ? 0 : -1;
            if (left[a] < 0) {
                queue.push(a);
            }
        }
        bool reaches_free = false;
        while (!queue.empty()) {
            const int a = queue.front();
            queue.pop();
            const auto& edges = graph[a];
            for (int i = 0; i < edges.count; ++i) {
                const int mate = right[edges.indexes[i]];
                if (mate < 0) {
                    reaches_free = true;
                } else if (levels[mate] < 0) {
                    levels[mate] = levels[a] + 1;
                    queue.push(mate);
                }
            }
        }
        return reaches_free;
    }

public:
    Matching(const std::vector<Edges>& graph_, int right_count)
        : graph(graph_), left(graph.size(), -1), right(right_count, -1), levels(graph.size()) {}

    void reset(int right_count) {
        std::fill(left.begin(), left.end(), -1);
        right.assign(right_count, -1);
    }

    int solve(int stop) {
        int count = 0;
        for (int a = 0; a < int(left.size()); ++a) {
            const auto& edges = graph[a];
            for (int i = 0; i < edges.count; ++i) {
                const int b = edges.indexes[i];
                if (right[b] < 0) {
                    left[a] = b;
                    right[b] = a;
                    ++count;
                    break;
                }
            }
            if (count >= stop) {
                return count;
            }
        }
        while (layer()) {
            for (int a = 0; a < int(left.size()); ++a) {
                if (left[a] < 0 && augment(a) && ++count >= stop) {
                    return count;
                }
            }
        }
        return count;
    }

    template <class Layout>
    Layout independent_set(const Layout& rotated, const Layout& orthogonal) const {
        std::vector<bool> reached_a(left.size(), false), reached_b(right.size(), false);
        std::queue<int> queue;
        for (int a = 0; a < int(left.size()); ++a) {
            if (left[a] < 0) {
                reached_a[a] = true;
                queue.push(a);
            }
        }
        while (!queue.empty()) {
            const int a = queue.front();
            queue.pop();
            const auto& edges = graph[a];
            for (int i = 0; i < edges.count; ++i) {
                const int b = edges.indexes[i];
                if (reached_b[b]) {
                    continue;
                }
                reached_b[b] = true;
                const int mate = right[b];
                if (mate >= 0 && !reached_a[mate]) {
                    reached_a[mate] = true;
                    queue.push(mate);
                }
            }
        }
        Layout result;
        for (int a = 0; a < int(left.size()); ++a) {
            if (reached_a[a]) {
                result.push_back(rotated[a]);
            }
        }
        for (int b = 0; b < int(right.size()); ++b) {
            if (!reached_b[b]) {
                result.push_back(orthogonal[b]);
            }
        }
        return result;
    }
};

