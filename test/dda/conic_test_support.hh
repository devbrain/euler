// Shared checks for the circle and ellipse rasterization tests
#pragma once

#include <euler/dda/dda_traits.hh>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace conic_test {

using cell = std::pair<int, int>;  // (x, y)

/// Every pixel an iterator gives, in order
template<typename Iterator>
std::vector<cell> cells_of(Iterator it) {
    std::vector<cell> cells;
    for (; it != euler::dda::dda_sentinel{}; ++it) {
        const auto p = *it;
        cells.emplace_back(p.pos.x, p.pos.y);
    }
    return cells;
}

/// Every span an iterator gives, in order
template<typename Iterator>
std::vector<euler::dda::span> spans_of(Iterator it) {
    std::vector<euler::dda::span> spans;
    for (; it != euler::dda::dda_sentinel{}; ++it) {
        spans.push_back(*it);
    }
    return spans;
}

/// Every pixel a batched iterator gives, in order
template<typename Batched>
std::vector<cell> batched_cells_of(Batched&& batched) {
    std::vector<cell> cells;
    while (!batched.at_end()) {
        const auto& batch = batched.current_batch();
        for (size_t i = 0; i < batch.count; ++i) {
            cells.emplace_back(batch.pixels[i].pos.x, batch.pixels[i].pos.y);
        }
        batched.next_batch();
    }
    return cells;
}

/// Every span a batched iterator gives, in order
template<typename Batched>
std::vector<euler::dda::span> batched_spans_of(Batched&& batched) {
    std::vector<euler::dda::span> spans;
    while (!batched.at_end()) {
        const auto& batch = batched.current_batch();
        for (size_t i = 0; i < batch.count; ++i) {
            spans.push_back(batch.pixels[i]);
        }
        batched.next_batch();
    }
    return spans;
}

inline bool same_spans(std::vector<euler::dda::span> lhs, std::vector<euler::dda::span> rhs) {
    auto by_row = [](const euler::dda::span& l, const euler::dda::span& r) { return l.y < r.y; };
    std::sort(lhs.begin(), lhs.end(), by_row);
    std::sort(rhs.begin(), rhs.end(), by_row);
    return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                      [](const euler::dda::span& l, const euler::dda::span& r) {
                          return l.y == r.y && l.x_start == r.x_start && l.x_end == r.x_end;
                      });
}

/// 4·F(u/2, v/2) for the ellipse F(x, y) = b²x² + a²y² - a²b², at doubled coordinates u, v
inline long long doubled_ellipse(long long a, long long b, long long u, long long v) {
    return b * b * u * u + a * a * v * v - 4 * a * a * b * b;
}

/// Whether the curve crosses the pixel's vertical or horizontal centre segment: the segment's inner end (the
/// centre when the pixel is on the axis) inside the ellipse, its outer end outside or on it
inline bool crosses_curve(long long a, long long b, long long x, long long y) {
    const bool column = doubled_ellipse(a, b, 2 * x, std::max(2 * y - 1, 0LL)) < 0
                        && doubled_ellipse(a, b, 2 * x, 2 * y + 1) >= 0;
    const bool row = doubled_ellipse(a, b, std::max(2 * x - 1, 0LL), 2 * y) < 0
                     && doubled_ellipse(a, b, 2 * x + 1, 2 * y) >= 0;
    return column || row;
}

/**
 * @brief Checks an outline and its fill against every rule the rasterizers promise
 * @param a Horizontal semi-axis (the radius for a circle)
 * @param b Vertical semi-axis
 * @param outline The outline's pixels, relative to the centre, in the iterator's order
 * @param fill The fill's spans, relative to the centre
 * @param circle Whether to check the 8-fold symmetry of a circle too
 * @return Empty when every check passes, otherwise the first failure
 *
 * The outline has no duplicates, is symmetric, and its first quadrant is a staircase from (0, b) to (a, 0)
 * with steps right, down or diagonal (8-connected). Each of its pixels lies on the curve: the curve crosses
 * the pixel's vertical or horizontal centre segment. The fill has one span per row, from the outline's
 * leftmost to its rightmost pixel in that row, and the outline is exactly the fill's pixels that have a
 * 4-neighbour outside the fill.
 */
inline std::string check_conic(int a, int b, std::vector<cell> outline, const std::vector<euler::dda::span>& fill,
                               bool circle) {
    const std::string shape = "a=" + std::to_string(a) + " b=" + std::to_string(b) + ": ";
    std::sort(outline.begin(), outline.end());
    if (std::adjacent_find(outline.begin(), outline.end()) != outline.end()) {
        return shape + "duplicate pixel";
    }
    auto has = [&outline](int x, int y) { return std::binary_search(outline.begin(), outline.end(), cell{x, y}); };
    for (const auto& [x, y] : outline) {
        if (!has(-x, y) || !has(x, -y)) {
            return shape + "not symmetric at (" + std::to_string(x) + "," + std::to_string(y) + ")";
        }
        if (circle && !has(y, x)) {
            return shape + "not symmetric about the diagonal at (" + std::to_string(x) + "," + std::to_string(y) + ")";
        }
    }

    // The first quadrant as a staircase from the top
    std::vector<cell> quadrant;
    for (const auto& c : outline) {
        if (c.first >= 0 && c.second >= 0) {
            quadrant.push_back(c);
        }
    }
    std::sort(quadrant.begin(), quadrant.end(), [](const cell& l, const cell& r) {
        return l.second != r.second ? l.second > r.second : l.first < r.first;
    });
    if (quadrant.empty() || quadrant.front() != cell{0, b} || quadrant.back() != cell{a, 0}) {
        return shape + "quadrant does not run from (0, b) to (a, 0)";
    }
    for (size_t i = 1; i < quadrant.size(); ++i) {
        const int dx = quadrant[i].first - quadrant[i - 1].first;
        const int dy = quadrant[i].second - quadrant[i - 1].second;
        if (!((dx == 1 && dy == 0) || (dx == 0 && dy == -1) || (dx == 1 && dy == -1))) {
            return shape + "gap after (" + std::to_string(quadrant[i - 1].first) + ","
                   + std::to_string(quadrant[i - 1].second) + ")";
        }
    }
    if (a > 0 && b > 0) {
        for (const auto& [x, y] : quadrant) {
            if (!crosses_curve(a, b, x, y)) {
                return shape + "(" + std::to_string(x) + "," + std::to_string(y) + ") is off the curve";
            }
        }
    }

    // One span per row, reaching the outline's outermost pixels
    std::vector<euler::dda::span> rows = fill;
    std::sort(rows.begin(), rows.end(), [](const euler::dda::span& l, const euler::dda::span& r) { return l.y < r.y; });
    if (rows.size() != static_cast<size_t>(2 * b + 1)) {
        return shape + "fill has " + std::to_string(rows.size()) + " spans";
    }
    std::vector<int> half(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const int y = static_cast<int>(i) - b;
        if (rows[i].y != y) {
            return shape + "fill misses row " + std::to_string(y);
        }
        int widest = -1;
        for (const auto& c : quadrant) {
            if (c.second == std::abs(y)) {
                widest = std::max(widest, c.first);
            }
        }
        if (rows[i].x_start != -widest || rows[i].x_end != widest) {
            return shape + "fill row " + std::to_string(y) + " is [" + std::to_string(rows[i].x_start) + ", "
                   + std::to_string(rows[i].x_end) + "], outline reaches " + std::to_string(widest);
        }
        half[i] = widest;
    }

    // The outline is the fill's boundary
    auto half_width = [&half, b](int y) { return std::abs(y) > b ? -1 : half[static_cast<size_t>(y + b)]; };
    std::vector<cell> boundary;
    for (int y = -b; y <= b; ++y) {
        const int w = half_width(y);
        for (int x = -w; x <= w; ++x) {
            const bool outside_neighbour = std::abs(x) == w || std::abs(x) > half_width(y - 1)
                                           || std::abs(x) > half_width(y + 1);
            if (outside_neighbour) {
                boundary.emplace_back(x, y);
            }
        }
    }
    std::sort(boundary.begin(), boundary.end());
    if (boundary != outline) {
        return shape + "outline is not the fill's boundary";
    }
    return {};
}

/// The outline drawn over its fill, row by row from y = -b, each row ended by a newline: '#' outline, 'o' fill
/// only, '.' neither, '!' outline outside the fill
inline std::string picture(int a, int b, const std::vector<cell>& outline, const std::vector<euler::dda::span>& fill) {
    const auto width = static_cast<size_t>(2 * a + 2);
    std::string rows(width * static_cast<size_t>(2 * b + 1), '.');
    for (size_t end = width - 1; end < rows.size(); end += width) {
        rows[end] = '\n';
    }
    auto at = [&rows, width, a, b](int x, int y) -> char& {
        return rows[static_cast<size_t>(y + b) * width + static_cast<size_t>(x + a)];
    };
    for (const auto& s : fill) {
        for (int x = s.x_start; x <= s.x_end; ++x) {
            at(x, s.y) = 'o';
        }
    }
    for (const auto& [x, y] : outline) {
        at(x, y) = at(x, y) == 'o' ? '#' : '!';
    }
    return rows;
}

} // namespace conic_test
