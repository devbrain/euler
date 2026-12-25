#include <doctest/doctest.h>
#include <euler/dda/circle_iterator.hh>
#include <euler/dda/ellipse_iterator.hh>
#include "conic_test_support.hh"
#include <euler/coordinates/point2.hh>
#include <euler/angles/degree.hh>
#include <euler/angles/radian.hh>
#include <vector>
#include <unordered_set>
#include <map>
#include <algorithm>
#include <cmath>
#include <functional>
#include <climits>
#include <cstdint>
#include <set>
#include <string>

// Hash function for point2i
namespace std {
    template<>
    struct hash<euler::point2i> {
        size_t operator()(const euler::point2i& p) const {
            return hash<int>()(p.x) ^ (hash<int>()(p.y) << 1);
        }
    };
}

using namespace euler;
using namespace euler::dda;

TEST_CASE("Circle iterator basic functionality") {
    SUBCASE("Small circle") {
        std::unordered_set<point2i> pixels;
        
        for (auto p : circle_pixels(point2i{0, 0}, 5)) {
            pixels.insert(p.pos);
        }
        
        CHECK(!pixels.empty());
        
        // Check all pixels are approximately at radius 5
        for (const auto& p : pixels) {
            float dist = std::sqrt(float(p.x * p.x + p.y * p.y));
            CHECK(dist >= 4.0f);
            CHECK(dist <= 6.0f);
        }
        
        // Should have 8-way symmetry
        for (const auto& p : pixels) {
            CHECK(pixels.count(point2i{-p.x, p.y}) == 1);
            CHECK(pixels.count(point2i{p.x, -p.y}) == 1);
            CHECK(pixels.count(point2i{-p.x, -p.y}) == 1);
        }
    }
    
    SUBCASE("Unit circle") {
        std::vector<point2i> pixels;
        std::unordered_set<point2i> unique_pixels;
        
        auto circle = make_circle_iterator(point2{0.0f, 0.0f}, 1.0f);
        for (; circle != circle_iterator<float>::end(); ++circle) {
            pixels.push_back((*circle).pos);
            unique_pixels.insert((*circle).pos);
        }

        // Unit circle (radius 1) using midpoint algorithm should generate 4 unique pixels
        // at the cardinal points: (±1,0) and (0,±1)
        CHECK(unique_pixels.size() == 4);
        
        // Verify the pixels are at the expected positions
        CHECK(unique_pixels.count(point2i{1, 0}) == 1);
        CHECK(unique_pixels.count(point2i{-1, 0}) == 1);
        CHECK(unique_pixels.count(point2i{0, 1}) == 1);
        CHECK(unique_pixels.count(point2i{0, -1}) == 1);
    }
    
    SUBCASE("Circle with offset center") {
        std::unordered_set<point2i> pixels;
        
        point2i center{10, 20};
        int radius = 8;
        
        for (auto p : circle_pixels(center, radius)) {
            pixels.insert(p.pos);
        }
        
        CHECK(!pixels.empty());
        
        // Check pixels are around the offset center
        for (const auto& p : pixels) {
            float dx = float(p.x - center.x);
            float dy = float(p.y - center.y);
            float dist = std::sqrt(dx * dx + dy * dy);
            CHECK(dist >= float(radius - 1));
            CHECK(dist <= float(radius + 1));
        }
    }
    
    SUBCASE("Zero radius circle") {
        std::vector<point2i> pixels;
        
        for (auto p : circle_pixels(point2i{5, 5}, 0)) {
            pixels.push_back(p.pos);
        }
        
        REQUIRE(pixels.size() == 1);
        CHECK(pixels[0] == point2i{5, 5});
    }
}

TEST_CASE("Arc iterator") {
    SUBCASE("Quarter arc with degrees") {
        std::vector<point2i> pixels;
        
        auto arc = make_arc_iterator(point2{0.0f, 0.0f}, 10.0f,
                                    degree<float>(0), degree<float>(90));
        
        for (; arc != circle_iterator<float>::end(); ++arc) {
            pixels.push_back((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // All pixels should be in first quadrant
        for (const auto& p : pixels) {
            CHECK(p.x >= 0);
            CHECK(p.y >= 0);
        }
    }
    
    SUBCASE("Arc crossing 0 degrees") {
        std::unordered_set<point2i> pixels;
        
        auto arc = make_arc_iterator(point2{0.0f, 0.0f}, 8.0f,
                                    degree<float>(270), degree<float>(90));
        
        for (; arc != circle_iterator<float>::end(); ++arc) {
            pixels.insert((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Should have pixels in quadrants 1 and 4
        bool has_q1 = false, has_q4 = false;
        for (const auto& p : pixels) {
            if (p.x > 0 && p.y > 0) has_q1 = true;
            if (p.x > 0 && p.y < 0) has_q4 = true;
        }
        CHECK(has_q1);
        CHECK(has_q4);
    }
    
    SUBCASE("Arc with radians") {
        std::vector<point2i> pixels;
        
        auto arc = make_arc_iterator(point2{0.0f, 0.0f}, 10.0f,
                                    radian<float>(0), radian<float>(pi/2));
        
        for (; arc != circle_iterator<float>::end(); ++arc) {
            pixels.push_back((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Should be similar to degree version
        for (const auto& p : pixels) {
            CHECK(p.x >= 0);
            CHECK(p.y >= 0);
        }
    }
}

TEST_CASE("Filled circle iterator") {
    SUBCASE("Small filled circle") {
        std::unordered_set<point2i> pixels;
        
        auto filled = make_filled_circle_iterator(point2{0.0f, 0.0f}, 5.0f);
        
        for (; filled != filled_circle_iterator<float>::end(); ++filled) {
            auto s = *filled;
            for (int x = s.x_start; x <= s.x_end; ++x) {
                pixels.insert(point2i{x, s.y});
            }
        }
        
        CHECK(!pixels.empty());
        
        // Check all pixels are within radius
        for (const auto& p : pixels) {
            float dist = std::sqrt(float(p.x * p.x + p.y * p.y));
            CHECK(dist <= 5.5f);
        }
        
        // Check we have a solid fill (no holes)
        // For each scanline, check continuity
        std::map<int, std::vector<int>> scanlines;
        for (const auto& p : pixels) {
            scanlines[p.y].push_back(p.x);
        }
        
        for (auto& [y, xs] : scanlines) {
            std::sort(xs.begin(), xs.end());
            // Check no gaps
            for (size_t i = 1; i < xs.size(); ++i) {
                CHECK(xs[i] - xs[i-1] <= 1);
            }
        }
    }
    
    SUBCASE("Filled circle spans are symmetric") {
        std::vector<span> spans;
        
        auto filled = make_filled_circle_iterator(point2{0.0f, 0.0f}, 10.0f);
        for (; filled != filled_circle_iterator<float>::end(); ++filled) {
            spans.push_back(*filled);
        }
        
        CHECK(!spans.empty());
        
        // Each span should be centered at x=0 for a circle at origin
        for (const auto& s : spans) {
            CHECK(s.x_start == -s.x_end);
        }
    }
}

TEST_CASE("Circle iterator edge cases") {
    SUBCASE("Large radius") {
        std::unordered_set<point2i> pixels;
        
        auto circle = make_circle_iterator(point2{0.0f, 0.0f}, 100.0f);
        int count = 0;
        for (; circle != circle_iterator<float>::end(); ++circle) {
            pixels.insert((*circle).pos);
            count++;
            if (count > 1000) break; // Safety limit
        }
        
        CHECK(!pixels.empty());
        CHECK(pixels.size() > 300); // Should have many pixels for large circle
    }
    
    SUBCASE("Floating point precision") {
        // Test with non-integer center and radius
        std::vector<point2i> pixels;
        
        point2f float_center{0.3f, 0.7f};
        float float_radius = 5.4f;
        
        // The algorithm rounds center and radius to integers
        point2i int_center = round(float_center);
        int int_radius = static_cast<int>(std::round(float_radius));
        
        auto circle = make_circle_iterator(float_center, float_radius);
        for (; circle != circle_iterator<float>::end(); ++circle) {
            pixels.push_back((*circle).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Check pixels are at appropriate distance from the INTEGER center
        for (const auto& p : pixels) {
            float dx = static_cast<float>(p.x - int_center.x);
            float dy = static_cast<float>(p.y - int_center.y);
            float dist = std::sqrt(dx * dx + dy * dy);
            // Allow some tolerance for discrete pixel positions
            CHECK(dist >= static_cast<float>(int_radius) - 1.0f);
            CHECK(dist <= static_cast<float>(int_radius) + 1.0f);
        }
    }
}

namespace {

using conic_test::cell;

std::vector<cell> circle_outline(int radius) {
    return conic_test::cells_of(circle_iterator<int>(point2i{0, 0}, radius));
}

std::vector<span> circle_fill(int radius) {
    return conic_test::spans_of(filled_circle_iterator<int>(point2i{0, 0}, radius));
}

std::string circle_picture(int radius) {
    return conic_test::picture(radius, radius, circle_outline(radius), circle_fill(radius));
}

/// The textbook midpoint circle: decision 3 - 2r, updated with the column before it advances
std::set<cell> bresenham_circle(int radius) {
    std::set<cell> cells;
    int x = 0;
    int y = radius;
    int decision = 3 - 2 * radius;
    while (x <= y) {
        for (const auto& [u, v] : {cell{x, y}, cell{y, x}}) {
            cells.insert({u, v});
            cells.insert({-u, v});
            cells.insert({u, -v});
            cells.insert({-u, -v});
        }
        if (decision < 0) {
            decision += 4 * x + 6;
        } else {
            decision += 4 * (x - y) + 10;
            --y;
        }
        ++x;
    }
    return cells;
}

/// The outline's pixels with x >= 0 in a row, as a span; {y, 0, -1} when there are none
span outline_run(const std::vector<cell>& outline, int y) {
    span run{y, 0, -1};
    for (const auto& [x, row] : outline) {
        if (row == y && x >= 0) {
            run.x_start = run.x_end < run.x_start ? x : std::min(run.x_start, x);
            run.x_end = std::max(run.x_end, x);
        }
    }
    return run;
}

bool same_span(const span& lhs, const span& rhs) {
    return lhs.y == rhs.y && lhs.x_start == rhs.x_start && lhs.x_end == rhs.x_end;
}

} // namespace

TEST_CASE("Circle pictures for small radii") {
    // '#' outline, 'o' the fill inside it, rows from the top (dy = -r) down
    const std::vector<std::string> pictures = {
        "#\n",
        ".#.\n"
        "#o#\n"
        ".#.\n",
        ".###.\n"
        "#ooo#\n"
        "#ooo#\n"
        "#ooo#\n"
        ".###.\n",
        "..###..\n"
        ".#ooo#.\n"
        "#ooooo#\n"
        "#ooooo#\n"
        "#ooooo#\n"
        ".#ooo#.\n"
        "..###..\n",
        "...###...\n"
        ".##ooo##.\n"
        ".#ooooo#.\n"
        "#ooooooo#\n"
        "#ooooooo#\n"
        "#ooooooo#\n"
        ".#ooooo#.\n"
        ".##ooo##.\n"
        "...###...\n",
        "...#####...\n"
        "..#ooooo#..\n"
        ".#ooooooo#.\n"
        "#ooooooooo#\n"
        "#ooooooooo#\n"
        "#ooooooooo#\n"
        "#ooooooooo#\n"
        "#ooooooooo#\n"
        ".#ooooooo#.\n"
        "..#ooooo#..\n"
        "...#####...\n",
        "....#####....\n"
        "...#ooooo#...\n"
        "..#ooooooo#..\n"
        ".#ooooooooo#.\n"
        "#ooooooooooo#\n"
        "#ooooooooooo#\n"
        "#ooooooooooo#\n"
        "#ooooooooooo#\n"
        "#ooooooooooo#\n"
        ".#ooooooooo#.\n"
        "..#ooooooo#..\n"
        "...#ooooo#...\n"
        "....#####....\n",
    };
    for (int radius = 0; radius < static_cast<int>(pictures.size()); ++radius) {
        CAPTURE(radius);
        CHECK(circle_picture(radius) == pictures[static_cast<size_t>(radius)]);
    }
    
    // Radius 5 in the iterator's order: one column of the flat octant after another
    const std::vector<cell> order = {
        {0, 5}, {0, -5}, {5, 0}, {-5, 0},
        {1, 5}, {-1, 5}, {1, -5}, {-1, -5}, {5, 1}, {-5, 1}, {5, -1}, {-5, -1},
        {2, 5}, {-2, 5}, {2, -5}, {-2, -5}, {5, 2}, {-5, 2}, {5, -2}, {-5, -2},
        {3, 4}, {-3, 4}, {3, -4}, {-3, -4}, {4, 3}, {-4, 3}, {4, -3}, {-4, -3},
    };
    CHECK(circle_outline(5) == order);
}

TEST_CASE("Circle outline and fill rules for every radius up to 100") {
    for (int radius = 0; radius <= 100; ++radius) {
        CAPTURE(radius);
        const auto outline = circle_outline(radius);
        const auto fill = circle_fill(radius);
        CHECK(conic_test::check_conic(radius, radius, outline, fill, true) == "");
        
        // The textbook pixels, each once
        const std::set<cell> unique(outline.begin(), outline.end());
        CHECK(unique.size() == outline.size());
        CHECK(unique == bresenham_circle(radius));
    }
}

TEST_CASE("Circle row and column functions agree with the iterators") {
    for (int radius = 0; radius <= 100; ++radius) {
        CAPTURE(radius);
        const auto outline = circle_outline(radius);
        const auto fill = circle_fill(radius);
        bool rows_agree = true;
        for (const auto& s : fill) {
            rows_agree = rows_agree && s.x_end == circle_row_half_width(radius, s.y)
                         && same_span(circle_row_outline(radius, s.y), outline_run(outline, s.y));
        }
        CHECK(rows_agree);
        
        // Each row starts a pixel or less from its answer, so it costs O(1)
        bool estimates_close = true;
        for (int dy = 0; dy <= radius; ++dy) {
            const auto estimate = static_cast<int>(euler::dda::detail::circle_row_estimate(
                static_cast<std::uint64_t>(radius), static_cast<std::uint64_t>(dy)));
            estimates_close = estimates_close && std::abs(estimate - circle_row_half_width(radius, dy)) <= 1;
        }
        CHECK(estimates_close);
        CHECK(circle_row_half_width(radius, radius + 1) == -1);
        CHECK(circle_row_half_width(radius, -radius - 1) == -1);
        CHECK(same_span(circle_row_outline(radius, radius + 1), span{radius + 1, 0, -1}));
        
        // Membership is the fill
        bool membership_agrees = true;
        for (int dy = -radius - 1; dy <= radius + 1; ++dy) {
            const int half = circle_row_half_width(radius, dy);
            for (int dx = -radius - 1; dx <= radius + 1; ++dx) {
                membership_agrees = membership_agrees && circle_contains(radius, dx, dy) == (std::abs(dx) <= half);
            }
        }
        CHECK(membership_agrees);
        
        // The flat octant holds one pixel per column, up to the diagonal
        std::vector<cell> octant;
        for (const auto& c : outline) {
            if (c.first >= 0 && c.first <= c.second) {
                octant.push_back(c);
            }
        }
        std::sort(octant.begin(), octant.end());
        const int last = circle_octant_last_x(radius);
        std::vector<cell> columns;
        for (int dx = 0; dx <= last; ++dx) {
            columns.emplace_back(dx, circle_octant_y(radius, dx));
        }
        CHECK(octant == columns);
        CHECK(circle_contains(radius, last, last));
        CHECK_FALSE(circle_contains(radius, last + 1, last + 1));
    }
    
    // No circle for a negative radius
    CHECK(circle_outline(-1).empty());
    CHECK(circle_fill(-3).empty());
    CHECK_FALSE(circle_contains(-1, 0, 0));
    CHECK(circle_row_half_width(-1, 0) == -1);
    CHECK(circle_octant_last_x(-2) == -1);
}

TEST_CASE("Circle rows and columns of large radii") {
    for (const int radius : {46341, 1000000, 1000000000, INT_MAX / 2, INT_MAX}) {
        CAPTURE(radius);
        const auto big = static_cast<std::uint64_t>(radius);
        auto inside = [big](std::uint64_t x, std::uint64_t y) {
            return x <= big && y <= big && x * x + y * y - std::max(x, y) < big * big;
        };
        
        // Each row reaches the last pixel inside the circle
        for (const int dy : {0, 1, 1000, radius / 3, radius / 2, radius - 1000, radius - 1, radius}) {
            CAPTURE(dy);
            const int half = circle_row_half_width(radius, dy);
            const auto row = static_cast<std::uint64_t>(dy);
            CHECK(inside(static_cast<std::uint64_t>(half), row));
            CHECK_FALSE(inside(static_cast<std::uint64_t>(half) + 1, row));
            CHECK(circle_row_half_width(radius, -dy) == half);
            const span run = circle_row_outline(radius, dy);
            CHECK(run.x_end == half);
            // The run starts right after the next row out ends, or at its own end
            const int next = dy < radius ? circle_row_half_width(radius, dy + 1) : -1;
            CHECK(run.x_start == static_cast<int>(std::min<std::int64_t>(std::int64_t{next} + 1, half)));
        }
        CHECK(circle_row_half_width(radius, 0) == radius);
        CHECK(circle_row_half_width(radius, radius) > 0);
        
        // The top rows, where the outline runs longest; each row starts a pixel or less from its answer, so it
        // costs O(1)
        bool top_rows_exact = true;
        for (int dy = radius; dy > radius - 2000; --dy) {
            const auto half = static_cast<std::uint64_t>(circle_row_half_width(radius, dy));
            const auto row = static_cast<std::uint64_t>(dy);
            const auto estimate = euler::dda::detail::circle_row_estimate(big, row);
            top_rows_exact = top_rows_exact && inside(half, row) && !inside(half + 1, row)
                             && estimate + 1 >= half && estimate <= half + 1;
        }
        CHECK(top_rows_exact);
        
        // Each column of the flat octant takes the last pixel inside the circle
        const int last = circle_octant_last_x(radius);
        CHECK(inside(static_cast<std::uint64_t>(last), static_cast<std::uint64_t>(last)));
        CHECK_FALSE(inside(static_cast<std::uint64_t>(last) + 1, static_cast<std::uint64_t>(last) + 1));
        for (const int dx : {0, 1, 1000, radius / 2, last}) {
            CAPTURE(dx);
            const auto column = static_cast<std::uint64_t>(dx);
            const int dy = circle_octant_y(radius, dx);
            CHECK(inside(column, static_cast<std::uint64_t>(dy)));
            CHECK_FALSE(inside(column, static_cast<std::uint64_t>(dy) + 1));
        }
        
        // The iterators start the same way
        filled_circle_iterator<int> fill(point2i{0, 0}, radius);
        for (int i = 0; i < 3; ++i, ++fill) {
            const span s = *fill;
            CHECK(s.y == i - radius);
            CHECK(s.x_end == circle_row_half_width(radius, s.y));
            CHECK(s.x_start == -s.x_end);
        }
        circle_iterator<int> outline(point2i{0, 0}, radius);
        std::set<cell> first_columns;
        for (int i = 0; i < 12; ++i, ++outline) {
            first_columns.insert({(*outline).pos.x, (*outline).pos.y});
        }
        const int top = circle_octant_y(radius, 1);
        const std::set<cell> expected = {
            {0, radius}, {0, -radius}, {radius, 0}, {-radius, 0},
            {1, top}, {-1, top}, {1, -top}, {-1, -top}, {top, 1}, {-top, 1}, {top, -1}, {-top, -1},
        };
        CHECK(first_columns == expected);
    }
}

TEST_CASE("Circle arcs") {
    SUBCASE("A full turn draws the whole outline") {
        const auto whole = circle_outline(9);
        const std::set<cell> circle_cells(whole.begin(), whole.end());
        auto arc_cells = [](auto start, auto end) {
            return conic_test::cells_of(circle_iterator<double>(point2d{0, 0}, 9.0, start, end));
        };
        for (const auto& turn : {arc_cells(radian<double>(0), radian<double>(constants<double>::two_pi)),
                                 arc_cells(radian<double>(1), radian<double>(1 + constants<double>::two_pi)),
                                 arc_cells(radian<double>(-2), radian<double>(9)),
                                 arc_cells(degree<double>(3), degree<double>(363))}) {
            const std::set<cell> unique(turn.begin(), turn.end());
            CHECK(unique.size() == turn.size());
            CHECK(unique == circle_cells);
        }
        auto float_turn = conic_test::cells_of(
            circle_iterator<float>(point2f{0, 0}, 9.0f, degree<float>(3), degree<float>(363)));
        CHECK(std::set<cell>(float_turn.begin(), float_turn.end()) == circle_cells);
    }
    
    SUBCASE("Less than a full turn wraps") {
        // 1 .. 1 + 2π - 0.5 leaves out the angles between 0.5 and 1
        auto part = conic_test::cells_of(circle_iterator<double>(
            point2d{0, 0}, 9.0, radian<double>(1), radian<double>(1 + constants<double>::two_pi - 0.5)));
        const auto whole = circle_outline(9);
        std::set<cell> expected;
        for (const auto& [x, y] : whole) {
            const double angle = circle_pixel_angle<double>(x, y);
            if (angle >= 1 || angle <= 0.5) {
                expected.insert({x, y});
            }
        }
        CHECK(std::set<cell>(part.begin(), part.end()) == expected);
        CHECK(expected.size() < whole.size());
    }
    
    SUBCASE("An arc is the outline's pixels at its angles") {
        for (int radius = 0; radius <= 40; ++radius) {
            CAPTURE(radius);
            const auto whole = circle_outline(radius);
            for (const auto& [start, end] : {std::pair{0.1, 0.2}, std::pair{1.0, 4.0}, std::pair{5.5, 0.3},
                                            std::pair{-0.4, 0.4}, std::pair{2.0, 2.0}}) {
                CAPTURE(start);
                CAPTURE(end);
                const arc_range<double> range(start, end);
                std::vector<cell> expected;
                for (const auto& [x, y] : whole) {
                    if (range.contains(circle_pixel_angle<double>(x, y))) {
                        expected.emplace_back(x, y);
                    }
                }
                // Columns with no pixel in the arc do not end it
                CHECK(conic_test::cells_of(circle_iterator<double>(point2d{0, 0}, static_cast<double>(radius),
                                                                   start, end)) == expected);
            }
        }
    }
    
    SUBCASE("Pixel angles") {
        CHECK(circle_pixel_angle<double>(1, 0) == 0);
        CHECK(circle_pixel_angle<double>(0, 1) == doctest::Approx(constants<double>::half_pi));
        CHECK(circle_pixel_angle<double>(-1, 0) == doctest::Approx(constants<double>::pi));
        CHECK(circle_pixel_angle<double>(1, -1) == doctest::Approx(7 * constants<double>::quarter_pi));
        CHECK(static_cast<double>(circle_pixel_angle<float>(0, -3))
              == doctest::Approx(static_cast<double>(3 * constants<float>::half_pi)));
    }
}
