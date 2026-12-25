#include <doctest/doctest.h>
#include <euler/dda/ellipse_iterator.hh>
#include <euler/dda/circle_iterator.hh>
#include "conic_test_support.hh"
#include <euler/coordinates/point2.hh>
#include <euler/angles/degree.hh>
#include <euler/angles/radian.hh>
#include <euler/core/compiler.hh>
#include <map>
#include <vector>
#include <unordered_set>
#include <cmath>
#include <functional>
#include <algorithm>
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

EULER_DISABLE_WARNING_PUSH
EULER_DISABLE_WARNING_STRICT_OVERFLOW
TEST_CASE("Ellipse iterator basic functionality") {
    SUBCASE("Axis-aligned ellipse") {
        std::unordered_set<point2i> pixels;
        
        auto ellipse = make_ellipse_iterator(point2{0.0f, 0.0f}, 10.0f, 5.0f);
        for (; ellipse != ellipse_iterator<float>::end(); ++ellipse) {
            pixels.insert((*ellipse).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Check 4-way symmetry
        for (const auto& p : pixels) {
            CHECK(pixels.count(point2i{-p.x, p.y}) == 1);
            CHECK(pixels.count(point2i{p.x, -p.y}) == 1);
            CHECK(pixels.count(point2i{-p.x, -p.y}) == 1);
        }
        
        // Check approximate ellipse equation
        for (const auto& p : pixels) {
            float x_norm = float(p.x) / 10.0f;
            float y_norm = float(p.y) / 5.0f;
            float dist = x_norm * x_norm + y_norm * y_norm;
            CHECK(dist >= 0.5f);  // Inside boundary
            CHECK(dist <= 2.0f);  // Outside boundary
        }
    }
    
    SUBCASE("Circle as ellipse") {
        std::unordered_set<point2i> ellipse_pixels, circle_pixel_set;
        
        // Ellipse with equal axes
        auto ellipse = make_ellipse_iterator(point2{0.0f, 0.0f}, 8.0f, 8.0f);
        for (; ellipse != ellipse_iterator<float>::end(); ++ellipse) {
            ellipse_pixels.insert((*ellipse).pos);
        }
        
        // Regular circle
        for (auto p : circle_pixels(point2i{0, 0}, 8)) {
            circle_pixel_set.insert(p.pos);
        }
        
        // Should produce similar pixels (allow for algorithm differences)
        // Count how many pixels are common
        int common_pixels = 0;
        for (const auto& p : ellipse_pixels) {
            if (circle_pixel_set.count(p) > 0) {
                common_pixels++;
            }
        }
        
        // An ellipse with equal axes is the circle
        CHECK(common_pixels == static_cast<int>(ellipse_pixels.size()));
        CHECK(ellipse_pixels == circle_pixel_set);
    }
    
    SUBCASE("Tall ellipse") {
        std::vector<point2i> pixels;
        
        auto ellipse = make_ellipse_iterator(point2{0.0f, 0.0f}, 5.0f, 10.0f);
        for (; ellipse != ellipse_iterator<float>::end(); ++ellipse) {
            pixels.push_back((*ellipse).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Should extend more in y direction
        int max_x = 0, max_y = 0;
        for (const auto& p : pixels) {
            max_x = std::max(max_x, std::abs(p.x));
            max_y = std::max(max_y, std::abs(p.y));
        }
        CHECK(max_y > max_x);
    }
    
    SUBCASE("Degenerate ellipse") {
        std::vector<point2i> pixels;
        
        // Zero minor axis
        auto ellipse = make_ellipse_iterator(point2{5.0f, 5.0f}, 0.0f, 0.0f);
        for (; ellipse != ellipse_iterator<float>::end(); ++ellipse) {
            pixels.push_back((*ellipse).pos);
        }
        
        REQUIRE(pixels.size() == 1);
        CHECK(pixels[0] == point2i{5, 5});
    }
}

TEST_CASE("Ellipse arc iterator") {
    SUBCASE("Quarter ellipse arc") {
        std::vector<point2i> pixels;
        
        auto arc = make_ellipse_arc_iterator(point2{0.0f, 0.0f}, 10.0f, 5.0f,
                                            degree<float>(0), degree<float>(90));
        
        for (; arc != ellipse_iterator<float>::end(); ++arc) {
            pixels.push_back((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // All pixels in first quadrant
        for (const auto& p : pixels) {
            CHECK(p.x >= 0);
            CHECK(p.y >= 0);
        }
    }
    
    SUBCASE("Ellipse arc accounting for stretching") {
        std::unordered_set<point2i> pixels;
        
        // Arc from 0 to 180 degrees
        auto arc = make_ellipse_arc_iterator(point2{0.0f, 0.0f}, 20.0f, 10.0f,
                                            radian<float>(0), radian<float>(pi));
        
        for (; arc != ellipse_iterator<float>::end(); ++arc) {
            pixels.insert((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Should only have pixels in upper half
        for (const auto& p : pixels) {
            CHECK(p.y >= 0);
        }
        
        // Should span full width
        bool has_left = false, has_right = false;
        for (const auto& p : pixels) {
            if (p.x <= -15) has_left = true;
            if (p.x >= 15) has_right = true;
        }
        CHECK(has_left);
        CHECK(has_right);
    }
}

TEST_CASE("Filled ellipse iterator") {
    SUBCASE("Basic filled ellipse") {
        std::unordered_set<point2i> pixels;
        
        auto filled = make_filled_ellipse_iterator(point2{0.0f, 0.0f}, 8.0f, 4.0f);
        
        for (; filled != filled_ellipse_iterator<float>::end(); ++filled) {
            auto s = *filled;
            for (int x = s.x_start; x <= s.x_end; ++x) {
                pixels.insert(point2i{x, s.y});
            }
        }
        
        CHECK(!pixels.empty());
        
        // Every pixel is inside the ellipse once moved half a pixel towards the centre along x or y
        for (const auto& p : pixels) {
            const float x_norm = float(p.x) / 8.0f;
            const float y_norm = float(p.y) / 4.0f;
            const float x_inner = (std::fabs(float(p.x)) - 0.5f) / 8.0f;
            const float y_inner = (std::fabs(float(p.y)) - 0.5f) / 4.0f;
            CHECK((x_inner * x_inner + y_norm * y_norm < 1.0f || x_norm * x_norm + y_inner * y_inner < 1.0f));
        }
        
        // Check symmetric spans
        std::map<int, std::pair<int, int>> spans;
        auto filled2 = make_filled_ellipse_iterator(point2{0.0f, 0.0f}, 8.0f, 4.0f);
        for (; filled2 != filled_ellipse_iterator<float>::end(); ++filled2) {
            auto s = *filled2;
            spans[s.y] = {s.x_start, s.x_end};
        }
        
        for (const auto& [y, span] : spans) {
            CHECK(span.first == -span.second); // Symmetric around x=0
        }
    }
    
    SUBCASE("Filled ellipse coverage") {
        // Check that filled ellipse has no holes
        std::unordered_set<point2i> boundary, filled;
        
        // Get boundary pixels
        auto ellipse = make_ellipse_iterator(point2{0.0f, 0.0f}, 10.0f, 6.0f);
        for (; ellipse != ellipse_iterator<float>::end(); ++ellipse) {
            boundary.insert((*ellipse).pos);
        }
        
        // Get filled pixels
        auto fill_iter = make_filled_ellipse_iterator(point2{0.0f, 0.0f}, 10.0f, 6.0f);
        for (; fill_iter != filled_ellipse_iterator<float>::end(); ++fill_iter) {
            auto s = *fill_iter;
            for (int x = s.x_start; x <= s.x_end; ++x) {
                filled.insert(point2i{x, s.y});
            }
        }
        
        // The fill covers the whole outline
        int contained = 0;
        for (const auto& p : boundary) {
            if (filled.count(p) > 0) {
                contained++;
            }
        }
        CHECK(!boundary.empty());
        CHECK(contained == static_cast<int>(boundary.size()));
    }
}

TEST_CASE("Antialiased ellipse iterator") {
    SUBCASE("AA ellipse coverage") {
        std::vector<aa_pixel<float>> pixels;
        
        auto aa_ellipse = make_aa_ellipse_iterator(point2{0.0f, 0.0f}, 10.0f, 5.0f);
        
        for (; aa_ellipse != aa_ellipse_iterator<float>::end(); ++aa_ellipse) {
            pixels.push_back(*aa_ellipse);
        }
        
        CHECK(!pixels.empty());
        
        // Check coverage values
        for (const auto& p : pixels) {
            CHECK(p.coverage >= 0.0f);
            CHECK(p.coverage <= 1.0f);
            CHECK(p.distance >= 0.0f);
        }
        
        // Should have pixels with partial coverage
        bool has_partial = false;
        for (const auto& p : pixels) {
            if (p.coverage > 0.0f && p.coverage < 1.0f) {
                has_partial = true;
                break;
            }
        }
        CHECK(has_partial);
    }
    
    SUBCASE("AA ellipse smoothness") {
        auto aa_ellipse = make_aa_ellipse_iterator(point2{0.0f, 0.0f}, 20.0f, 10.0f);
        
        int total_pixels = 0;
        int edge_pixels = 0;
        
        for (; aa_ellipse != aa_ellipse_iterator<float>::end(); ++aa_ellipse) {
            auto p = *aa_ellipse;
            total_pixels++;
            if (p.coverage < 0.9f) {
                edge_pixels++;
            }
        }
        
        CHECK(total_pixels > 0);
        CHECK(edge_pixels > 0);
        
        // Edge pixels should be a reasonable fraction
        float edge_ratio = float(edge_pixels) / float(total_pixels);
        CHECK(edge_ratio > 0.1f);
        // MESSAGE("Total pixels: " << total_pixels
        //         << ", Edge pixels: " << edge_pixels
        //         << ", Edge ratio: " << edge_ratio);
        CHECK(edge_ratio <= 1.0f); // Just check it's valid
    }
}
EULER_DISABLE_WARNING_POP

namespace {

using conic_test::cell;

std::vector<cell> ellipse_outline(int a, int b) {
    return conic_test::cells_of(ellipse_iterator<int>(point2i{0, 0}, a, b));
}

std::vector<span> ellipse_fill(int a, int b) {
    return conic_test::spans_of(filled_ellipse_iterator<int>(point2i{0, 0}, a, b));
}

std::set<cell> transposed(const std::vector<cell>& cells) {
    std::set<cell> result;
    for (const auto& [x, y] : cells) {
        result.insert({y, x});
    }
    return result;
}

/// The outline's pixels with x >= 0 in a row, as a span; {y, 0, -1} when there are none
span ellipse_outline_run(const std::vector<cell>& outline, int y) {
    span run{y, 0, -1};
    for (const auto& [x, row] : outline) {
        if (row == y && x >= 0) {
            run.x_start = run.x_end < run.x_start ? x : std::min(run.x_start, x);
            run.x_end = std::max(run.x_end, x);
        }
    }
    return run;
}

bool same_row(const span& lhs, const span& rhs) {
    return lhs.y == rhs.y && lhs.x_start == rhs.x_start && lhs.x_end == rhs.x_end;
}

/// Exact membership, in 64 bits: a pixel's edge midpoint facing the centre is strictly inside the ellipse
bool member64(std::uint64_t a, std::uint64_t b, std::uint64_t x, std::uint64_t y) {
    if (x > a || y > b) {
        return false;
    }
    const std::uint64_t column = 2 * x > 0 ? 2 * x - 1 : 1;
    const std::uint64_t row = 2 * y > 0 ? 2 * y - 1 : 1;
    return (b * column) * (b * column) < (2 * a) * (2 * a) * ((b - y) * (b + y))
           || (a * row) * (a * row) < (2 * b) * (2 * b) * ((a - x) * (a + x));
}

} // namespace

TEST_CASE("Ellipse pictures") {
    struct shape {
        int a;
        int b;
        std::string picture;
    };
    // '#' outline, 'o' the fill inside it, rows from the top (dy = -b) down
    const std::vector<shape> shapes = {
        {8, 4,
         ".....#######.....\n"
         "..###ooooooo###..\n"
         ".#ooooooooooooo#.\n"
         "#ooooooooooooooo#\n"
         "#ooooooooooooooo#\n"
         "#ooooooooooooooo#\n"
         ".#ooooooooooooo#.\n"
         "..###ooooooo###..\n"
         ".....#######.....\n"},
        {20, 3,
         ".........#######################.........\n"
         "...######ooooooooooooooooooooooo######...\n"
         ".##ooooooooooooooooooooooooooooooooooo##.\n"
         "#ooooooooooooooooooooooooooooooooooooooo#\n"
         ".##ooooooooooooooooooooooooooooooooooo##.\n"
         "...######ooooooooooooooooooooooo######...\n"
         ".........#######################.........\n"},
        {8, 1,
         "..#############..\n"
         "##ooooooooooooo##\n"
         "..#############..\n"},
        {1, 5,
         ".#.\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         "#o#\n"
         ".#.\n"},
        {2, 1,
         ".###.\n"
         "#ooo#\n"
         ".###.\n"},
        {3, 7,
         "..###..\n"
         ".#ooo#.\n"
         ".#ooo#.\n"
         ".#ooo#.\n"
         "#ooooo#\n"
         "#ooooo#\n"
         "#ooooo#\n"
         "#ooooo#\n"
         "#ooooo#\n"
         "#ooooo#\n"
         "#ooooo#\n"
         ".#ooo#.\n"
         ".#ooo#.\n"
         ".#ooo#.\n"
         "..###..\n"},
        {0, 3, "#\n#\n#\n#\n#\n#\n#\n"},
        {3, 0, "#######\n"},
        {0, 0, "#\n"},
    };
    for (const auto& [a, b, picture] : shapes) {
        CAPTURE(a);
        CAPTURE(b);
        CHECK(conic_test::picture(a, b, ellipse_outline(a, b), ellipse_fill(a, b)) == picture);
    }
}

TEST_CASE("Ellipse outline and fill rules for every pair of axes up to 40") {
    for (int a = 0; a <= 40; ++a) {
        for (int b = 0; b <= 40; ++b) {
            CAPTURE(a);
            CAPTURE(b);
            const auto outline = ellipse_outline(a, b);
            const auto fill = ellipse_fill(a, b);
            CHECK(conic_test::check_conic(a, b, outline, fill, false) == "");
            
            // Swapping the axes transposes the shape
            const auto swapped = ellipse_outline(b, a);
            CHECK(transposed(outline) == std::set<cell>(swapped.begin(), swapped.end()));
            
            // The row functions are the iterators' rows
            bool rows_agree = true;
            for (const auto& s : fill) {
                rows_agree = rows_agree && s.x_end == ellipse_row_half_width(a, b, s.y)
                             && same_row(ellipse_row_outline(a, b, s.y), ellipse_outline_run(outline, s.y));
            }
            CHECK(rows_agree);
            
            // Each row starts a pixel or less from its answer, so it costs O(1)
            bool estimates_close = true;
            for (int dy = 0; dy <= b; ++dy) {
                const auto estimate = static_cast<int>(euler::dda::detail::ellipse_row_estimate(
                    static_cast<std::uint64_t>(a), static_cast<std::uint64_t>(b), static_cast<std::uint64_t>(dy)));
                estimates_close = estimates_close && std::abs(estimate - ellipse_row_half_width(a, b, dy)) <= 1;
            }
            CHECK(estimates_close);
            CHECK(ellipse_row_half_width(a, b, b + 1) == -1);
            CHECK(ellipse_row_half_width(a, b, -b - 1) == -1);
            CHECK(same_row(ellipse_row_outline(a, b, b + 1), span{b + 1, 0, -1}));
        }
    }
}

TEST_CASE("Ellipse membership is the fill") {
    for (int a = 0; a <= 40; a += 3) {
        for (int b = 0; b <= 40; ++b) {
            CAPTURE(a);
            CAPTURE(b);
            bool agrees = true;
            for (int dy = -b - 1; dy <= b + 1; ++dy) {
                const int half = ellipse_row_half_width(a, b, dy);
                for (int dx = -a - 1; dx <= a + 1; ++dx) {
                    agrees = agrees && ellipse_contains(a, b, dx, dy) == (std::abs(dx) <= half)
                             && ellipse_contains(b, a, dy, dx) == ellipse_contains(a, b, dx, dy);
                }
            }
            CHECK(agrees);
        }
    }
}

TEST_CASE("An ellipse with equal axes is the circle") {
    for (int radius = 0; radius <= 100; ++radius) {
        CAPTURE(radius);
        const auto outline = ellipse_outline(radius, radius);
        const auto circle = conic_test::cells_of(circle_iterator<int>(point2i{0, 0}, radius));
        CHECK(std::set<cell>(outline.begin(), outline.end()) == std::set<cell>(circle.begin(), circle.end()));
        CHECK(conic_test::same_spans(ellipse_fill(radius, radius),
                                     conic_test::spans_of(filled_circle_iterator<int>(point2i{0, 0}, radius))));
    }
    for (const int radius : {1000000, 1000000000, INT_MAX}) {
        CAPTURE(radius);
        for (const int dy : {0, 1, 7, radius / 3, radius / 2, radius - 2, radius}) {
            CHECK(ellipse_row_half_width(radius, radius, dy) == circle_row_half_width(radius, dy));
            CHECK(same_row(ellipse_row_outline(radius, radius, dy), circle_row_outline(radius, dy)));
        }
    }
}

TEST_CASE("Ellipse rows of large axes") {
    // Exact in 64 bits for these axes
    for (const auto& [a, b] : {std::pair{1000000, 1000}, std::pair{1000, 1000000}, std::pair{40000, 40000},
                               std::pair{65537, 3}}) {
        CAPTURE(a);
        CAPTURE(b);
        const auto ua = static_cast<std::uint64_t>(a);
        const auto ub = static_cast<std::uint64_t>(b);
        const int step = std::max(1, b / 997);
        bool rows_exact = true;
        for (int dy = 0; dy <= b; dy += step) {
            const int half = ellipse_row_half_width(a, b, dy);
            const auto row = static_cast<std::uint64_t>(dy);
            rows_exact = rows_exact && half >= 0 && member64(ua, ub, static_cast<std::uint64_t>(half), row)
                         && !member64(ua, ub, static_cast<std::uint64_t>(half) + 1, row)
                         && ellipse_row_half_width(a, b, -dy) == half;
        }
        CHECK(rows_exact);
        CHECK(ellipse_row_half_width(a, b, 0) == a);
    }
    
    // Past 64 bits: the transposed shape agrees, and rows stay next to the true curve
    for (const auto& [a, b] : {std::pair{1000000000, 1000000}, std::pair{INT_MAX, INT_MAX / 3},
                               std::pair{INT_MAX / 2, 5}, std::pair{INT_MAX, 1}, std::pair{1, INT_MAX}}) {
        CAPTURE(a);
        CAPTURE(b);
        for (const int dy : {0, 1, b / 3, b / 2, b - 1, b}) {
            CAPTURE(dy);
            const int half = ellipse_row_half_width(a, b, dy);
            CHECK(ellipse_contains(a, b, half, dy));
            CHECK(ellipse_contains(b, a, dy, half));
            // A row as wide as the ellipse ends at a, with no pixel past it to ask about
            if (half < a) {
                CHECK_FALSE(ellipse_contains(a, b, half + 1, dy));
                CHECK_FALSE(ellipse_contains(b, a, dy, half + 1));
            } else {
                CHECK(half == a);
            }
            // The outline's run starts right after the next row out ends, or at its own end
            const span run = ellipse_row_outline(a, b, dy);
            const int next = dy < b ? ellipse_row_half_width(a, b, dy + 1) : -1;
            CHECK(run.x_end == half);
            CHECK(run.x_start == static_cast<int>(std::min<std::int64_t>(std::int64_t{next} + 1, half)));
            // A pixel or less from the answer, so the row costs O(1)
            const auto estimate = euler::dda::detail::ellipse_row_estimate(
                static_cast<std::uint64_t>(a), static_cast<std::uint64_t>(b), static_cast<std::uint64_t>(dy));
            CHECK(estimate + 1 >= static_cast<std::uint64_t>(half));
            CHECK(estimate <= static_cast<std::uint64_t>(half) + 1);
            // Between the curve at the row's centre and at its inner edge, give or take half a pixel
            auto curve_at = [width = static_cast<double>(a), height = static_cast<double>(b)](double y) {
                const double ratio = y / height;
                return width * std::sqrt(std::max(0.0, 1 - ratio * ratio));
            };
            CHECK(static_cast<double>(half) >= curve_at(dy) - 1.0);
            CHECK(static_cast<double>(half) <= curve_at(std::max(0.0, dy - 0.5)) + 1.0);
        }
        
        // The fill's first rows
        filled_ellipse_iterator<int> fill(point2i{0, 0}, a, b);
        for (int i = 0; i < 3; ++i, ++fill) {
            const span s = *fill;
            CHECK(s.y == i - b);
            CHECK(s.x_end == ellipse_row_half_width(a, b, s.y));
            CHECK(s.x_start == -s.x_end);
        }
    }
    
    // No ellipse for a negative axis
    CHECK(ellipse_outline(-1, 3).empty());
    CHECK(ellipse_fill(3, -1).empty());
    CHECK_FALSE(ellipse_contains(-1, 3, 0, 0));
    CHECK(ellipse_row_half_width(3, -1, 0) == -1);
}

TEST_CASE("Ellipse arcs") {
    SUBCASE("A full turn draws the whole outline") {
        const auto whole = ellipse_outline(11, 5);
        const std::set<cell> ellipse_cells(whole.begin(), whole.end());
        auto arc_cells = [](auto start, auto end) {
            return conic_test::cells_of(ellipse_iterator<double>(point2d{0, 0}, 11.0, 5.0, start, end));
        };
        for (const auto& turn : {arc_cells(radian<double>(0), radian<double>(constants<double>::two_pi)),
                                 arc_cells(radian<double>(1), radian<double>(1 + constants<double>::two_pi)),
                                 arc_cells(degree<double>(-90), degree<double>(400))}) {
            const std::set<cell> unique(turn.begin(), turn.end());
            CHECK(unique.size() == turn.size());
            CHECK(unique == ellipse_cells);
        }
    }
    
    SUBCASE("An arc is the outline's pixels at its angles") {
        for (const auto& [a, b] : {std::pair{0, 0}, std::pair{1, 4}, std::pair{9, 2}, std::pair{17, 6},
                                   std::pair{30, 1}, std::pair{6, 0}, std::pair{0, 6}}) {
            CAPTURE(a);
            CAPTURE(b);
            const auto whole = ellipse_outline(a, b);
            for (const auto& [start, end] : {std::pair{0.1, 0.2}, std::pair{1.0, 4.0}, std::pair{5.5, 0.3},
                                            std::pair{-0.4, 0.4}, std::pair{3.0, 3.3}}) {
                CAPTURE(start);
                CAPTURE(end);
                const arc_range<double> range(start, end);
                std::vector<cell> expected;
                for (const auto& [x, y] : whole) {
                    if (range.contains(ellipse_pixel_angle<double>(a, b, x, y))) {
                        expected.emplace_back(x, y);
                    }
                }
                // Positions with no pixel in the arc do not end it
                CHECK(conic_test::cells_of(ellipse_iterator<double>(point2d{0, 0}, static_cast<double>(a),
                                                                    static_cast<double>(b), start, end))
                      == expected);
            }
        }
    }
    
    SUBCASE("Pixel angles follow the ellipse's parameter") {
        CHECK(ellipse_pixel_angle<double>(4, 2, 4, 0) == 0);
        CHECK(ellipse_pixel_angle<double>(4, 2, 0, 2) == doctest::Approx(constants<double>::half_pi));
        CHECK(ellipse_pixel_angle<double>(4, 2, -4, 0) == doctest::Approx(constants<double>::pi));
        // (a cos t, b sin t) at t = π/4
        CHECK(ellipse_pixel_angle<double>(4, 2, 2, 1) == doctest::Approx(constants<double>::quarter_pi));
        CHECK(ellipse_pixel_angle<double>(4, 2, 2, -1) == doctest::Approx(7 * constants<double>::quarter_pi));
    }
}
