#include <doctest/doctest.h>
#include <euler/dda/line_iterator.hh>
#include <euler/dda/aa_line_iterator.hh>
#include <euler/dda/thick_line_iterator.hh>
#include <euler/coordinates/point2.hh>
#include <vector>
#include <unordered_set>
#include <cmath>
#include <functional>
#include <limits>
#include <set>
#include <utility>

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

TEST_CASE("Line iterator basic functionality") {
    SUBCASE("Horizontal line") {
        std::vector<point2i> pixels;
        for (auto p : line_pixels(point2i{0, 0}, point2i{5, 0})) {
            pixels.push_back(p.pos);
        }
        
        REQUIRE(pixels.size() == 6);
        CHECK(pixels[0] == point2i{0, 0});
        CHECK(pixels[5] == point2i{5, 0});
        
        // Check all pixels are on the line
        for (const auto& p : pixels) {
            CHECK(p.y == 0);
        }
    }
    
    SUBCASE("Vertical line") {
        std::vector<point2i> pixels;
        for (auto p : line_pixels(point2i{0, 0}, point2i{0, 5})) {
            pixels.push_back(p.pos);
        }
        
        REQUIRE(pixels.size() == 6);
        CHECK(pixels[0] == point2i{0, 0});
        CHECK(pixels[5] == point2i{0, 5});
        
        for (const auto& p : pixels) {
            CHECK(p.x == 0);
        }
    }
    
    SUBCASE("Diagonal line") {
        std::vector<point2i> pixels;
        for (auto p : line_pixels(point2i{0, 0}, point2i{5, 5})) {
            pixels.push_back(p.pos);
        }
        
        REQUIRE(pixels.size() == 6);
        CHECK(pixels[0] == point2i{0, 0});
        CHECK(pixels[5] == point2i{5, 5});
        
        // Perfect diagonal - x should equal y
        for (const auto& p : pixels) {
            CHECK(p.x == p.y);
        }
    }
    
    SUBCASE("Line in reverse direction") {
        std::vector<point2i> forward, reverse;
        
        for (auto p : line_pixels(point2i{0, 0}, point2i{5, 3})) {
            forward.push_back(p.pos);
        }
        
        for (auto p : line_pixels(point2i{5, 3}, point2i{0, 0})) {
            reverse.push_back(p.pos);
        }
        
        // Should visit same pixels
        CHECK(forward.size() == reverse.size());
        
        // Convert to sets for comparison
        std::unordered_set<point2i> forward_set(forward.begin(), forward.end());
        std::unordered_set<point2i> reverse_set(reverse.begin(), reverse.end());
        CHECK(forward_set == reverse_set);
    }
    
    SUBCASE("Single pixel line") {
        std::vector<point2i> pixels;
        for (auto p : line_pixels(point2i{5, 5}, point2i{5, 5})) {
            pixels.push_back(p.pos);
        }
        
        REQUIRE(pixels.size() == 1);
        CHECK(pixels[0] == point2i{5, 5});
    }
    
    SUBCASE("Floating point endpoints") {
        auto line = make_line_iterator(point2{0.3f, 0.7f}, point2{5.8f, 3.2f});
        
        int count = 0;
        for (; line != line_iterator<float>::end(); ++line) {
            count++;
            auto p = (*line).pos;
            // Check pixel is within reasonable bounds
            CHECK(p.x >= 0);
            CHECK(p.x <= 6);
            CHECK(p.y >= 0);
            CHECK(p.y <= 4);
        }
        
        CHECK(count > 0);
    }
}

TEST_CASE("Antialiased line iterator") {
    SUBCASE("Wu's algorithm coverage") {
        auto line = make_aa_line_iterator(point2{0.0f, 0.0f}, point2{10.0f, 5.0f});
        
        std::vector<aa_pixel<float>> pixels;
        for (; line != aa_line_iterator<float>::end(); ++line) {
            pixels.push_back(*line);
        }
        
        CHECK(!pixels.empty());
        
        // Check coverage values are in valid range
        for (const auto& p : pixels) {
            CHECK(p.coverage >= 0.0f);
            CHECK(p.coverage <= 1.0f);
        }
        
        // For non-axis-aligned lines, should have pixels with partial coverage
        bool has_partial_coverage = false;
        for (const auto& p : pixels) {
            if (p.coverage > 0.0f && p.coverage < 1.0f) {
                has_partial_coverage = true;
                break;
            }
        }
        CHECK(has_partial_coverage);
    }
    
    SUBCASE("Gupta-Sproull algorithm") {
        auto line = make_gupta_sproull_line_iterator(point2{0.0f, 0.0f}, point2{10.0f, 5.0f});
        
        int count = 0;
        for (; line != gupta_sproull_line_iterator<float>::end(); ++line) {
            auto p = *line;
            CHECK(p.coverage >= 0.0f);
            CHECK(p.coverage <= 1.0f);
            CHECK(p.distance >= 0.0f);
            count++;
        }
        
        CHECK(count > 0);
    }
}

TEST_CASE("Thick line iterator") {
    SUBCASE("Basic thick line") {
        std::unordered_set<point2i> pixels;
        
        auto line = make_thick_line_iterator(point2{0.0f, 0.0f}, point2{10.0f, 0.0f}, 3.0f);
        for (; line != thick_line_iterator<float>::end(); ++line) {
            pixels.insert((*line).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Should have multiple rows for thickness
        int min_y = 1000, max_y = -1000;
        for (const auto& p : pixels) {
            min_y = std::min(min_y, p.y);
            max_y = std::max(max_y, p.y);
        }
        CHECK(min_y == -1); // thickness 3 about y = 0: rows -1 to 1
        CHECK(max_y == 1);
    }
    
    SUBCASE("Antialiased thick line") {
        auto line = make_aa_thick_line_iterator(point2{0.0f, 0.0f}, point2{10.0f, 5.0f}, 4.0f);
        
        std::vector<aa_pixel<float>> pixels;
        for (; line != aa_thick_line_iterator<float>::end(); ++line) {
            pixels.push_back(*line);
        }
        
        CHECK(!pixels.empty());
        
        // Should have pixels with varying coverage at edges
        bool has_edge_pixels = false;
        for (const auto& p : pixels) {
            if (p.coverage > 0.0f && p.coverage < 1.0f) {
                has_edge_pixels = true;
                break;
            }
        }
        CHECK(has_edge_pixels);
    }
    
    SUBCASE("Thick line spans") {
        auto spans = make_thick_line_spans(point2{0.0f, 0.0f}, point2{10.0f, 0.0f}, 5.0f);
        
        std::vector<span> span_list;
        for (; spans != thick_line_span_iterator<float>::end(); ++spans) {
            span_list.push_back(*spans);
        }
        
        CHECK(!span_list.empty());
        
        // Each span should be non-empty
        for (const auto& s : span_list) {
            CHECK(s.x_end >= s.x_start);
        }
    }
}

namespace {
    std::set<std::pair<int, int>> thick_pixels(point2f a, point2f b, float thickness) {
        std::set<std::pair<int, int>> out;
        for (auto line = make_thick_line_iterator(a, b, thickness); line != thick_line_iterator<float>::end(); ++line) {
            CHECK(out.insert({(*line).pos.x, (*line).pos.y}).second); // each pixel once
        }
        return out;
    }

    std::set<std::pair<int, int>> thick_span_pixels(point2f a, point2f b, float thickness) {
        std::set<std::pair<int, int>> out;
        int last_y = std::numeric_limits<int>::min();
        for (auto spans = make_thick_line_spans(a, b, thickness); spans != thick_line_span_iterator<float>::end();
             ++spans) {
            const span s = *spans;
            CHECK(s.y > last_y); // one span per row, from the top
            last_y = s.y;
            CHECK(s.x_start <= s.x_end);
            for (int x = s.x_start; x <= s.x_end; ++x) {
                out.insert({x, s.y});
            }
        }
        return out;
    }

    std::set<int> rows_at(const std::set<std::pair<int, int>>& pixels, int x) {
        std::set<int> rows;
        for (const auto& [px, py] : pixels) {
            if (px == x) {
                rows.insert(py);
            }
        }
        return rows;
    }
}

TEST_CASE("A thick line covers exactly its thickness") {
    SUBCASE("across a horizontal line: t rows, the extra one of an even t above") {
        CHECK(rows_at(thick_pixels({0, 4}, {10, 4}, 1.0f), 5) == std::set<int>{4});
        CHECK(rows_at(thick_pixels({0, 4}, {10, 4}, 2.0f), 5) == std::set<int>{3, 4});
        CHECK(rows_at(thick_pixels({0, 4}, {10, 4}, 3.0f), 5) == std::set<int>{3, 4, 5});
        CHECK(rows_at(thick_pixels({0, 4}, {10, 4}, 4.0f), 5) == std::set<int>{2, 3, 4, 5});
        CHECK(rows_at(thick_pixels({0, 4}, {10, 4}, 5.0f), 5) == std::set<int>{2, 3, 4, 5, 6});
        CHECK(rows_at(thick_pixels({10, 4}, {0, 4}, 2.0f), 5) == std::set<int>{3, 4}); // either way along
    }

    SUBCASE("across a vertical line: t columns, the extra one of an even t on the left") {
        const auto pixels = thick_pixels({4, 0}, {4, 10}, 2.0f);
        std::set<int> columns;
        for (const auto& [x, y] : pixels) {
            if (y == 5) {
                columns.insert(x);
            }
        }
        CHECK(columns == std::set<int>{3, 4});
    }

    SUBCASE("a fractional thickness covers the centres within half of it") {
        CHECK(rows_at(thick_pixels({0, 4}, {10, 4}, 2.5f), 5) == std::set<int>{3, 4, 5});
        CHECK(rows_at(thick_pixels({0, 4.5f}, {10, 4.5f}, 2.0f), 5) == std::set<int>{4, 5});
    }

    SUBCASE("under 1 is taken as 1") {
        CHECK(thick_pixels({0, 4}, {10, 4}, 0.25f) == thick_pixels({0, 4}, {10, 4}, 1.0f));
    }

    SUBCASE("a diagonal of thickness 1 is the one-pixel diagonal") {
        std::set<std::pair<int, int>> diagonal;
        for (int k = 0; k <= 8; ++k) {
            diagonal.insert({k, k});
        }
        CHECK(thick_pixels({0, 0}, {8, 8}, 1.0f) == diagonal);
    }

    SUBCASE("the ends are round") {
        // Thickness 3 from (2, 4): (1, 3) is 1.41 from the end, inside; (0, 4) is 2 away, outside.
        const auto pixels = thick_pixels({2, 4}, {10, 4}, 3.0f);
        CHECK(pixels.count({1, 3}) == 1);
        CHECK(pixels.count({1, 4}) == 1);
        CHECK(pixels.count({0, 4}) == 0);
        CHECK(pixels.count({11, 5}) == 1);
        CHECK(pixels.count({12, 4}) == 0);
    }

    SUBCASE("a point is a disc") {
        const auto pixels = thick_pixels({5, 5}, {5, 5}, 3.0f);
        CHECK(pixels.size() == 9); // every centre within 1.5: the 3x3 square, its corners 1.41 away
        CHECK(pixels.count({4, 4}) == 1);
        CHECK(pixels.count({6, 6}) == 1);
    }

    SUBCASE("the spans cover the same pixels, row by row") {
        const std::pair<point2f, point2f> lines[] = {
            {{0, 4}, {10, 4}}, {{4, 0}, {4, 10}}, {{0, 0}, {8, 8}}, {{1.3f, 2.7f}, {17.9f, 9.2f}},
            {{20, 3}, {2, 15}}, {{5, 5}, {5, 5}}, {{0, 0}, {3, 40}},
        };
        for (const auto& [a, b] : lines) {
            for (const float t : {1.0f, 2.0f, 3.0f, 4.5f, 7.0f}) {
                CAPTURE(a.x);
                CAPTURE(a.y);
                CAPTURE(b.x);
                CAPTURE(b.y);
                CAPTURE(t);
                CHECK(thick_span_pixels(a, b, t) == thick_pixels(a, b, t));
            }
        }
    }
}

TEST_CASE("Line iterator edge cases") {
    SUBCASE("Very steep line") {
        std::vector<point2i> pixels;
        for (auto p : line_pixels(point2i{0, 0}, point2i{1, 100})) {
            pixels.push_back(p.pos);
        }
        
        REQUIRE(pixels.size() == 101);
        CHECK(pixels.front() == point2i{0, 0});
        CHECK(pixels.back() == point2i{1, 100});
    }
    
    SUBCASE("Negative coordinates") {
        std::vector<point2i> pixels;
        for (auto p : line_pixels(point2i{-5, -3}, point2i{2, 1})) {
            pixels.push_back(p.pos);
        }
        
        CHECK(!pixels.empty());
        CHECK(pixels.front() == point2i{-5, -3});
        CHECK(pixels.back() == point2i{2, 1});
    }
    
    SUBCASE("Integer specialization") {
        // Test that integer specialization produces same results
        std::vector<point2i> int_pixels, float_pixels;
        
        for (auto p : line_pixels(point2i{0, 0}, point2i{10, 7})) {
            int_pixels.push_back(p.pos);
        }
        
        auto float_line = make_line_iterator(point2{0.0f, 0.0f}, point2{10.0f, 7.0f});
        for (; float_line != line_iterator<float>::end(); ++float_line) {
            float_pixels.push_back((*float_line).pos);
        }
        
        CHECK(int_pixels == float_pixels);
    }
}
TEST_CASE("rectangle::clip_line keeps the part of a segment inside the rectangle, its edges included") {
    const rectangle<int> box{{0, 0}, {10, 10}};

    SUBCASE("A segment inside stays as it is") {
        point2i a{1, 2}, b{9, 8};
        CHECK(box.clip_line(a, b));
        CHECK(a == point2i{1, 2});
        CHECK(b == point2i{9, 8});
    }

    SUBCASE("A segment outside is refused and left as it was") {
        point2i a{-5, -1}, b{-1, -5};      // beside the corner, not through it
        CHECK_FALSE(box.clip_line(a, b));
        CHECK(a == point2i{-5, -1});
        CHECK(b == point2i{-1, -5});
        point2i c{11, 0}, d{11, 10};       // parallel to an edge, past it
        CHECK_FALSE(box.clip_line(c, d));
        point2i lone_start{-3, 4}, lone_end{-3, 4};     // a point outside
        CHECK_FALSE(box.clip_line(lone_start, lone_end));
    }

    SUBCASE("A segment across the rectangle ends on its edges, each end in its order") {
        point2i a{-10, 5}, b{20, 5};
        CHECK(box.clip_line(a, b));
        CHECK(a == point2i{0, 5});
        CHECK(b == point2i{10, 5});
        point2i c{5, 20}, d{5, -20};
        CHECK(box.clip_line(c, d));
        CHECK(c == point2i{5, 10});
        CHECK(d == point2i{5, 0});
    }

    SUBCASE("A segment on an edge, or touching a corner, is inside") {
        point2i a{0, -5}, b{0, 15};
        CHECK(box.clip_line(a, b));
        CHECK(a == point2i{0, 0});
        CHECK(b == point2i{0, 10});
        point2i c{-5, 5}, d{5, -5};        // through the corner (0, 0) only
        CHECK(box.clip_line(c, d));
        CHECK(c == point2i{0, 0});
        CHECK(d == point2i{0, 0});
    }

    SUBCASE("Integer ends are rounded to the nearest point, which stays inside") {
        point2i a{-3, 0}, b{7, 3};          // crosses x = 0 at y = 0.9
        CHECK(box.clip_line(a, b));
        CHECK(a == point2i{0, 1});
        CHECK(b == point2i{7, 3});
        for (int x = -20; x <= 30; ++x) {
            for (int y = -20; y <= 30; y += 7) {
                point2i p{x, y}, q{10 - x, 13 - y};
                if (box.clip_line(p, q)) {
                    CHECK(box.contains(p));
                    CHECK(box.contains(q));
                }
            }
        }
    }

    SUBCASE("Floating-point ends land on the edges they cross") {
        const rectangle<float> unit{{0.0f, 0.0f}, {1.0f, 1.0f}};
        point2f a{-1.0f, -1.0f}, b{2.0f, 2.0f};
        CHECK(unit.clip_line(a, b));
        CHECK(a.x == doctest::Approx(0.0f));
        CHECK(a.y == doctest::Approx(0.0f));
        CHECK(b.x == doctest::Approx(1.0f));
        CHECK(b.y == doctest::Approx(1.0f));
        CHECK(unit.contains(a));
        CHECK(unit.contains(b));
    }

    SUBCASE("Double ends stay inside where the arithmetic falls an ulp short of the edge") {
        const rectangle<double> box2{{0.1, 0.3}, {1.7, 2.9}};
        point2<double> a{-0.24940383372209318, 1.7203129831379176};
        point2<double> b{1.7062208754981443, 1.8582210639415209};
        CHECK(box2.clip_line(a, b));
        CHECK(a.x == 0.1);                  // p1 + t (p2 - p1) is 0.099999999999999978 here
        CHECK(box2.contains(a));
        CHECK(box2.contains(b));
    }

    SUBCASE("A rectangle of no points takes nothing") {
        const rectangle<int> none{{5, 5}, {4, 4}};
        point2i a{0, 0}, b{10, 10};
        CHECK_FALSE(none.clip_line(a, b));
    }
}

TEST_CASE("The clipped line iterator walks the line between the clipped ends") {
    const rectangle<int> box{{0, 0}, {10, 10}};
    const auto walk = [](auto it) {
        std::vector<point2i> pixels;
        for (; it != dda_sentinel{}; ++it) {
            pixels.push_back((*it).pos);
        }
        return pixels;
    };

    SUBCASE("Integer ends") {
        const auto clipped = walk(line_iterator<int>(point2i{-10, 5}, point2i{20, 5}, box));
        REQUIRE(clipped.size() == 11);
        CHECK(clipped.front() == point2i{0, 5});
        CHECK(clipped.back() == point2i{10, 5});
        for (const auto& p : clipped) {
            CHECK(box.contains(p));
        }
        CHECK(walk(line_iterator<int>(point2i{1, 2}, point2i{9, 8}, box)) ==
              walk(line_iterator<int>(point2i{1, 2}, point2i{9, 8})));
    }

    SUBCASE("No part inside, no pixels") {
        CHECK(walk(line_iterator<int>(point2i{-5, -1}, point2i{-1, -5}, box)).empty());
    }

    SUBCASE("Floating-point ends") {
        const rectangle<float> screen{{0.0f, 0.0f}, {10.0f, 10.0f}};
        const auto clipped = walk(line_iterator<float>(point2f{-10.0f, 5.0f}, point2f{20.0f, 5.0f}, screen));
        REQUIRE(clipped.size() == 11);
        CHECK(clipped.front() == point2i{0, 5});
        CHECK(clipped.back() == point2i{10, 5});
        CHECK(walk(line_iterator<float>(point2f{-5.0f, -1.0f}, point2f{-1.0f, -5.0f}, screen)).empty());
    }
}
