#include <doctest/doctest.h>
#include <euler/dda/arc_iterator.hh>
#include <euler/dda/circle_iterator.hh>
#include <euler/dda/ellipse_iterator.hh>
#include <euler/dda/arc_range.hh>
#include "conic_test_support.hh"
#include <euler/angles/angle.hh>
#include <euler/coordinates/point2.hh>
#include <euler/core/compiler.hh>
#include <vector>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

using namespace euler;
using namespace euler::dda;

TEST_CASE("Arc iterators") {
    SUBCASE("Basic circle arc") {
        point2f center{50, 50};
        float radius = 20;
        
        // Quarter circle arc from 0 to 90 degrees
        auto arc = make_arc_iterator(center, radius, degree<float>(0), degree<float>(90));
        
        std::vector<point2i> pixels;
        for (; arc != decltype(arc)::end(); ++arc) {
            pixels.push_back((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Check that all pixels are in the first quadrant relative to center
        for (const auto& p : pixels) {
            CHECK(p.x >= static_cast<int>(center.x));
            CHECK(p.y >= static_cast<int>(center.y));
        }
    }
    
    SUBCASE("Filled circle arc") {
        point2f center{50, 50};
        float radius = 10;
        
        // Half circle from 0 to 180 degrees
        auto filled = make_filled_arc_iterator(center, radius, degree<float>(0), degree<float>(180));
        
        std::vector<span> spans;
        for (; filled != decltype(filled)::end(); ++filled) {
            spans.push_back(*filled);
        }
        
        CHECK(!spans.empty());
        
        // For a 0-180 degree arc (right semicircle), all spans should exist
        // Just check that we have spans
        CHECK(spans.size() > 0);
    }
    
    SUBCASE("Antialiased circle arc") {
        point2f center{50.5f, 50.5f};
        float radius = 15.0f;
        
        auto aa_arc = make_aa_arc_iterator(center, radius, degree<float>(45), degree<float>(135));
        
        std::vector<aa_pixel<float>> aa_pixels;
        for (; aa_arc != decltype(aa_arc)::end(); ++aa_arc) {
            aa_pixels.push_back(*aa_arc);
        }
        
        CHECK(!aa_pixels.empty());
        
        // Check coverage values
        for (const auto& p : aa_pixels) {
            CHECK(p.coverage >= 0.0f);
            CHECK(p.coverage <= 1.0f);
        }
    }
    
    SUBCASE("Ellipse arc") {
        point2f center{50, 50};
        float a = 30;
        float b = 20;
        
        auto arc = make_ellipse_arc_iterator(center, a, b, degree<float>(0), degree<float>(90));
        
        std::vector<point2i> pixels;
        for (; arc != decltype(arc)::end(); ++arc) {
            pixels.push_back((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Check that all pixels are in the first quadrant
        for (const auto& p : pixels) {
            CHECK(p.x >= static_cast<int>(center.x));
            CHECK(p.y >= static_cast<int>(center.y));
        }
    }
    
    SUBCASE("Arc crossing 0 degrees") {
        point2f center{50, 50};
        float radius = 20;
        
        // Arc from 270 to 90 degrees (crosses 0)
        auto arc = make_arc_iterator(center, radius, degree<float>(270), degree<float>(90));
        
        std::vector<point2i> pixels;
        for (; arc != decltype(arc)::end(); ++arc) {
            pixels.push_back((*arc).pos);
        }
        
        CHECK(!pixels.empty());
        
        // Should have pixels in quadrants 1 and 4 (right side)
        bool has_q1 = false, has_q4 = false;
        for (const auto& p : pixels) {
            if (static_cast<float>(p.x) >= center.x && static_cast<float>(p.y) >= center.y) has_q1 = true;
            if (static_cast<float>(p.x) >= center.x && static_cast<float>(p.y) < center.y) has_q4 = true;
        }
        CHECK(has_q1);
        CHECK(has_q4);
    }
    
    EULER_DISABLE_WARNING_PUSH
    EULER_DISABLE_WARNING_STRICT_OVERFLOW
    SUBCASE("Filled arc vertical line bug") {
        // Test case that was causing vertical line on y axis
        point2f center{50, 50};
        float radius = 20;
        
        // Test a 90-degree arc from 0 to 90 degrees
        auto filled = make_filled_arc_iterator(center, radius, degree<float>(0), degree<float>(90));
        
        std::vector<span> spans;
        for (; filled != decltype(filled)::end(); ++filled) {
            spans.push_back(*filled);
        }
        
        CHECK(!spans.empty());
        
        // Check that no span starts at x=0 (which would be the vertical line bug)
        bool has_vertical_line_bug = false;
        for (const auto& s : spans) {
            if (s.x_start == 0 || s.x_end == 0) {
                // Only flag as bug if the span is far from the actual arc
                float dy = static_cast<float>(s.y) - center.y;
                float expected_x_at_y = center.x + std::sqrt(radius * radius - dy * dy);
                if (std::abs(expected_x_at_y) > radius * 0.5f) {
                    has_vertical_line_bug = true;
                    break;
                }
            }
        }
        CHECK(!has_vertical_line_bug);
        
        // Also check that all spans are within expected bounds
        for (const auto& s : spans) {
            // For a 0-90 degree arc, all x values should be >= center.x
            CHECK(s.x_start >= static_cast<int>(center.x));
            CHECK(s.x_end >= static_cast<int>(center.x));
            // And all y values should be >= center.y
            CHECK(s.y >= static_cast<int>(center.y));
        }
    }
    
    SUBCASE("Filled ellipse arc vertical line bug") {
        // Test the same for ellipse arcs
        point2f center{50, 50};
        float a = 30;
        float b = 20;
        
        auto filled = make_filled_ellipse_arc_iterator(center, a, b, degree<float>(0), degree<float>(90));
        
        std::vector<span> spans;
        for (; filled != decltype(filled)::end(); ++filled) {
            spans.push_back(*filled);
        }
        
        CHECK(!spans.empty());
        
        // Check for vertical line bug
        bool has_vertical_line_bug = false;
        for (const auto& s : spans) {
            if (s.x_start == 0 || s.x_end == 0) {
                // Check if this is a legitimate part of the ellipse
                float dy = (static_cast<float>(s.y) - center.y) / b;
                if (std::abs(dy) <= 1.0f) {
                    float expected_x_offset = a * std::sqrt(1 - dy * dy);
                    float expected_x = center.x + expected_x_offset;
                    if (expected_x > a * 0.5f) {
                        has_vertical_line_bug = true;
                        break;
                    }
                }
            }
        }
        CHECK(!has_vertical_line_bug);
        
        // Check bounds for 0-90 degree arc
        for (const auto& s : spans) {
            CHECK(s.x_start >= static_cast<int>(center.x));
            CHECK(s.x_end >= static_cast<int>(center.x));
            CHECK(s.y >= static_cast<int>(center.y));
        }
    }
    EULER_DISABLE_WARNING_POP
}

TEST_CASE("Arc ranges") {
    SUBCASE("Bounds are normalised") {
        const arc_range<double> range(radian<double>(-1), radian<double>(7));
        CHECK(range.start_angle() == doctest::Approx(constants<double>::two_pi - 1));
        CHECK(range.end_angle() == doctest::Approx(7 - constants<double>::two_pi));
        CHECK(range.is_full());
        
        const arc_range<double> from_degrees(degree<double>(-90), degree<double>(90));
        CHECK(from_degrees.start_angle() == doctest::Approx(3 * constants<double>::half_pi));
        CHECK(from_degrees.end_angle() == doctest::Approx(constants<double>::half_pi));
        CHECK_FALSE(from_degrees.is_full());
        CHECK(from_degrees.contains(0));
        CHECK(from_degrees.contains(constants<double>::two_pi));
        CHECK_FALSE(from_degrees.contains(constants<double>::pi));
        
        // A start just below a full turn is normalised into [0, 2π)
        const arc_range<double> near_turn(-1e-18, 1.0);
        CHECK(near_turn.start_angle() >= 0);
        CHECK(near_turn.start_angle() < constants<double>::two_pi);
        
        // Double angles turn by the double 2π, which is below the float one
        const arc_range<double> past_turn(6.2831854, 7.0);
        CHECK(past_turn.start_angle() < constants<double>::two_pi);
        CHECK(past_turn.start_angle() == doctest::Approx(6.2831854 - constants<double>::two_pi).epsilon(1e-12));
        
        // Huge angles are reduced at once
        const arc_range<float> huge(1e30f, 1e30f);
        CHECK(huge.start_angle() >= 0);
        CHECK(huge.start_angle() < constants<float>::two_pi);
    }
    
    SUBCASE("A full turn or more covers every angle") {
        for (const auto& [start, end] : {std::pair{0.0, constants<double>::two_pi},
                                         std::pair{1.0, 1 + constants<double>::two_pi},
                                         std::pair{-3.0, 10.0}, std::pair{5.0, 5 + 3 * constants<double>::two_pi}}) {
            CAPTURE(start);
            CAPTURE(end);
            const arc_range<double> range(start, end);
            CHECK(range.is_full());
            for (double angle = 0; angle <= constants<double>::two_pi; angle += 0.01) {
                CHECK(range.contains(angle));
            }
        }
        CHECK(arc_range<double>().is_full());
        CHECK(arc_range<float>(degree<float>(3), degree<float>(363)).is_full());
        CHECK(arc_range<float>(degree<float>(-720), degree<float>(-360)).is_full());
        
        // Short of a full turn, or backwards, it is not full
        CHECK_FALSE(arc_range<double>(1.0, 1 + constants<double>::two_pi - 1e-6).is_full());
        CHECK_FALSE(arc_range<double>(1.0, 1.0).is_full());
        CHECK_FALSE(arc_range<double>(1 + constants<double>::two_pi, 1.0).is_full());
        CHECK_FALSE(arc_range<float>(degree<float>(0), degree<float>(359)).is_full());
    }
    
    SUBCASE("Bounds are included and a reversed range wraps through 0") {
        const arc_range<double> range(radian<double>(1), radian<double>(2));
        CHECK(range.contains(1));
        CHECK(range.contains(2));
        CHECK(range.contains(1.5));
        CHECK_FALSE(range.contains(0.999));
        CHECK_FALSE(range.contains(2.001));
        
        const arc_range<double> wrapped(radian<double>(5), radian<double>(1));
        CHECK(wrapped.contains(5.5));
        CHECK(wrapped.contains(0.5));
        CHECK(wrapped.contains(0));
        CHECK_FALSE(wrapped.contains(3));
    }
}

namespace {

std::vector<span> sorted_spans(std::vector<span> spans) {
    std::sort(spans.begin(), spans.end(), [](const span& l, const span& r) { return l.y < r.y; });
    return spans;
}

bool spans_equal(const std::vector<span>& lhs, const std::vector<span>& rhs) {
    return conic_test::same_spans(lhs, rhs) && lhs.size() == rhs.size();
}

} // namespace

TEST_CASE("Filled arcs") {
    SUBCASE("A full turn is the filled circle") {
        for (int radius = 0; radius <= 30; ++radius) {
            CAPTURE(radius);
            const auto r = static_cast<float>(radius);
            const auto disc = conic_test::spans_of(make_filled_circle_iterator(point2f{3, -2}, r));
            CHECK(spans_equal(conic_test::spans_of(make_filled_arc_iterator(
                      point2f{3, -2}, r, radian<float>(0), radian<float>(constants<float>::two_pi))), disc));
            CHECK(spans_equal(conic_test::spans_of(make_filled_arc_iterator(
                      point2f{3, -2}, r, radian<float>(1), radian<float>(1 + constants<float>::two_pi))), disc));
            CHECK(spans_equal(conic_test::spans_of(make_filled_arc_iterator(
                      point2f{3, -2}, r, degree<float>(0), degree<float>(360))), disc));
        }
    }
    
    SUBCASE("A full turn is the filled ellipse") {
        for (const auto& [a, b] : {std::pair{5, 3}, std::pair{1, 7}, std::pair{20, 2}, std::pair{9, 9}}) {
            CAPTURE(a);
            CAPTURE(b);
            const auto fa = static_cast<float>(a);
            const auto fb = static_cast<float>(b);
            const auto filled = conic_test::spans_of(make_filled_ellipse_iterator(point2f{0, 0}, fa, fb));
            CHECK(spans_equal(conic_test::spans_of(make_filled_ellipse_arc_iterator(
                      point2f{0, 0}, fa, fb, degree<float>(0), degree<float>(360))), filled));
            CHECK(spans_equal(conic_test::spans_of(make_filled_ellipse_arc_iterator(
                      point2f{0, 0}, fa, fb, radian<float>(1), radian<float>(1 + constants<float>::two_pi))), filled));
        }
    }
    
    SUBCASE("The upper half is the filled circle's rows below the centre") {
        // Angles grow from +x towards +y, so 0..180 degrees is the half with dy >= 0
        for (int radius = 0; radius <= 30; ++radius) {
            CAPTURE(radius);
            const auto r = static_cast<float>(radius);
            std::vector<span> lower;
            for (const auto& s : conic_test::spans_of(make_filled_circle_iterator(point2f{0, 0}, r))) {
                if (s.y >= 0) {
                    lower.push_back(s);
                }
            }
            const auto half = conic_test::spans_of(
                make_filled_arc_iterator(point2f{0, 0}, r, degree<float>(0), degree<float>(180)));
            CHECK(spans_equal(sorted_spans(half), lower));
        }
    }
    
    SUBCASE("A row of only x = -1 is drawn") {
        const std::vector<span> rows = {{-1, -1, -1}, {0, -2, 0}, {1, -1, -1}};
        CHECK(spans_equal(conic_test::spans_of(make_filled_arc_iterator(
                  point2f{-1, 0}, 1.0f, degree<float>(0), degree<float>(360))), rows));
        const std::vector<span> upper = {{0, -2, 0}, {1, -1, -1}};
        CHECK(spans_equal(sorted_spans(conic_test::spans_of(make_filled_arc_iterator(
                  point2f{-1, 0}, 1.0f, degree<float>(0), degree<float>(180)))), upper));
        CHECK(spans_equal(conic_test::spans_of(make_filled_ellipse_arc_iterator(
                  point2f{-1, 0}, 1.0f, 1.0f, degree<float>(0), degree<float>(360))), rows));
    }
    
    SUBCASE("Degenerate shapes") {
        CHECK(conic_test::spans_of(make_filled_arc_iterator(point2f{0, 0}, -2.0f, degree<float>(0),
                                                            degree<float>(90))).empty());
        CHECK(conic_test::spans_of(make_filled_ellipse_arc_iterator(point2f{0, 0}, -4.0f, 2.0f, degree<float>(0),
                                                                    degree<float>(360))).empty());
        // A flat ellipse has no parametric angles: only its full turn, the whole segment, is drawn
        CHECK(spans_equal(conic_test::spans_of(make_filled_ellipse_arc_iterator(
                  point2f{0, 0}, 4.0f, 0.0f, degree<float>(0), degree<float>(360))), {{0, -4, 4}}));
        CHECK(spans_equal(conic_test::spans_of(make_filled_ellipse_arc_iterator(
                  point2f{0, 0}, 0.0f, 2.0f, degree<float>(0), degree<float>(360))),
                          {{-2, 0, 0}, {-1, 0, 0}, {0, 0, 0}, {1, 0, 0}, {2, 0, 0}}));
        CHECK(conic_test::spans_of(make_filled_ellipse_arc_iterator(point2f{0, 0}, 4.0f, 0.0f, degree<float>(0),
                                                                    degree<float>(90))).empty());
    }
}

TEST_CASE("Antialiased circle arcs") {
    SUBCASE("Each pixel once, near the circle") {
        for (const float radius : {0.5f, 1.0f, 3.0f, 7.5f, 10.0f, 25.0f}) {
            CAPTURE(radius);
            std::set<std::pair<float, float>> positions;
            size_t count = 0;
            for (auto it = make_aa_circle_iterator(point2f{0, 0}, radius); it != dda_sentinel{}; ++it) {
                const auto p = *it;
                positions.insert({p.pos.x, p.pos.y});
                ++count;
                const float distance = std::sqrt(p.pos.x * p.pos.x + p.pos.y * p.pos.y);
                CHECK(distance >= radius - 1.5f);
                CHECK(distance <= radius + 1.5f);
                CHECK(p.coverage >= 0.0f);
                CHECK(p.coverage <= 1.0f);
            }
            CHECK(count > 0);
            CHECK(positions.size() == count);
            for (const auto& [x, y] : positions) {
                CHECK(positions.count({-x, y}) == 1);
                CHECK(positions.count({x, -y}) == 1);
                CHECK(positions.count({y, x}) == 1);
            }
        }
    }
    
    SUBCASE("An arc is the circle's pixels at its angles") {
        std::vector<std::pair<float, float>> whole;
        for (auto it = make_aa_circle_iterator(point2f{0, 0}, 12.0f); it != dda_sentinel{}; ++it) {
            whole.emplace_back((*it).pos.x, (*it).pos.y);
        }
        for (const auto& [start, end] : {std::pair{100.0f, 170.0f}, std::pair{300.0f, 30.0f},
                                        std::pair{0.0f, 360.0f}, std::pair{45.0f, 405.0f}}) {
            CAPTURE(start);
            CAPTURE(end);
            const arc_range<float> range{degree<float>(start), degree<float>(end)};
            std::vector<std::pair<float, float>> expected;
            for (const auto& [x, y] : whole) {
                float angle = std::atan2(y, x);
                if (angle < 0) {
                    angle += constants<float>::two_pi;
                }
                if (range.contains(angle)) {
                    expected.emplace_back(x, y);
                }
            }
            std::vector<std::pair<float, float>> arc;
            for (auto it = make_aa_arc_iterator(point2f{0, 0}, 12.0f, degree<float>(start), degree<float>(end));
                 it != dda_sentinel{}; ++it) {
                arc.emplace_back((*it).pos.x, (*it).pos.y);
            }
            CHECK(arc == expected);
        }
    }
}

TEST_CASE("Antialiased ellipse arcs sweep once") {
    auto count_pixels = [](float a, float b, auto start, auto end) {
        size_t count = 0;
        for (auto it = make_aa_ellipse_arc_iterator(point2f{0, 0}, a, b, start, end); it != dda_sentinel{}; ++it) {
            const auto p = *it;
            CHECK(p.coverage >= 0.0f);
            CHECK(p.coverage <= 1.0f);
            ++count;
        }
        return count;
    };
    // At most four pixels per step of 1 / max(a, b)
    const size_t quarter = count_pixels(30.0f, 20.0f, degree<float>(0), degree<float>(90));
    CHECK(quarter > 0);
    CHECK(static_cast<float>(quarter) <= 4 * (constants<float>::half_pi * 30 + 1));
    
    const size_t full = count_pixels(30.0f, 20.0f, degree<float>(0), degree<float>(360));
    CHECK(full > 3 * quarter);
    CHECK(static_cast<float>(full) <= 4 * (constants<float>::two_pi * 30 + 1));
    const size_t turn = count_pixels(30.0f, 20.0f, radian<float>(2), radian<float>(2 + constants<float>::two_pi));
    CHECK(turn * 10 >= full * 9);
    CHECK(turn * 9 <= full * 10);
    
    // A wrapping arc and a large ellipse end too
    const size_t wrapped = count_pixels(30.0f, 20.0f, degree<float>(350), degree<float>(10));
    CHECK(wrapped > 0);
    CHECK(static_cast<float>(wrapped) <= 4 * (constants<float>::pi / 9 * 30 + 1));
    const size_t large = count_pixels(20000.0f, 5000.0f, degree<float>(10), degree<float>(20));
    CHECK(static_cast<float>(large) <= 4 * (constants<float>::pi / 18 * 20000 + 1));
    CHECK(count_pixels(0.0f, 0.0f, degree<float>(0), degree<float>(90)) == 0);
}
