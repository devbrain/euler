#include <doctest/doctest.h>
#include <euler/geometry/flatten.hh>
#include <euler/angles/degree.hh>
#include <euler/angles/radian.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <functional>
#include <numbers>
#include <vector>

using namespace euler;
using namespace euler::geometry;

namespace {

struct pt {
    double x;
    double y;
};

pt to_pt(point2f p) {
    return {static_cast<double>(p.x), static_cast<double>(p.y)};
}

// The squared distance from p to the segment a b.
double segment_distance2(pt p, pt a, pt b) {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double len2 = dx * dx + dy * dy;
    double t = len2 > 0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2 : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    const double ex = p.x - (a.x + t * dx);
    const double ey = p.y - (a.y + t * dy);
    return ex * ex + ey * ey;
}

// The squared distance from p to the nearest segment of `line`, closed or not.
double line_distance2(pt p, const std::vector<pt>& line, bool closed_line) {
    if (line.size() == 1) {
        return segment_distance2(p, line[0], line[0]);
    }
    double best = 1e300;
    for (std::size_t k = 0; k + 1 < line.size(); ++k) {
        best = std::min(best, segment_distance2(p, line[k], line[k + 1]));
    }
    if (closed_line && line.size() > 1) {
        best = std::min(best, segment_distance2(p, line.back(), line.front()));
    }
    return best;
}

// How far the polyline and the curve stray from each other, the curve sampled at `samples` + 1
// points: the furthest a curve point lies from the polyline, or a point along one of its segments
// from the sampled curve.
double deviation(const std::vector<point2f>& polyline, bool closed_line, int samples,
                 const std::function<pt(double)>& curve) {
    std::vector<pt> line;
    for (const point2f& p : polyline) {
        line.push_back(to_pt(p));
    }
    std::vector<pt> dense;
    for (int i = 0; i <= samples; ++i) {
        dense.push_back(curve(static_cast<double>(i) / samples));
    }
    double worst = 0;
    for (const pt& p : dense) {
        worst = std::max(worst, line_distance2(p, line, closed_line));
    }
    const std::size_t segments = closed_line && line.size() > 1 ? line.size() : line.size() - 1;
    for (std::size_t k = 0; k < segments; ++k) {
        const pt a = line[k];
        const pt b = line[(k + 1) % line.size()];
        for (int j = 1; j < 4; ++j) {
            const double t = j / 4.0;
            worst = std::max(worst, line_distance2({a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}, dense, closed_line));
        }
    }
    return std::sqrt(worst);
}

// A little slack for float rounding of the points themselves.
constexpr double slack = 1e-3;

pt lerp(pt a, pt b, double ta, double tb, double t) {
    const double u = (t - ta) / (tb - ta);
    return {a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u};
}

// The centripetal Catmull-Rom segment from p1 to p2 at u in [0, 1], by the Barry-Goldman pyramid:
// an evaluation independent of the code under test.
pt catmull_rom_at(pt p0, pt p1, pt p2, pt p3, double u) {
    const auto knot = [](pt a, pt b) { return std::sqrt(std::hypot(b.x - a.x, b.y - a.y)); };
    const double t0 = 0;
    const double t1 = t0 + knot(p0, p1);
    const double t2 = t1 + knot(p1, p2);
    const double t3 = t2 + knot(p2, p3);
    const double t = t1 + (t2 - t1) * u;
    const pt a1 = lerp(p0, p1, t0, t1, t);
    const pt a2 = lerp(p1, p2, t1, t2, t);
    const pt a3 = lerp(p2, p3, t2, t3, t);
    const pt b1 = lerp(a1, a2, t0, t2, t);
    const pt b2 = lerp(a2, a3, t1, t3, t);
    return lerp(b1, b2, t1, t2, t);
}

// The whole centripetal spline through `through` at s in [0, 1], ends mirrored when open.
pt spline_at(const std::vector<pt>& through, bool loop, double s) {
    const auto n = static_cast<std::ptrdiff_t>(through.size());
    const std::ptrdiff_t segments = loop ? n : n - 1;
    const auto at = [&](std::ptrdiff_t i) -> pt {
        if (loop) {
            return through[static_cast<std::size_t>((i % n + n) % n)];
        }
        if (i < 0) {
            return {2 * through[0].x - through[1].x, 2 * through[0].y - through[1].y};
        }
        if (i >= n) {
            const pt last = through[static_cast<std::size_t>(n - 1)];
            const pt before = through[static_cast<std::size_t>(n - 2)];
            return {2 * last.x - before.x, 2 * last.y - before.y};
        }
        return through[static_cast<std::size_t>(i)];
    };
    const double x = s * static_cast<double>(segments);
    const auto k = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(x), segments - 1);
    return catmull_rom_at(at(k - 1), at(k), at(k + 1), at(k + 2), x - static_cast<double>(k));
}

std::vector<point2f> as_points(const std::vector<pt>& v) {
    std::vector<point2f> out;
    for (const pt& p : v) {
        out.push_back({static_cast<float>(p.x), static_cast<float>(p.y)});
    }
    return out;
}

bool contains(const std::vector<point2f>& polyline, point2f p) {
    return std::find(polyline.begin(), polyline.end(), p) != polyline.end();
}

} // namespace

TEST_CASE("geometry/quadratic_bezier stays within the tolerance") {
    const point2f p0{0, 0};
    const point2f c{50, 100};
    const point2f p1{100, 0};
    const pt a = to_pt(p0);
    const pt b = to_pt(c);
    const pt end = to_pt(p1);
    const auto curve = [&](double t) {
        const double s = 1 - t;
        return pt{s * s * a.x + 2 * s * t * b.x + t * t * end.x, s * s * a.y + 2 * s * t * b.y + t * t * end.y};
    };
    for (const float tolerance : {1.0f, 0.25f, 0.05f}) {
        CAPTURE(tolerance);
        const auto line = quadratic_bezier(p0, c, p1, tolerance);
        CHECK(line.front() == p0);
        CHECK(line.back() == p1);
        CHECK(deviation(line, false, 4000, curve) <= static_cast<double>(tolerance) + slack);
    }
    CHECK(quadratic_bezier(p0, c, p1, 0.05f).size() > quadratic_bezier(p0, c, p1, 0.25f).size());

    // A control point on the chord, halfway: a straight line, two points.
    const auto straight = quadratic_bezier(point2f{0, 0}, point2f{5, 5}, point2f{10, 10}, 0.25f);
    CHECK(straight.size() == 2);
}

TEST_CASE("geometry/cubic_bezier stays within the tolerance") {
    struct curve4 {
        point2f p0, c0, c1, p1;
    };
    for (const curve4& k : {curve4{{0, 0}, {100, 200}, {0, 200}, {100, 0}},      // crosses itself
                            curve4{{0, 0}, {0, 100}, {100, -100}, {100, 0}},     // an S
                            curve4{{10, 10}, {200, 10}, {-100, 10}, {90, 10}}}) { // folds back on a line
        const pt q0 = to_pt(k.p0);
        const pt q1 = to_pt(k.c0);
        const pt q2 = to_pt(k.c1);
        const pt q3 = to_pt(k.p1);
        const auto curve = [&](double t) {
            const double s = 1 - t;
            const double a = s * s * s;
            const double b = 3 * s * s * t;
            const double c = 3 * s * t * t;
            const double d = t * t * t;
            return pt{a * q0.x + b * q1.x + c * q2.x + d * q3.x, a * q0.y + b * q1.y + c * q2.y + d * q3.y};
        };
        for (const float tolerance : {1.0f, 0.25f, 0.05f}) {
            CAPTURE(tolerance);
            const auto line = cubic_bezier(k.p0, k.c0, k.c1, k.p1, tolerance);
            CHECK(line.front() == k.p0);
            CHECK(line.back() == k.p1);
            CHECK(deviation(line, false, 4000, curve) <= static_cast<double>(tolerance) + slack);
        }
    }
}

TEST_CASE("geometry/catmull_rom passes through every point and stays within the tolerance") {
    const std::vector<pt> through{{0, 0}, {40, 30}, {41, 31}, {80, -10}, {120, 50}, {160, 0}};
    const std::vector<point2f> points = as_points(through);
    for (const float tolerance : {1.0f, 0.25f, 0.05f}) {
        CAPTURE(tolerance);
        const auto open = catmull_rom(points, closed::no, tolerance);
        CHECK(open.front() == points.front());
        CHECK(open.back() == points.back());
        for (const point2f& p : points) {
            CHECK(contains(open, p));
        }
        CHECK(deviation(open, false, 20000, [&](double s) { return spline_at(through, false, s); })
              <= static_cast<double>(tolerance) + slack);

        const auto loop = catmull_rom(points, closed::yes, tolerance);
        CHECK(loop.front() == points.front());
        CHECK_FALSE(loop.back() == loop.front());           // the first point is not repeated
        for (const point2f& p : points) {
            CHECK(contains(loop, p));
        }
        CHECK(deviation(loop, true, 20000, [&](double s) { return spline_at(through, true, s); })
              <= static_cast<double>(tolerance) + slack);
    }
}

TEST_CASE("geometry/catmull_rom with few or repeated points") {
    CHECK(catmull_rom(std::vector<point2f>{}, closed::no, 0.25f).empty());
    // Any contiguous points: an array, a span of points that are not const.
    std::vector<point2f> through{{0, 0}, {20, 10}, {40, 0}};
    const std::array<point2f, 3> fixed{{{0, 0}, {20, 10}, {40, 0}}};
    CHECK(catmull_rom(fixed, closed::no, 0.25f) == catmull_rom(through, closed::no, 0.25f));
    CHECK(catmull_rom(std::span<point2f>(through), closed::yes, 0.25f) == catmull_rom(through, closed::yes, 0.25f));
    CHECK(catmull_rom(std::vector<point2f>{{3, 4}}, closed::no, 0.25f) == std::vector<point2f>{{3, 4}});
    // Two points, open: mirrored ends make it straight.
    CHECK(catmull_rom(std::vector<point2f>{{0, 0}, {10, 5}}, closed::no, 0.25f)
          == std::vector<point2f>{{0, 0}, {10, 5}});
    CHECK(catmull_rom(std::vector<point2f>{{0, 0}, {10, 5}}, closed::yes, 0.25f)
          == std::vector<point2f>{{0, 0}, {10, 5}});
    // Repeats in a row count once; closed, a last point that is the first again too.
    const std::vector<point2f> plain{{0, 0}, {20, 10}, {40, 0}};
    CHECK(catmull_rom(std::vector<point2f>{{0, 0}, {0, 0}, {20, 10}, {20, 10}, {40, 0}}, closed::no, 0.25f)
          == catmull_rom(plain, closed::no, 0.25f));
    CHECK(catmull_rom(std::vector<point2f>{{0, 0}, {20, 10}, {40, 0}, {0, 0}}, closed::yes, 0.25f)
          == catmull_rom(plain, closed::yes, 0.25f));
}

TEST_CASE("geometry/arc runs from one angle to the other within the tolerance") {
    const point2f centre{50, 50};
    const pt middle = to_pt(centre);
    const float r = 40;
    const auto line = arc(centre, r, degree<float>(0), degree<float>(90), 0.25f);
    CHECK(line.front().x == doctest::Approx(90));
    CHECK(line.front().y == doctest::Approx(50));
    CHECK(line.back().x == doctest::Approx(50).epsilon(1e-5));
    CHECK(line.back().y == doctest::Approx(90));                     // +y: clockwise with y down
    for (std::size_t i = 0; i < line.size(); ++i) {
        const pt p = to_pt(line[i]);
        CHECK(std::hypot(p.x - middle.x, p.y - middle.y) == doctest::Approx(40.0).epsilon(1e-5));
        if (i + 1 < line.size()) {
            // The chord's middle is where it strays furthest from the circle.
            const pt q = to_pt(line[i + 1]);
            CHECK(40.0 - std::hypot((p.x + q.x) / 2 - middle.x, (p.y + q.y) / 2 - middle.y) <= 0.25 + slack);
        }
    }

    // The other way round, and in radians, mixed with degrees.
    const auto back = arc(centre, r, degree<float>(90), degree<float>(0), 0.25f);
    CHECK(back.front().y == doctest::Approx(90));
    CHECK(back.back().x == doctest::Approx(90));
    const auto rad = arc(centre, r, radian<float>(0), degree<float>(90), 0.25f);
    REQUIRE(rad.size() == line.size());
    CHECK(rad.back().y == doctest::Approx(90));

    // No radius: every point at the centre.
    for (const point2f& p : arc(centre, 0.0f, degree<float>(0), degree<float>(270), 0.25f)) {
        CHECK(p == centre);
    }
}

TEST_CASE("geometry/arc starting far from angle zero keeps to the tolerance") {
    // A float a million radians from zero is a sixteenth of a radian from the next; the points
    // must not be rounded to that.
    const point2f centre{2000, 2000};
    for (const float start : {1e3f, 1e5f, 1e6f, 1e7f, -1e6f}) {
        CAPTURE(start);
        const float end = start + 1.5f;
        const auto line = arc(centre, 1000.0f, radian<float>(start), radian<float>(end), 0.25f);
        const double a0 = static_cast<double>(start);
        const double sweep = static_cast<double>(end) - a0;
        const auto curve = [&](double s) {
            return pt{2000 + 1000 * std::cos(a0 + sweep * s), 2000 + 1000 * std::sin(a0 + sweep * s)};
        };
        // Float points near 3000 are a quarter of a thousandth apart: a little more slack.
        CHECK(deviation(line, false, 4000, curve) <= 0.25 + 4 * slack);
        for (std::size_t i = 0; i + 1 < line.size(); ++i) {
            CHECK_FALSE(line[i] == line[i + 1]);
        }
    }
}

TEST_CASE("geometry/ellipse is a closed polygon within the tolerance") {
    const point2f centre{10, 20};
    for (const auto& [rx, ry] : {std::pair{100.0f, 30.0f}, std::pair{5.0f, 5.0f}, std::pair{0.5f, 200.0f}}) {
        CAPTURE(rx);
        CAPTURE(ry);
        const auto line = ellipse(centre, rx, ry, 0.25f);
        REQUIRE(line.size() >= 3);
        CHECK(line.front() == point2f{centre.x + rx, centre.y});
        CHECK_FALSE(line.back() == line.front());
        const pt middle = to_pt(centre);
        const double radius_x = static_cast<double>(rx);
        const double radius_y = static_cast<double>(ry);
        const auto curve = [&](double s) {
            const double a = 2 * std::numbers::pi * s;
            return pt{middle.x + radius_x * std::cos(a), middle.y + radius_y * std::sin(a)};
        };
        CHECK(deviation(line, true, 20000, curve) <= 0.25 + slack);
    }
    CHECK(ellipse(centre, 0.01f, 0.01f, 0.25f).size() == 4);           // still a polygon: the axes' ends
}

TEST_CASE("geometry/ellipse too thin for its coordinates comes back as its long axis") {
    // The floats at 100 are 7.6e-6 apart: a radius of 1e-6 rounds away.
    const point2f centre{100, 100};
    CHECK(ellipse(centre, 50.0f, 1e-6f, 0.25f) == std::vector<point2f>{{150, 100}, {50, 100}});
    CHECK(ellipse(centre, 1e-6f, 50.0f, 0.25f) == std::vector<point2f>{{100, 150}, {100, 50}});
    // 1e-5 does not, just: a polygon still, and simple.
    CHECK(ellipse(centre, 50.0f, 1e-5f, 0.25f).size() >= 3);
    CHECK(is_simple(ellipse(centre, 50.0f, 1e-5f, 0.25f)));
    CHECK(is_simple(ellipse(centre, 1e-5f, 50.0f, 0.25f)));
    CHECK(ellipse(centre, 50.0f, 0.0f, 0.25f) == std::vector<point2f>{{150, 100}, {50, 100}});
    CHECK(ellipse(centre, 0.0f, 0.0f, 0.25f) == std::vector<point2f>{{100, 100}, {100, 100}});
    // Otherwise simple, however thin -- down to where the two sides would meet -- or far from
    // the origin, where a fine tolerance leaves dents of the floats' size and it is not quite
    // convex.
    for (const float c : {16.0f, 100.0f, 2048.0f, 30000.0f}) {
        for (const float rx : {3.0f, 50.0f, 300.0f, 1000.0f}) {
            for (const float ry : {1e-3f, 0.01f, 1.0f, 5.0f, 50.0f}) {
                for (const float tolerance : {0.25f, 0.001f}) {
                    CAPTURE(c);
                    CAPTURE(rx);
                    CAPTURE(ry);
                    CAPTURE(tolerance);
                    for (const auto& line : {ellipse(point2f{c, c + 0.3f}, rx, ry, tolerance),
                                             ellipse(point2f{c, c + 0.3f}, ry, rx, tolerance)}) {
                        if (line.size() == 2) {
                            CHECK(ry * 1e4f < c);       // only a few float steps thick
                        } else {
                            CHECK(is_simple(line));
                        }
                    }
                }
            }
        }
    }
    // The fallback is not taken for a full ellipse whose rounding only dents it.
    CHECK(ellipse(point2f{30000, 30000}, 1000.0f, 1000.0f, 0.001f).size() > 2);

    // Thin, with a fine tolerance: the points next to the ends of the long axis round onto it and
    // are left out, and the rest is the ellipse still, within the tolerance and a float step.
    const point2f off_origin{4096, 4096.3f};
    const auto thin = ellipse(off_origin, 1000.0f, 0.05f, 0.001f);
    REQUIRE(thin.size() > 4);
    CHECK(thin.size() < ellipse(point2f{0, 0.3f}, 1000.0f, 0.05f, 0.001f).size());     // some left out
    CHECK(is_simple(thin));
    const auto true_thin = [&](double s) {
        const double a = 2 * std::numbers::pi * s;
        return pt{4096 + 1000 * std::cos(a), static_cast<double>(off_origin.y) + 0.05 * std::sin(a)};
    };
    CHECK(deviation(thin, true, 20000, true_thin) <= 0.001 + slack);

    // A million out the floats are a sixteenth apart, far coarser than this tolerance: points
    // next to each other round to the same one, which counts once.
    const auto coarse = ellipse(point2f{1e6f, 1e6f}, 1000.0f, 15.0f, 0.001f);
    REQUIRE(coarse.size() > 4);
    for (std::size_t i = 0; i < coarse.size(); ++i) {
        CHECK_FALSE(coarse[i] == coarse[(i + 1) % coarse.size()]);
    }
    CHECK(is_simple(coarse));
}

TEST_CASE("geometry/a curve too large for the tolerance is cut into at most max_flatten_pieces") {
    CHECK(ellipse(point2f{0, 0}, 1e12f, 1e12f, 0.25f).size() == max_flatten_pieces);
    CHECK(quadratic_bezier(point2f{0, 0}, point2f{1e20f, 1e20f}, point2f{2e20f, 0}, 0.25f).size()
          == max_flatten_pieces + 1);
    CHECK(arc(point2f{0, 0}, 1e30f, degree<float>(0), degree<float>(360), 0.25f).size() == max_flatten_pieces + 1);
}
