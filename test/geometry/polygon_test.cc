#include <doctest/doctest.h>
#include <euler/geometry/polygon.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

using namespace euler;
using namespace euler::geometry;

namespace {

using polygon_t = std::vector<point2f>;

polygon_t reversed(polygon_t p) {
    std::reverse(p.begin(), p.end());
    return p;
}

template<typename P>
std::vector<P> reversed_points(std::vector<P> p) {
    std::reverse(p.begin(), p.end());
    return p;
}

// Whether q is inside the polygon, by the crossing number.
bool inside(const polygon_t& p, double qx, double qy) {
    bool in = false;
    for (std::size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
        const auto xi = static_cast<double>(p[i].x);
        const auto yi = static_cast<double>(p[i].y);
        const auto xj = static_cast<double>(p[j].x);
        const auto yj = static_cast<double>(p[j].y);
        if ((yi > qy) != (yj > qy) && qx < (xj - xi) * (qy - yi) / (yj - yi) + xi) {
            in = !in;
        }
    }
    return in;
}

double orient(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

// How q turns from a -> b, q given in double.
double orient(const point2f& a, const point2f& b, double qx, double qy) {
    return orient(static_cast<double>(a.x), static_cast<double>(a.y), static_cast<double>(b.x),
                  static_cast<double>(b.y), qx, qy);
}

double orient(const point2f& a, const point2f& b, const point2f& c) {
    return orient(a, b, static_cast<double>(c.x), static_cast<double>(c.y));
}

const point2f& corner(const polygon_t& p, const std::vector<int>& indices, std::size_t k) {
    return p[static_cast<std::size_t>(indices[k])];
}

// Whether q lies on the segment a b, its ends left out.
bool on_open_segment(const point2f& a, const point2f& b, const point2f& q) {
    return orient(a, b, q) == 0 && !(q == a) && !(q == b) && std::min(a.x, b.x) <= q.x && q.x <= std::max(a.x, b.x)
           && std::min(a.y, b.y) <= q.y && q.y <= std::max(a.y, b.y);
}

// No vertex of a triangle lies on another triangle's edge: there is no T-junction.
void check_no_t_junctions(const polygon_t& p, const std::vector<int>& indices) {
    int found = 0;
    for (std::size_t t = 0; t < indices.size(); t += 3) {
        for (std::size_t edge = 0; edge < 3; ++edge) {
            const point2f& a = corner(p, indices, t + edge);
            const point2f& b = corner(p, indices, t + (edge + 1) % 3);
            for (const int v : indices) {
                found += on_open_segment(a, b, p[static_cast<std::size_t>(v)]) ? 1 : 0;
            }
        }
    }
    CHECK(found == 0);
}

// The triangles' areas add up to the polygon's.
void check_area(const polygon_t& p, const std::vector<int>& indices, double slack) {
    double sum = 0;
    for (std::size_t t = 0; t < indices.size(); t += 3) {
        sum += orient(corner(p, indices, t), corner(p, indices, t + 1), corner(p, indices, t + 2));
    }
    double polygon_area = 0;
    for (std::size_t i = 1; i + 1 < p.size(); ++i) {
        polygon_area += orient(p[0], p[i], p[i + 1]);
    }
    CHECK(std::abs(sum - polygon_area) <= slack * std::abs(polygon_area));
}

// Checks that `indices` cut `p` into triangles that cover it exactly once: every triangle turns
// the polygon's way, the areas add up, no vertex lies on another triangle's edge, and every
// sample point inside the polygon lies in exactly one triangle, every one outside in none. The
// samples are offset from the polygon's own grid; one falling on an edge could only fail.
void check_cover(const polygon_t& p, const std::vector<int>& indices) {
    REQUIRE(indices.size() % 3 == 0);
    const double winding = signed_area(p) > 0 ? 1.0 : -1.0;
    for (std::size_t t = 0; t < indices.size(); t += 3) {
        for (std::size_t k = 0; k < 3; ++k) {
            REQUIRE(indices[t + k] >= 0);
            REQUIRE(static_cast<std::size_t>(indices[t + k]) < p.size());
        }
        const point2f& a = p[static_cast<std::size_t>(indices[t])];
        const point2f& b = p[static_cast<std::size_t>(indices[t + 1])];
        const point2f& c = p[static_cast<std::size_t>(indices[t + 2])];
        CHECK(orient(a, b, c) * winding > 0);
    }
    float lo_x = p[0].x;
    float hi_x = p[0].x;
    float lo_y = p[0].y;
    float hi_y = p[0].y;
    for (const point2f& q : p) {
        lo_x = std::min(lo_x, q.x);
        hi_x = std::max(hi_x, q.x);
        lo_y = std::min(lo_y, q.y);
        hi_y = std::max(hi_y, q.y);
    }
    int wrong = 0;
    constexpr int grid = 120;
    for (int gy = 0; gy < grid; ++gy) {
        for (int gx = 0; gx < grid; ++gx) {
            const double qx = static_cast<double>(lo_x) + static_cast<double>(hi_x - lo_x) * (gx + 0.3713) / grid;
            const double qy = static_cast<double>(lo_y) + static_cast<double>(hi_y - lo_y) * (gy + 0.1197) / grid;
            int covered = 0;
            for (std::size_t t = 0; t < indices.size(); t += 3) {
                const point2f& a = p[static_cast<std::size_t>(indices[t])];
                const point2f& b = p[static_cast<std::size_t>(indices[t + 1])];
                const point2f& c = p[static_cast<std::size_t>(indices[t + 2])];
                const double o1 = orient(a, b, qx, qy) * winding;
                const double o2 = orient(b, c, qx, qy) * winding;
                const double o3 = orient(c, a, qx, qy) * winding;
                covered += o1 > 0 && o2 > 0 && o3 > 0 ? 1 : 0;
            }
            if (covered != (inside(p, qx, qy) ? 1 : 0)) {
                ++wrong;
            }
        }
    }
    CHECK(wrong == 0);
    check_area(p, indices, 1e-6);
    check_no_t_junctions(p, indices);
}

// Whether the segments a b and c d, their ends included, share a point.
bool segments_meet(const point2f& a, const point2f& b, const point2f& c, const point2f& d) {
    const double o1 = orient(a, b, c);
    const double o2 = orient(a, b, d);
    const double o3 = orient(c, d, a);
    const double o4 = orient(c, d, b);
    if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) {
        return true;
    }
    const auto within = [](const point2f& from, const point2f& to, const point2f& q) {
        return std::min(from.x, to.x) <= q.x && q.x <= std::max(from.x, to.x) && std::min(from.y, to.y) <= q.y
               && q.y <= std::max(from.y, to.y);
    };
    return (o1 == 0 && within(a, b, c)) || (o2 == 0 && within(a, b, d)) || (o3 == 0 && within(c, d, a))
           || (o4 == 0 && within(c, d, b));
}

// Whether the insides of triangles a and b overlap: no edge line of either has the other wholly
// on its outer side.
bool interiors_overlap(const std::array<point2f, 3>& a, const std::array<point2f, 3>& b, double winding) {
    const auto separates = [winding](const std::array<point2f, 3>& t, const std::array<point2f, 3>& other) {
        for (std::size_t edge = 0; edge < 3; ++edge) {
            bool all_out = true;
            for (const point2f& q : other) {
                all_out = all_out && orient(t[edge], t[(edge + 1) % 3], q) * winding <= 0;
            }
            if (all_out) {
                return true;
            }
        }
        return false;
    };
    return !separates(a, b) && !separates(b, a);
}

// Whether the boundary from vertex u round to vertex v, one way or the other, runs straight along
// u v: an edge of the polygon, or several in a line with the corners between them going straight
// on (a fan leaves those out).
bool boundary_run(const polygon_t& p, std::size_t u, std::size_t v) {
    const std::size_t n = p.size();
    for (const std::size_t step : {std::size_t{1}, n - 1}) {
        bool straight = true;
        for (std::size_t k = (u + step) % n; k != v && straight; k = (k + step) % n) {
            straight = on_open_segment(p[u], p[v], p[k]);
        }
        if (straight) {
            return true;
        }
    }
    return false;
}

// check_cover() without sampling, exact for small whole or quarter coordinates: every edge of a
// triangle runs along the boundary or is a diagonal inside the polygon, no two triangles overlap,
// and the areas add up -- so the triangles tile the polygon. No T-junctions either.
void check_exact(const polygon_t& p, const std::vector<int>& indices) {
    REQUIRE(indices.size() % 3 == 0);
    const std::size_t n = p.size();
    const double winding = signed_area(p) > 0 ? 1.0 : -1.0;
    std::vector<std::array<point2f, 3>> triangles;
    for (std::size_t t = 0; t < indices.size(); t += 3) {
        for (std::size_t k = 0; k < 3; ++k) {
            REQUIRE(indices[t + k] >= 0);
            REQUIRE(static_cast<std::size_t>(indices[t + k]) < n);
        }
        triangles.push_back({corner(p, indices, t), corner(p, indices, t + 1), corner(p, indices, t + 2)});
        CHECK(orient(triangles.back()[0], triangles.back()[1], triangles.back()[2]) * winding > 0);
        for (std::size_t edge = 0; edge < 3; ++edge) {
            const auto u = static_cast<std::size_t>(indices[t + edge]);
            const auto v = static_cast<std::size_t>(indices[t + (edge + 1) % 3]);
            if (boundary_run(p, u, v)) {
                continue;
            }
            // A diagonal: it meets the boundary only at its ends, and its middle is inside.
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t j = (i + 1) % n;
                if (i == u || i == v || j == u || j == v) {
                    CHECK_FALSE(on_open_segment(p[u], p[v], p[i == u || i == v ? j : i]));
                    continue;
                }
                CHECK_FALSE(segments_meet(p[u], p[v], p[i], p[j]));
            }
            const double mx = (static_cast<double>(p[u].x) + static_cast<double>(p[v].x)) / 2;
            const double my = (static_cast<double>(p[u].y) + static_cast<double>(p[v].y)) / 2;
            CHECK(inside(p, mx, my));
        }
    }
    for (std::size_t a = 0; a < triangles.size(); ++a) {
        for (std::size_t b = a + 1; b < triangles.size(); ++b) {
            CHECK_FALSE(interiors_overlap(triangles[a], triangles[b], winding));
        }
    }
    check_area(p, indices, 0);
    check_no_t_junctions(p, indices);
}

const polygon_t square{{0, 0}, {4, 0}, {4, 4}, {0, 4}};
const polygon_t triangle{{0, 0}, {6, 1}, {2, 5}};
const polygon_t square_with_straight_corners{{0, 0}, {2, 0}, {4, 0}, {4, 2}, {4, 4}, {0, 4}};
const polygon_t arrow{{0, 0}, {6, 3}, {0, 6}, {2, 3}};                                   // concave
const polygon_t l_shape{{0, 0}, {6, 0}, {6, 2}, {2, 2}, {2, 6}, {0, 6}};
const polygon_t bowtie{{0, 0}, {4, 4}, {4, 0}, {0, 4}};
const polygon_t collinear{{0, 0}, {1, 0}, {2, 0}};
const polygon_t folds_back{{0, 0}, {4, 0}, {2, 0}, {2, 4}};
const polygon_t repeated{{0, 0}, {4, 0}, {4, 0}, {4, 4}};
// A vertex touching an edge that is not its own: (4, 0) on the bottom edge.
const polygon_t touches{{0, 0}, {8, 0}, {8, 8}, {5, 8}, {4, 0}, {3, 8}, {0, 8}};
// Two corners meeting: (4, 4) twice.
const polygon_t figure_eight{{0, 0}, {4, 4}, {8, 0}, {8, 8}, {4, 4}, {0, 8}};
// A box with a tail whose base lies on its bottom edge: cutting the tail first leaves (50, 0)
// going straight on, a corner of the tail's triangle.
const polygon_t speech_bubble{{0, 0}, {40, 0}, {45, -10}, {50, 0}, {100, 0}, {100, 50}, {0, 50}};
// A reflex corner, (1, 1), right on the line between the neighbours of a convex one, (1, 0): that
// corner is no ear.
const polygon_t reflex_on_diagonal{{0, 3}, {0, 0}, {1, 0}, {1, 1}, {2, 0}, {3, 2}, {3, 3}};

polygon_t star(std::size_t points, float outer, float inner) {
    polygon_t p;
    for (std::size_t i = 0; i < 2 * points; ++i) {
        const float a = std::numbers::pi_v<float> * float(i) / float(points);
        const float r = i % 2 == 0 ? outer : inner;
        p.push_back({r * std::cos(a), r * std::sin(a)});
    }
    return p;
}

// The five-pointed star drawn in one stroke: every corner turns the same way, but it goes
// round twice and crosses itself.
polygon_t pentagram() {
    polygon_t p;
    for (int i = 0; i < 5; ++i) {
        const float a = 2 * std::numbers::pi_v<float> * float(2 * i) / 5;
        p.push_back({10 * std::cos(a), 10 * std::sin(a)});
    }
    return p;
}

polygon_t comb(int teeth) {
    polygon_t p{{0, 0}};
    for (int i = 0; i < teeth; ++i) {
        p.push_back({float(4 * i + 1), 10});
        p.push_back({float(4 * i + 2), 1});
        p.push_back({float(4 * i + 3), 10});
        p.push_back({float(4 * i + 4), 0.5f});
    }
    p.push_back({float(4 * teeth), -2});
    p.push_back({0, -2});
    return p;
}

polygon_t spiral(int turns) {
    polygon_t outer;
    polygon_t inner;
    const int steps = 24 * turns;
    for (int i = 0; i <= steps; ++i) {
        const float a = 2 * std::numbers::pi_v<float> * float(i) / 24;
        const float r = 10 + 6 * a;
        outer.push_back({(r + 2) * std::cos(a), (r + 2) * std::sin(a)});
        inner.push_back({r * std::cos(a), r * std::sin(a)});
    }
    polygon_t p = outer;
    p.insert(p.end(), inner.rbegin(), inner.rend());
    return p;
}

} // namespace

TEST_CASE("geometry/signed_area is positive turning from +x towards +y") {
    CHECK(signed_area(square) == 16.0f);
    CHECK(signed_area(reversed(square)) == -16.0f);
    CHECK(signed_area(polygon_t{{0, 0}, {1, 1}}) == 0.0f);
    CHECK(signed_area(collinear) == 0.0f);
}

TEST_CASE("geometry/signed_area of whole-number points is a double") {
    const std::vector<point2<int>> half{{0, 0}, {1, 0}, {0, 1}};
    static_assert(std::is_same_v<decltype(signed_area(half)), double>);
    static_assert(std::is_same_v<decltype(signed_area(square)), float>);
    CHECK(signed_area(half) == 0.5);
    CHECK(signed_area(reversed_points(half)) == -0.5);
    // Past what an int holds.
    CHECK(signed_area(std::vector<point2<int>>{{0, 0}, {100000, 0}, {100000, 100000}, {0, 100000}}) == 1e10);
}

TEST_CASE("geometry/polygon functions take any contiguous points") {
    const std::array<point2f, 4> fixed{{{0, 0}, {4, 0}, {4, 4}, {0, 4}}};
    std::vector<point2f> points(fixed.begin(), fixed.end());
    const std::span<point2f> not_const(points);
    const point2f built_in[] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
    CHECK(signed_area(fixed) == 16.0f);
    CHECK(signed_area(not_const) == 16.0f);
    CHECK(signed_area(built_in) == 16.0f);
    CHECK(is_convex(fixed));
    CHECK(is_convex(not_const));
    CHECK(is_simple(fixed));
    CHECK(is_simple(built_in));
    CHECK(triangulate<int>(fixed) == triangulate<int>(points));
    CHECK(triangulate<int>(not_const) == triangulate<int>(points));
    CHECK(triangulate<int>(built_in) == triangulate<int>(points));
}

TEST_CASE("geometry/is_convex") {
    for (const polygon_t& p : {square, reversed(square), triangle, square_with_straight_corners,
                               reversed(square_with_straight_corners), star(8, 10, 10)}) {
        CHECK(is_convex(p));
    }
    for (const polygon_t& p : {arrow, l_shape, bowtie, collinear, folds_back, repeated, pentagram(),
                               star(5, 10, 4), polygon_t{{0, 0}, {1, 0}}}) {
        CHECK_FALSE(is_convex(p));
    }
    // Every turn the same way bar one straight corner that folds back, (2, 2) to (2, 1).
    CHECK_FALSE(is_convex(polygon_t{{2, 4}, {1, 2}, {3, 2}, {2, 2}, {2, 1}}));
}

TEST_CASE("geometry/is_simple: no edge crosses or touches another") {
    for (const polygon_t& p : {square, triangle, square_with_straight_corners, arrow, l_shape,
                               reversed(l_shape), star(5, 10, 4), comb(6), spiral(3)}) {
        CHECK(is_simple(p));
    }
    for (const polygon_t& p : {bowtie, collinear, folds_back, repeated, touches, figure_eight, pentagram(),
                               polygon_t{{0, 0}, {1, 0}}}) {
        CHECK_FALSE(is_simple(p));
    }
    // On a line, the middle point first: the second edge folds back along the first.
    CHECK_FALSE(is_simple(polygon_t{{2, 2}, {1, 1}, {4, 4}}));
    // One point three times: all edges of zero length.
    CHECK_FALSE(is_simple(polygon_t{{1, 1}, {1, 1}, {1, 1}}));
}

TEST_CASE("geometry/triangulate covers a simple polygon exactly once") {
    for (const polygon_t& p : {square, triangle, square_with_straight_corners, arrow, l_shape, star(5, 10, 4),
                               star(12, 10, 2), comb(6), spiral(3)}) {
        CAPTURE(p.size());
        REQUIRE(is_simple(p));
        check_cover(p, triangulate<int>(p));
        check_cover(reversed(p), triangulate<int>(reversed(p)));
    }
    for (const polygon_t& p : {square_with_straight_corners, arrow, l_shape, comb(6), speech_bubble,
                               reflex_on_diagonal}) {
        // From every corner, either way round.
        for (std::size_t r = 0; r < p.size(); ++r) {
            polygon_t q = p;
            std::rotate(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(r), q.end());
            CAPTURE(r);
            REQUIRE(is_simple(q));
            check_exact(q, triangulate<int>(q));
            check_exact(reversed(q), triangulate<int>(reversed(q)));
        }
    }
    // A convex polygon is a fan from its first vertex, less the triangles with no area: here the
    // one of the first three vertices, which lie on a line.
    CHECK(triangulate<int>(square) == std::vector<int>{0, 1, 2, 0, 2, 3});
    CHECK(triangulate<int>(square_with_straight_corners) == std::vector<int>{0, 2, 3, 0, 3, 4, 0, 4, 5});
    CHECK(triangulate<int>(l_shape).size() == 3 * 4);
}

TEST_CASE("geometry/triangulate covers random simple polygons exactly once") {
    std::mt19937 random(12345);
    std::uniform_real_distribution<float> radius(2.0f, 20.0f);
    std::uniform_int_distribution<int> count(3, 60);
    for (int round = 0; round < 60; ++round) {
        // Star-shaped round the origin: angles in order, radii at random, so always simple.
        const int n = count(random);
        polygon_t p;
        for (int i = 0; i < n; ++i) {
            const float a = 2 * std::numbers::pi_v<float> * float(i) / float(n);
            const float r = std::round(radius(random) * 4) / 4;      // on a quarter-pixel grid
            p.push_back({std::round(r * std::cos(a) * 4) / 4, std::round(r * std::sin(a) * 4) / 4});
        }
        p.erase(std::unique(p.begin(), p.end()), p.end());
        if (p.size() < 3 || !is_simple(p)) {
            continue;
        }
        CAPTURE(round);
        check_cover(p, triangulate<int>(p));
        check_cover(reversed(p), triangulate<int>(reversed(p)));
    }
}

TEST_CASE("geometry/triangulate tiles random simple polygons on a small grid") {
    // Whole-number corners on a 6 x 6 grid in random order, kept when simple: reflex corners on
    // the lines between others, corners going straight on and both windings are all common.
    std::mt19937 random(2026);
    std::uniform_int_distribution<int> coordinate(0, 5);
    std::uniform_int_distribution<int> count(4, 9);
    int tiled = 0;
    for (int attempt = 0; attempt < 400000 && tiled < 1500; ++attempt) {
        polygon_t p;
        const int n = count(random);
        while (static_cast<int>(p.size()) < n) {
            const point2f q{static_cast<float>(coordinate(random)), static_cast<float>(coordinate(random))};
            if (std::find(p.begin(), p.end(), q) == p.end()) {
                p.push_back(q);
            }
        }
        if (!is_simple(p)) {
            continue;
        }
        CAPTURE(attempt);
        check_exact(p, triangulate<int>(p));
        ++tiled;
    }
    CHECK(tiled == 1500);
}

TEST_CASE("geometry/triangulate cuts a long spiral without going round for each ear") {
    // About 2000 corners whose ears lie only at the spiral's ends: going round for each would take
    // seconds here.
    const polygon_t p = spiral(42);
    REQUIRE(is_simple(p));
    const std::vector<int> indices = triangulate<int>(p);
    CHECK(indices.size() == 3 * (p.size() - 2));
    check_area(p, indices, 1e-6);
}

TEST_CASE("geometry/triangulate checks the index type holds every index") {
    const polygon_t p = star(150, 10, 5);               // 300 corners
#if defined(EULER_DEBUG) || defined(EULER_SAFE_RELEASE)
    // EULER_CHECK: off in a plain release build.
    CHECK_THROWS(static_cast<void>(triangulate<std::uint8_t>(polygon_t(p.begin(), p.begin() + 257))));
#endif
    CHECK(triangulate<std::uint8_t>(polygon_t(p.begin(), p.begin() + 256)).size() == 3 * 254);
}

TEST_CASE("geometry/triangulate gives nothing for fewer than three vertices or no area") {
    CHECK(triangulate<int>(polygon_t{}).empty());
    CHECK(triangulate<int>(polygon_t{{0, 0}, {1, 1}}).empty());
    CHECK(triangulate<int>(collinear).empty());
}
