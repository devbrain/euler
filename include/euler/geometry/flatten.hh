/**
 * @file flatten.hh
 * @brief Curves as polylines within a tolerance: quadratic and cubic Bézier, centripetal
 *        Catmull-Rom, circular arc and ellipse
 * @ingroup GeometryModule
 *
 * Each function returns the points of a polyline whose straight segments stray no further than
 * @p tolerance from the true curve. The points lie on the curve, evenly spaced in its parameter;
 * how many follows from a bound on the curve's second derivative (Wang's formula, for Bézier
 * curves), so the tolerance holds along the whole curve, not on average.
 *
 * One curve segment is cut into at most max_flatten_pieces pieces. A curve too large for that at
 * the tolerance asked -- a radius around 10^8 at a tolerance of 0.25 -- comes out coarser, so its
 * point count stays bounded.
 *
 * Preconditions, not checked: the points and angles are finite, the tolerance is positive and
 * finite, the radii are finite and not negative.
 *
 * The dda module rasterises curves into pixels; these functions give vertices, for wide lines
 * and filled shapes.
 */
#pragma once

#include <euler/angles/angle.hh>
#include <euler/angles/angle_ops.hh>
#include <euler/coordinates/point2.hh>
#include <euler/coordinates/point_ops.hh>
#include <euler/geometry/point_range.hh>
#include <euler/geometry/polygon.hh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <type_traits>
#include <vector>

namespace euler::geometry {

/// @brief The most pieces one curve segment is cut into.
inline constexpr std::size_t max_flatten_pieces = 65536;

/// @brief Whether a curve through points returns to its first point.
enum class closed : bool { no, yes };

namespace detail {

// The pieces that keep a curve within `tolerance` of its chords over a parameter interval
// `span` long, where `bound` bounds the length of its second derivative: the chord of a piece
// h long strays at most h^2 / 8 * bound from the curve.
template<typename T>
std::size_t flatten_pieces(T bound, T span, T tolerance) {
    const T n = std::ceil(span * std::sqrt(bound / (T(8) * tolerance)));
    if (!(n > T(1))) {
        return 1;                       // straight, a point, or not a number
    }
    if (!(n < static_cast<T>(max_flatten_pieces))) {
        return max_flatten_pieces;
    }
    return static_cast<std::size_t>(n);
}

template<typename T>
T distance(const point2<T>& a, const point2<T>& b) {
    return std::hypot(b.x - a.x, b.y - a.y);
}

// Appends the cubic Bézier p0 c0 c1 p1 to `out`, p0 only when `with_start`.
template<typename T>
void append_cubic(std::vector<point2<T>>& out, const point2<T>& p0, const point2<T>& c0,
                  const point2<T>& c1, const point2<T>& p1, T tolerance, bool with_start) {
    // |B''| <= 6 max(|p0 - 2 c0 + c1|, |c0 - 2 c1 + p1|)
    const T bend = std::max(std::hypot(p0.x - T(2) * c0.x + c1.x, p0.y - T(2) * c0.y + c1.y),
                            std::hypot(c0.x - T(2) * c1.x + p1.x, c0.y - T(2) * c1.y + p1.y));
    const std::size_t n = flatten_pieces(T(6) * bend, T(1), tolerance);
    if (with_start) {
        out.push_back(p0);
    }
    for (std::size_t i = 1; i < n; ++i) {
        const T t = static_cast<T>(i) / static_cast<T>(n);
        const T s = T(1) - t;
        const T a = s * s * s;
        const T b = T(3) * s * s * t;
        const T c = T(3) * s * t * t;
        const T d = t * t * t;
        out.push_back({a * p0.x + b * c0.x + c * c1.x + d * p1.x, a * p0.y + b * c0.y + c * c1.y + d * p1.y});
    }
    out.push_back(p1);
}

} // namespace detail

/**
 * @brief The quadratic Bézier curve from @p p0 to @p p1 pulled towards @p c, as a polyline
 *        within @p tolerance; both ends included.
 */
template<typename T>
std::vector<point2<T>> quadratic_bezier(const point2<T>& p0, const point2<T>& c, const point2<T>& p1, T tolerance) {
    static_assert(std::is_floating_point_v<T>, "quadratic_bezier needs floating-point points");
    // |B''| = 2 |p0 - 2 c + p1|
    const T bend = std::hypot(p0.x - T(2) * c.x + p1.x, p0.y - T(2) * c.y + p1.y);
    const std::size_t n = detail::flatten_pieces(T(2) * bend, T(1), tolerance);
    std::vector<point2<T>> out;
    out.reserve(n + 1);
    out.push_back(p0);
    for (std::size_t i = 1; i < n; ++i) {
        const T t = static_cast<T>(i) / static_cast<T>(n);
        const T s = T(1) - t;
        out.push_back({s * s * p0.x + T(2) * s * t * c.x + t * t * p1.x,
                       s * s * p0.y + T(2) * s * t * c.y + t * t * p1.y});
    }
    out.push_back(p1);
    return out;
}

/**
 * @brief The cubic Bézier curve from @p p0 to @p p1 with control points @p c0 and @p c1, as a
 *        polyline within @p tolerance; both ends included.
 */
template<typename T>
std::vector<point2<T>> cubic_bezier(const point2<T>& p0, const point2<T>& c0, const point2<T>& c1,
                                    const point2<T>& p1, T tolerance) {
    static_assert(std::is_floating_point_v<T>, "cubic_bezier needs floating-point points");
    std::vector<point2<T>> out;
    detail::append_cubic(out, p0, c0, c1, p1, tolerance, true);
    return out;
}

/**
 * @brief The centripetal Catmull-Rom spline through @p through, as a polyline within
 *        @p tolerance.
 *
 * The spline passes through every point; centripetal (alpha 0.5), so points close together make
 * no cusps or loops. Points repeated in a row count once. Open, the polyline runs from the first
 * point to the last, and the end pieces are shaped as if each end's neighbour were mirrored
 * through it. Closed, the spline also runs from the last point back to the first, which the
 * polyline does not repeat: draw it closed. Fewer than two distinct points come back with the
 * repeats dropped -- one point, or none -- and two closed points as those two, a straight line
 * there and back.
 */
template<point2_range Through>
std::vector<point2<point2_range_coordinate_t<Through>>> catmull_rom(const Through& points, closed shape,
                                                                    point2_range_coordinate_t<Through> tolerance) {
    using T = point2_range_coordinate_t<Through>;
    static_assert(std::is_floating_point_v<T>, "catmull_rom needs floating-point points");
    const auto through = detail::as_span(points);
    std::vector<point2<T>> pts;
    pts.reserve(through.size());
    for (const point2<T>& p : through) {
        if (pts.empty() || !(p == pts.back())) {
            pts.push_back(p);
        }
    }
    if (shape == closed::yes) {
        while (pts.size() > 1 && pts.back() == pts.front()) {
            pts.pop_back();
        }
    }
    const std::size_t n = pts.size();
    if (n < 2 || (shape == closed::yes && n == 2)) {
        return pts;
    }
    const bool loop = shape == closed::yes;
    const auto count = static_cast<std::ptrdiff_t>(n);
    // The point at `i`: around the loop, or past an open end its neighbour mirrored through it.
    const auto at = [&](std::ptrdiff_t i) -> point2<T> {
        if (loop) {
            return pts[static_cast<std::size_t>((i % count + count) % count)];
        }
        if (i < 0) {
            return {T(2) * pts[0].x - pts[1].x, T(2) * pts[0].y - pts[1].y};
        }
        if (i >= count) {
            return {T(2) * pts[n - 1].x - pts[n - 2].x, T(2) * pts[n - 1].y - pts[n - 2].y};
        }
        return pts[static_cast<std::size_t>(i)];
    };

    std::vector<point2<T>> out;
    const std::ptrdiff_t segments = loop ? count : count - 1;
    for (std::ptrdiff_t s = 0; s < segments; ++s) {
        const point2<T> p0 = at(s - 1);
        const point2<T> p1 = at(s);
        const point2<T> p2 = at(s + 1);
        const point2<T> p3 = at(s + 2);
        // The knot intervals: the square roots of the chord lengths.
        const T d0 = std::sqrt(detail::distance(p0, p1));
        const T d1 = std::sqrt(detail::distance(p1, p2));
        const T d2 = std::sqrt(detail::distance(p2, p3));
        // The tangents at p1 and p2 (Barry and Goldman), in this segment's own parameter.
        const T m1x = d1 * ((p1.x - p0.x) / d0 - (p2.x - p0.x) / (d0 + d1) + (p2.x - p1.x) / d1);
        const T m1y = d1 * ((p1.y - p0.y) / d0 - (p2.y - p0.y) / (d0 + d1) + (p2.y - p1.y) / d1);
        const T m2x = d1 * ((p2.x - p1.x) / d1 - (p3.x - p1.x) / (d1 + d2) + (p3.x - p2.x) / d2);
        const T m2y = d1 * ((p2.y - p1.y) / d1 - (p3.y - p1.y) / (d1 + d2) + (p3.y - p2.y) / d2);
        const point2<T> c0{p1.x + m1x / T(3), p1.y + m1y / T(3)};
        const point2<T> c1{p2.x - m2x / T(3), p2.y - m2y / T(3)};
        detail::append_cubic(out, p1, c0, c1, p2, tolerance, s == 0);
    }
    if (loop) {
        out.pop_back();                 // the first point again
    }
    return out;
}

/**
 * @brief The arc of the circle round @p centre of radius @p radius from angle @p from to angle
 *        @p to, as a polyline within @p tolerance; both ends included.
 *
 * An angle is measured from +x towards +y, so with y down on a screen the arc runs clockwise when
 * @p to is the larger. The sweep may be any size, either way; a sweep past a whole turn goes over
 * itself.
 */
template<typename T, typename FromUnit, typename ToUnit>
std::vector<point2<T>> arc(const point2<T>& centre, T radius, const angle<T, FromUnit>& from,
                           const angle<T, ToUnit>& to, T tolerance) {
    static_assert(std::is_floating_point_v<T>, "arc needs floating-point points");
    const T a0 = to_radians(from).value();
    const T a1 = to_radians(to).value();
    const T sweep = a1 - a0;
    // |B''| = radius
    const std::size_t n = detail::flatten_pieces(radius, std::abs(sweep), tolerance);
    std::vector<point2<T>> out;
    out.reserve(n + 1);
    // Each point is the start turned by its share of the sweep. a0 plus the share would round to
    // the spacing of a0's own floats: far from zero (a start of a million radians) the points
    // would stray from the arc and fall on each other.
    const T c0 = std::cos(a0);
    const T s0 = std::sin(a0);
    for (std::size_t i = 0; i < n; ++i) {
        const T d = sweep * static_cast<T>(i) / static_cast<T>(n);
        const T c = std::cos(d);
        const T s = std::sin(d);
        out.push_back({centre.x + radius * (c0 * c - s0 * s), centre.y + radius * (s0 * c + c0 * s)});
    }
    out.push_back({centre.x + radius * std::cos(a1), centre.y + radius * std::sin(a1)});
    return out;
}

/**
 * @brief The ellipse round @p centre with radii @p rx along x and @p ry along y, as a closed
 *        polyline within @p tolerance.
 *
 * It starts at angle 0, (centre.x + rx, centre.y), and turns from +x towards +y; the first point
 * is not repeated, so draw it closed. The ends of both axes are points, and the polygon is simple:
 * a point that rounding to T would put on an axis, or on the point before it, is left out -- it
 * lies less than a float step from where it would be, and in would fold the outline back on
 * itself. An ellipse too thin to keep three points that way -- a radius of zero, or one a float
 * step or so from it at the centre's coordinates -- comes back as its long axis, two points: from
 * angle 0 to angle pi, or from pi/2 to 3pi/2 when @p ry is the larger. Filled it covers nothing.
 */
template<typename T>
std::vector<point2<T>> ellipse(const point2<T>& centre, T rx, T ry, T tolerance) {
    static_assert(std::is_floating_point_v<T>, "ellipse needs floating-point points");
    const T turn = T(2) * std::numbers::pi_v<T>;
    // |B''| <= max(rx, ry). A multiple of four pieces, so that the ends of both axes are points.
    const std::size_t pieces = std::max<std::size_t>(4, detail::flatten_pieces(std::max(rx, ry), turn, tolerance));
    const std::size_t n = (pieces + 3) / 4 * 4;
    // A point is kept only where rounding left it strictly on its own side of each axis -- the
    // end of an axis on that axis, off the centre -- and apart from the point before. Then each
    // quarter keeps to its own quadrant, running one way in x and one way in y, and the outline
    // meets itself nowhere. What is left out lies within a float step of the axis, next to an end
    // that is kept.
    const auto on_side = [](T v, T axis, int side) { return side == 0 || (side > 0 ? axis < v : v < axis); };
    std::vector<point2<T>> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const T a = turn * static_cast<T>(i) / static_cast<T>(n);
        const point2<T> p{centre.x + rx * std::cos(a), centre.y + ry * std::sin(a)};
        const std::size_t quarters = 4 * i;             // quarter turns, n times over
        const int side_x = quarters < n || quarters > 3 * n ? 1 : (quarters == n || quarters == 3 * n ? 0 : -1);
        const int side_y = quarters == 0 || quarters == 2 * n ? 0 : (quarters < 2 * n ? 1 : -1);
        if (on_side(p.x, centre.x, side_x) && on_side(p.y, centre.y, side_y) && (out.empty() || !(out.back() == p))) {
            out.push_back(p);
        }
    }
    if (out.size() < 3) {
        if (rx >= ry) {
            return {{centre.x + rx, centre.y}, {centre.x - rx, centre.y}};
        }
        return {{centre.x, centre.y + ry}, {centre.x, centre.y - ry}};
    }
    return out;
}

} // namespace euler::geometry
