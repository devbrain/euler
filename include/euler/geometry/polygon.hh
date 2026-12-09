/**
 * @file polygon.hh
 * @brief Polygons: signed area, convexity, simplicity and triangulation
 * @ingroup GeometryModule
 *
 * A polygon is its vertices in order, the last joined back to the first and not repeated: any
 * point2_range (a vector, array or span of point2<T>). Either winding is accepted. It is simple when its edges meet only where adjacent edges share their
 * corner: no edge crosses or touches another, none folds back along the one before, and none has
 * zero length.
 *
 * The tests rest on the orientation of three points. For float points it is computed in double,
 * and is exact while each coordinate difference fits in 26 bits -- whole pixels, halves and
 * quarters on any screen; otherwise it can err only for points far closer to a line than float
 * coordinates themselves can tell. For double points it is computed in long double, which is
 * wider than double only where the platform makes it so (not with MSVC, nor on Apple ARM).
 */
#pragma once

#include <euler/coordinates/point2.hh>
#include <euler/coordinates/point_ops.hh>
#include <euler/core/error.hh>
#include <euler/geometry/point_range.hh>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace euler::geometry {

namespace detail {

template<typename T>
using wide_t = std::conditional_t<(sizeof(T) < sizeof(double)), double, long double>;

// Twice the signed area of the triangle a b c: positive when c lies to the left of a -> b, that
// is when a b c turns from +x towards +y.
template<typename T>
wide_t<T> orient(const point2<T>& a, const point2<T>& b, const point2<T>& c) {
    using W = wide_t<T>;
    return (W(b.x) - W(a.x)) * (W(c.y) - W(a.y)) - (W(b.y) - W(a.y)) * (W(c.x) - W(a.x));
}

// The dot product of b - a and d - c.
template<typename T>
wide_t<T> dot_edges(const point2<T>& a, const point2<T>& b, const point2<T>& c, const point2<T>& d) {
    using W = wide_t<T>;
    return (W(b.x) - W(a.x)) * (W(d.x) - W(c.x)) + (W(b.y) - W(a.y)) * (W(d.y) - W(c.y));
}

template<typename W>
int sign_of(W v) {
    return (v > W(0)) - (v < W(0));
}

// Whether p, on the line through a and b, lies on the segment a b, its ends included.
template<typename T>
bool within(const point2<T>& a, const point2<T>& b, const point2<T>& p) {
    return std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= p.y
           && p.y <= std::max(a.y, b.y);
}

// Whether the segments a b and c d, their ends included, share a point.
template<typename T>
bool segments_meet(const point2<T>& a, const point2<T>& b, const point2<T>& c, const point2<T>& d) {
    const int o1 = sign_of(orient(a, b, c));
    const int o2 = sign_of(orient(a, b, d));
    const int o3 = sign_of(orient(c, d, a));
    const int o4 = sign_of(orient(c, d, b));
    if (o1 != o2 && o3 != o4) {
        return true;
    }
    return (o1 == 0 && within(a, b, c)) || (o2 == 0 && within(a, b, d)) || (o3 == 0 && within(c, d, a))
           || (o4 == 0 && within(c, d, b));
}

// Twice the signed area of `polygon`, as a fan from its first vertex.
template<typename T>
wide_t<T> twice_area(std::span<const point2<T>> polygon) {
    wide_t<T> sum = 0;
    for (std::size_t i = 1; i + 1 < polygon.size(); ++i) {
        sum += orient(polygon[0], polygon[i], polygon[i + 1]);
    }
    return sum;
}

} // namespace detail

/// @brief The type of an area of points with coordinates of type T: T itself, or double for
///        whole numbers, whose areas can be halves.
template<typename T>
using area_t = std::conditional_t<std::is_floating_point_v<T>, T, double>;

/**
 * @brief The signed area of @p polygon: positive when its vertices turn from +x towards +y
 *        (clockwise on a screen with y down), negative the other way, zero with fewer than three.
 */
template<point2_range Polygon>
area_t<point2_range_coordinate_t<Polygon>> signed_area(const Polygon& polygon) {
    using A = area_t<point2_range_coordinate_t<Polygon>>;
    return static_cast<A>(detail::twice_area(detail::as_span(polygon)) / 2);
}

/**
 * @brief Whether @p polygon is convex: at least three vertices, an area, every corner turning the
 *        same way or going straight on, and once round.
 *
 * A convex polygon is simple. A corner that folds back, a zero-length edge, or a star that turns
 * the same way at every corner but goes round more than once, is not convex.
 */
template<point2_range Polygon>
bool is_convex(const Polygon& points) {
    using T = point2_range_coordinate_t<Polygon>;
    const auto polygon = detail::as_span(points);
    const std::size_t n = polygon.size();
    if (n < 3) {
        return false;
    }
    int turn = 0;
    // A convex polygon's edges change direction along x twice, and along y twice, going round.
    int x_flips = 0;
    int y_flips = 0;
    int first_x = 0;
    int last_x = 0;
    int first_y = 0;
    int last_y = 0;
    const auto flip = [](int s, int& first, int& last, int& flips) {
        if (s == 0) {
            return;
        }
        if (last != 0 && s != last) {
            ++flips;
        }
        if (first == 0) {
            first = s;
        }
        last = s;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const point2<T>& a = polygon[i];
        const point2<T>& b = polygon[(i + 1) % n];
        const point2<T>& c = polygon[(i + 2) % n];
        if (a == b) {
            return false;
        }
        flip(detail::sign_of(b.x - a.x), first_x, last_x, x_flips);
        flip(detail::sign_of(b.y - a.y), first_y, last_y, y_flips);
        const int s = detail::sign_of(detail::orient(a, b, c));
        if (s == 0) {
            if (detail::dot_edges(a, b, b, c) < 0) {
                return false;           // folds back
            }
            continue;
        }
        if (turn == 0) {
            turn = s;
        } else if (s != turn) {
            return false;
        }
    }
    if (first_x != 0 && last_x != first_x) {
        ++x_flips;
    }
    if (first_y != 0 && last_y != first_y) {
        ++y_flips;
    }
    return turn != 0 && x_flips <= 2 && y_flips <= 2;
}

/**
 * @brief Whether @p polygon is simple: at least three vertices, no zero-length edge, adjacent
 *        edges meeting only at their shared corner, other edges not meeting at all.
 *
 * Tests every pair of edges: O(n^2).
 */
template<point2_range Polygon>
bool is_simple(const Polygon& points) {
    using T = point2_range_coordinate_t<Polygon>;
    const auto polygon = detail::as_span(points);
    const std::size_t n = polygon.size();
    if (n < 3) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (polygon[i] == polygon[(i + 1) % n]) {
            return false;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        const point2<T>& a = polygon[i];
        const point2<T>& b = polygon[(i + 1) % n];
        for (std::size_t j = i + 1; j < n; ++j) {
            const point2<T>& c = polygon[j];
            const point2<T>& d = polygon[(j + 1) % n];
            if (j == i + 1) {
                // a b then b d: they share b; d must not fold back along a b.
                if (detail::orient(a, b, d) == 0 && detail::dot_edges(a, b, c, d) < 0) {
                    return false;
                }
                continue;
            }
            if (i == 0 && j == n - 1) {
                // c a then a b: they share a; b must not fold back along c a.
                if (detail::orient(c, d, b) == 0 && detail::dot_edges(c, d, a, b) < 0) {
                    return false;
                }
                continue;
            }
            if (detail::segments_meet(a, b, c, d)) {
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief Triangles covering @p polygon: indices into it, three a triangle, each turning the way
 *        the polygon does.
 *
 * A convex polygon is a fan from its first vertex, less the triangles with no area; any other is
 * cut by ear clipping, in which a vertex going straight on between its neighbours is a corner too.
 * Either way no vertex a triangle has lies on another triangle's edge: there are no T-junctions,
 * which a rasteriser rounding the vertices could open into cracks. @p polygon must be simple
 * (is_simple(), or is_convex()); of one that is not, the triangles are unspecified. Fewer than
 * three vertices, or no area, give none. O(n^2) in the vertices.
 *
 * @tparam Index the index type, as the renderer takes it: it must hold every index of
 *         @p polygon (checked by EULER_CHECK)
 */
template<typename Index = std::size_t, point2_range Polygon>
std::vector<Index> triangulate(const Polygon& points) {
    static_assert(std::is_integral_v<Index>, "triangulate needs an integral index type");
    using T = point2_range_coordinate_t<Polygon>;
    const auto polygon = detail::as_span(points);
    std::vector<Index> out;
    const std::size_t n = polygon.size();
    if (n < 3) {
        return out;
    }
    EULER_CHECK(n - 1 <= static_cast<std::make_unsigned_t<Index>>(std::numeric_limits<Index>::max()),
                error_code::invalid_size, "triangulate: ", n, " vertices are too many for the index type");
    const int winding = detail::sign_of(detail::twice_area(polygon));
    if (winding == 0) {
        return out;
    }
    const auto emit = [&](std::size_t a, std::size_t b, std::size_t c) {
        out.push_back(static_cast<Index>(a));
        out.push_back(static_cast<Index>(b));
        out.push_back(static_cast<Index>(c));
    };
    if (is_convex(polygon)) {
        out.reserve(3 * (n - 2));
        for (std::size_t i = 1; i + 1 < n; ++i) {
            if (detail::orient(polygon[0], polygon[i], polygon[i + 1]) != 0) {
                emit(0, i, i + 1);
            }
        }
        return out;
    }

    out.reserve(3 * (n - 2));
    std::vector<std::size_t> prev(n);
    std::vector<std::size_t> next(n);
    for (std::size_t i = 0; i < n; ++i) {
        prev[i] = (i + n - 1) % n;
        next[i] = (i + 1) % n;
    }
    // How the corner at i turns: > 0 the polygon's way (convex), < 0 the other (reflex),
    // 0 straight on.
    const auto turn = [&](std::size_t i) {
        return detail::sign_of(detail::orient(polygon[prev[i]], polygon[i], polygon[next[i]])) * winding;
    };
    // Whether the convex corner at i is an ear: no other corner inside its triangle or on its
    // edges. Only a reflex or straight corner can be, if any is; testing them on the edges too
    // keeps every cut a diagonal no vertex lies on.
    const auto is_ear = [&](std::size_t i) {
        const point2<T>& a = polygon[prev[i]];
        const point2<T>& b = polygon[i];
        const point2<T>& c = polygon[next[i]];
        for (std::size_t j = next[next[i]]; j != prev[i]; j = next[j]) {
            if (turn(j) > 0) {
                continue;
            }
            const point2<T>& q = polygon[j];
            if (detail::sign_of(detail::orient(a, b, q)) * winding >= 0
                && detail::sign_of(detail::orient(b, c, q)) * winding >= 0
                && detail::sign_of(detail::orient(c, a, q)) * winding >= 0) {
                return false;
            }
        }
        return true;
    };
    const auto unlink = [&](std::size_t i) {
        next[prev[i]] = next[i];
        prev[next[i]] = prev[i];
    };

    // A corner going straight on is never cut: it stays a corner of the triangles either side,
    // as dropping it would leave it on the edge of the triangle across it, a T-junction.
    std::size_t remaining = n;
    std::size_t i = 0;
    std::size_t tried = 0;              // corners looked at since the last one was cut
    while (remaining > 3) {
        if (turn(i) > 0 && is_ear(i)) {
            emit(prev[i], i, next[i]);
        } else if (++tried <= remaining) {
            i = next[i];
            continue;
        } else {
            // A whole round without an ear: only rounding does that to a simple polygon. Cut a
            // convex corner anyway, so the clipping ends.
            std::size_t j = i;
            while (turn(j) <= 0) {
                j = next[j];
                if (j == i) {
                    return out;
                }
            }
            i = j;
            emit(prev[i], i, next[i]);
        }
        // The cut changes only the corners either side of it: look again from the one before, so
        // that where ears are few (a spiral) the next is found at once rather than a round later.
        const std::size_t before = prev[i];
        unlink(i);
        --remaining;
        tried = 0;
        i = before;
    }
    if (turn(i) != 0) {
        emit(prev[i], i, next[i]);
    }
    return out;
}

} // namespace euler::geometry
