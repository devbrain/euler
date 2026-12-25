/**
 * @file dda_math.hh
 * @brief Math functions wrapper for DDA module using Euler math library
 * @ingroup DDAModule
 */
#pragma once

#include <euler/math/basic.hh>
#include <euler/math/trigonometry.hh>
#include <euler/coordinates/point2.hh>
#include <euler/vector/vector.hh>
#include <euler/vector/vector_ops.hh>
#include <cstdint>

namespace euler::dda {

// Import all math functions from euler namespace
using euler::abs;
using euler::sqrt;
using euler::sin;
using euler::cos;
using euler::tan;
using euler::asin;
using euler::acos;
using euler::atan;
using euler::atan2;
using euler::floor;
using euler::ceil;
using euler::round;
using euler::pow;
using euler::min;
using euler::max;
using euler::clamp;

// Import vector operations from euler namespace
using euler::length;
using euler::dot;
using euler::normalize;

// Helper functions for point2 (since euler vector ops work on vectors)
template<typename T>
inline T length(const point2<T>& p) {
    return length(vec2<T>(p.x, p.y));
}

template<typename T>
inline T length_squared(const point2<T>& p) {
    vec2<T> v(p.x, p.y);
    return dot(v, v);
}

// 2D cross product (returns scalar z-component)
template<typename T>
inline T cross_2d(const vec2<T>& a, const vec2<T>& b) {
    return a[0] * b[1] - a[1] * b[0];
}

template<typename T>
inline T cross_2d(const point2<T>& a, const point2<T>& b) {
    return a.x * b.y - a.y * b.x;
}

// Perpendicular vector (rotate 90 degrees counter-clockwise)
template<typename T>
inline vec2<T> perp(const vec2<T>& v) {
    return vec2<T>(-v[1], v[0]);
}

// Note: distance and distance_squared are already defined in euler/coordinates/point_ops.hh

namespace detail {

/**
 * @brief Unsigned 128-bit number as two 64-bit halves
 *
 * Just enough for exact comparisons of 64 x 64-bit products, which the conic rasterizers need for large axes.
 */
struct wide_uint {
    std::uint64_t high;
    std::uint64_t low;
};

/// The exact product u * v
constexpr wide_uint multiply_wide(std::uint64_t u, std::uint64_t v) noexcept {
    constexpr std::uint64_t half_mask = 0xffffffffu;
    const std::uint64_t u_low = u & half_mask;
    const std::uint64_t u_high = u >> 32;
    const std::uint64_t v_low = v & half_mask;
    const std::uint64_t v_high = v >> 32;
    const std::uint64_t low_low = u_low * v_low;
    const std::uint64_t low_high = u_low * v_high;
    const std::uint64_t high_low = u_high * v_low;
    const std::uint64_t middle = (low_low >> 32) + (low_high & half_mask) + (high_low & half_mask);
    return {u_high * v_high + (low_high >> 32) + (high_low >> 32) + (middle >> 32),
            (middle << 32) | (low_low & half_mask)};
}

constexpr bool operator<(wide_uint lhs, wide_uint rhs) noexcept {
    return lhs.high < rhs.high || (lhs.high == rhs.high && lhs.low < rhs.low);
}

/// |value| as an unsigned 64-bit number; exact for every int, the most negative one included
constexpr std::uint64_t magnitude(int value) noexcept {
    return value < 0 ? static_cast<std::uint64_t>(-static_cast<std::int64_t>(value))
                     : static_cast<std::uint64_t>(value);
}

} // namespace detail

} // namespace euler::dda