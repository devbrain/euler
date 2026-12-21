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

} // namespace euler::dda