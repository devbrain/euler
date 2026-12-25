/**
 * @file arc_range.hh
 * @brief The angular range of an arc, shared by the circle and ellipse arc iterators
 * @ingroup DDAModule
 */
#pragma once

#include <euler/angles/angle.hh>
#include <euler/angles/angle_ops.hh>
#include <euler/core/types.hh>
#include <cmath>
#include <limits>
#include <type_traits>

namespace euler::dda {

/**
 * @brief The angular range of an arc
 * @tparam T Floating-point type of the angles
 *
 * Made once from the arc's start and end angles; angles are counter-clockwise from the +x axis towards +y, in
 * radians. A raw number is taken as radians, an euler angle (degree<T>, radian<T>) is converted. Both bounds
 * are normalised into [0, 2π). When end - start, before normalising, is at least a full turn (allowing for the
 * rounding of angles converted to radians), the arc covers every angle. Otherwise it covers start..end, both
 * included, and wraps through 0 when the normalised start is past the normalised end. A default-made range
 * is the full turn.
 */
template<typename T>
class arc_range {
    static_assert(std::is_floating_point_v<T>, "Arc angles need a floating-point type");

    T start_;
    T end_;
    bool full_;

    template<typename Angle>
    static T radians(const Angle& value) noexcept {
        if constexpr (std::is_same_v<Angle, T>) {
            return value;
        } else if constexpr (std::is_arithmetic_v<Angle>) {
            return static_cast<T>(value);
        } else {
            return static_cast<T>(to_radians(value));
        }
    }

    static T normalised(T value) noexcept {
        value = std::fmod(value, constants<T>::two_pi);
        if (value < 0) {
            value += constants<T>::two_pi;
        }
        // A tiny negative angle can round up to a full turn
        return value < constants<T>::two_pi ? value : T(0);
    }

public:
    /// The full turn
    arc_range() noexcept : start_(0), end_(0), full_(true) {}

    /**
     * @brief The range from start to end
     * @param start Start angle: a number in radians or an euler angle
     * @param end End angle, of the same type as start
     */
    template<typename Angle>
    arc_range(const Angle& start, const Angle& end) noexcept : start_(0), end_(0), full_(false) {
        const T first = radians(start);
        const T last = radians(end);
        const T largest = std::fmax(std::fmax(std::fabs(first), std::fabs(last)), constants<T>::two_pi);
        full_ = last - first >= constants<T>::two_pi - 4 * std::numeric_limits<T>::epsilon() * largest;
        start_ = normalised(first);
        end_ = normalised(last);
    }

    /// The normalised start angle, in [0, 2π)
    T start_angle() const noexcept { return start_; }

    /// The normalised end angle, in [0, 2π)
    T end_angle() const noexcept { return end_; }

    /// Whether the arc covers every angle
    bool is_full() const noexcept { return full_; }

    /// Whether the arc covers an angle in [0, 2π]
    bool contains(T angle) const noexcept {
        if (full_) {
            return true;
        }
        if (start_ <= end_) {
            return angle >= start_ && angle <= end_;
        }
        return angle >= start_ || angle <= end_;
    }
};

} // namespace euler::dda
