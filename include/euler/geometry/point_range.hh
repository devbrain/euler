/**
 * @file point_range.hh
 * @brief The point sequences the geometry functions take
 * @ingroup GeometryModule
 */
#pragma once

#include <euler/coordinates/point2.hh>

#include <ranges>
#include <span>
#include <type_traits>

namespace euler::geometry {

namespace detail {

template<typename P>
struct is_point2 : std::false_type {};

template<typename T>
struct is_point2<point2<T>> : std::true_type {};

} // namespace detail

/**
 * @brief Points one after another in memory: a std::vector, std::array, std::span (of const
 *        points or not) or built-in array of point2<T>.
 */
template<typename R>
concept point2_range = std::ranges::contiguous_range<R> && std::ranges::sized_range<R>
                       && detail::is_point2<std::ranges::range_value_t<R>>::value;

/// @brief The coordinate type T of the point2<T> of a point2_range.
template<point2_range R>
using point2_range_coordinate_t = typename std::ranges::range_value_t<R>::value_type;

namespace detail {

// The points of @p points as a span of const points.
template<point2_range R>
std::span<const point2<point2_range_coordinate_t<R>>> as_span(const R& points) {
    return {std::ranges::data(points), std::ranges::size(points)};
}

} // namespace detail

} // namespace euler::geometry
