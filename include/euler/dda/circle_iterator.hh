/**
 * @file circle_iterator.hh
 * @brief Circle rasterization using midpoint algorithm
 * @ingroup DDAModule
 * 
 * This header provides efficient circle rasterization using the midpoint
 * circle algorithm (also known as Bresenham's circle algorithm). The
 * algorithm exploits 8-way symmetry to minimize calculations.
 * 
 * @section features Features
 * - Exact integer rules for every int radius, without overflow
 * - 8-way symmetry for the outline
 * - Outline and filled circles agree: each row of the fill reaches the outline's outermost pixels in that row
 * - O(1) functions for single rows and columns (circle_row_half_width, circle_row_outline, circle_octant_y),
 *   so clipped drawing need not walk the part outside the clip
 * - Subpixel center positioning with proper rounding
 * 
 * @section algorithm Algorithm
 * A pixel belongs to the filled circle when the midpoint of its edge facing the centre lies inside the circle
 * (circle_contains). The outline is the set of the filled circle's pixels that have a 4-neighbour outside it,
 * which is exactly Bresenham's circle: in the octant from (0, radius) to the diagonal, column dx holds the
 * pixel with the largest dy such that dx² + dy² - dy < radius², and the other octants mirror it.
 * 
 * @section usage Usage
 * @code
 * // Draw circle outline
 * for (auto pixel : circle_pixels(center, radius)) {
 *     draw_pixel(pixel.pos);
 * }
 * 
 * // Draw filled circle
 * auto filled = make_filled_circle_iterator(center, radius);
 * while (filled != filled_circle_iterator<float>::end()) {
 *     auto span = *filled;
 *     draw_horizontal_line(span.y, span.x_start, span.x_end);
 *     ++filled;
 * }
 * @endcode
 * 
 * @see ellipse_iterator.hh for elliptical shapes
 * @see arc_iterator.hh for partial circles
 */
#pragma once

#include <euler/dda/dda_traits.hh>
#include <euler/dda/dda_math.hh>
#include <euler/dda/arc_range.hh>
#include <euler/coordinates/point2.hh>
#include <euler/coordinates/point_ops.hh>
#include <euler/angles/angle.hh>
#include <euler/angles/angle_ops.hh>
#include <euler/math/trigonometry.hh>
#include <euler/core/types.hh>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace euler::dda {

namespace detail {

/// Membership of the pixel (x, y) in the filled circle, for magnitudes x, y >= 0; see circle_contains
constexpr bool circle_holds(std::uint64_t radius, std::uint64_t x, std::uint64_t y) noexcept {
    if (x > radius || y > radius) {
        return false;
    }
    if (radius == 0) {
        return true;
    }
    // Below 2^63 for every int radius, so no step overflows
    return x * x + y * y - (x > y ? x : y) < radius * radius;
}

/**
 * The half-width of the filled circle's row y (0 <= y <= radius) from floating-point square roots: at most
 * one pixel away from the exact one, for every int radius. Past the diagonal (w >= y) the rule is
 * w² - w < r² - y², before it w² < r² - y² + y.
 */
inline std::uint64_t circle_row_estimate(std::uint64_t radius, std::uint64_t y) noexcept {
    const double room = static_cast<double>((radius - y) * (radius + y));
    const double past_diagonal = 0.5 + std::sqrt(room + 0.25);
    const double before_diagonal = std::sqrt(room + static_cast<double>(y));
    const double estimate = past_diagonal >= static_cast<double>(y)
                                ? past_diagonal : std::fmin(before_diagonal, static_cast<double>(y));
    const auto w = static_cast<std::uint64_t>(estimate);
    return w < radius ? w : radius;
}

} // namespace detail

/**
 * @brief Whether a pixel belongs to the filled circle
 * @param radius Radius in pixels
 * @param dx Column of the pixel, relative to the centre
 * @param dy Row of the pixel, relative to the centre
 *
 * A pixel belongs when the midpoint of its edge facing the centre, horizontally or vertically, lies strictly
 * inside the circle: dx² + dy² - max(|dx|, |dy|) < radius². For radius 0 only the centre belongs; for a
 * negative radius nothing does. The outline is the set of these pixels that have a 4-neighbour outside the
 * set; it is the pixel set of Bresenham's circle with the decision variable 3 - 2·radius. Exact for every
 * int argument.
 */
constexpr bool circle_contains(int radius, int dx, int dy) noexcept {
    return radius >= 0 && detail::circle_holds(static_cast<std::uint64_t>(radius),
                                               detail::magnitude(dx), detail::magnitude(dy));
}

/**
 * @brief Half-width of a row of the filled circle
 * @param radius Radius in pixels
 * @param dy Row, relative to the centre
 * @return w such that the row covers dx = -w..w; -1 when the row is empty (|dy| > radius or radius < 0)
 *
 * The outline's leftmost and rightmost pixels in the row are -w and w, so a fill drawn with these rows covers
 * the outline. O(1) and exact for every int argument.
 */
inline int circle_row_half_width(int radius, int dy) noexcept {
    if (radius < 0) {
        return -1;
    }
    const auto r = static_cast<std::uint64_t>(radius);
    const std::uint64_t y = detail::magnitude(dy);
    if (y > r) {
        return -1;
    }
    // Start within a pixel of the answer, then settle on the exact rule; (0, dy) always belongs
    auto w = detail::circle_row_estimate(r, y);
    while (w < r && detail::circle_holds(r, w + 1, y)) {
        ++w;
    }
    while (!detail::circle_holds(r, w, y)) {
        --w;
    }
    return static_cast<int>(w);
}

/**
 * @brief The outline's pixels in a row of the circle
 * @param radius Radius in pixels
 * @param dy Row, relative to the centre
 * @return {dy, first, last}: the outline's pixels in the row with dx >= 0 are dx = first..last, and the others
 *         are their mirror image -last..-first (the two runs meet when first is 0). Empty (first > last) when
 *         the row is outside the circle.
 *
 * O(1) and exact for every int argument.
 */
inline span circle_row_outline(int radius, int dy) noexcept {
    const int last = circle_row_half_width(radius, dy);
    if (last < 0) {
        return {dy, 0, -1};
    }
    // The row next further from the centre ends where this row's run begins
    const std::uint64_t y = detail::magnitude(dy);
    const int outer = y < static_cast<std::uint64_t>(radius)
                          ? circle_row_half_width(radius, static_cast<int>(y + 1)) : -1;
    return {dy, outer + 1 < last ? outer + 1 : last, last};
}

/**
 * @brief Last column of the circle outline's flat octant
 * @param radius Radius in pixels
 * @return The last column of the octant from (0, radius) to the diagonal dx = dy; -1 for a negative radius
 *
 * The octant holds the columns dx = 0..circle_octant_last_x(radius), each with exactly one outline pixel
 * (dx, circle_octant_y(radius, dx)), where dx <= dy; the other seven octants are its mirror images. This is
 * the largest dx with (dx, dx) inside the circle. O(1) and exact for every int argument.
 */
inline int circle_octant_last_x(int radius) noexcept {
    if (radius < 0) {
        return -1;
    }
    const auto r = static_cast<std::uint64_t>(radius);
    // The octant ends at the last diagonal pixel inside the circle, next to radius / sqrt(2); (0, 0) belongs
    auto x = static_cast<std::uint64_t>(static_cast<double>(r) * 0.70710678118654752);
    while (x < r && detail::circle_holds(r, x + 1, x + 1)) {
        ++x;
    }
    while (!detail::circle_holds(r, x, x)) {
        --x;
    }
    return static_cast<int>(x);
}

/**
 * @brief The outline's pixel in a column of the circle's flat octant
 * @param radius Radius in pixels
 * @param dx Column, relative to the centre; valid for 0 <= dx <= circle_octant_last_x(radius)
 * @return The outline's only dy >= dx in that column: Bresenham's choice, the largest dy with
 *         dx² + dy² - dy < radius²
 *
 * For any |dx| <= radius this is the top of the filled circle's column (by symmetry it equals
 * circle_row_half_width(radius, dx)). O(1) and exact for every int argument.
 */
inline int circle_octant_y(int radius, int dx) noexcept {
    return circle_row_half_width(radius, dx);
}

/**
 * @brief Angle of a pixel around the circle's centre, as the arc iterators test it against an arc_range
 * @tparam T Floating-point type of the result
 * @param dx Column of the pixel, relative to the centre
 * @param dy Row of the pixel, relative to the centre
 * @return atan2(dy, dx), computed in double and converted to T, moved into [0, 2π] by adding 2π to negative
 *         angles: counter-clockwise from the +x axis towards +y. A pixel just below the +x axis can round up
 *         to 2π, which only a wrapping or full arc contains.
 */
template<typename T>
T circle_pixel_angle(int dx, int dy) noexcept {
    static_assert(std::is_floating_point_v<T>, "Pixel angles need a floating-point type");
    T angle = static_cast<T>(atan2(static_cast<double>(dy), static_cast<double>(dx)));
    if (angle < 0) {
        angle += constants<T>::two_pi;
    }
    return angle;
}

/**
 * @brief Circle iterator: the outline's pixels, octant by octant
 * @tparam T Coordinate type
 *
 * Walks the flat octant column by column (see circle_octant_y) and gives each column's pixel with its mirror
 * images, every outline pixel exactly once. Can also generate arcs by specifying start and end angles: then
 * only the pixels whose angle around the centre lies in the arc are given.
 */
template<typename T>
class circle_iterator : public dda_iterator_base<circle_iterator<T>, pixel<int>, T> {
    using base = dda_iterator_base<circle_iterator<T>, pixel<int>, T>;
    
public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;
    
private:
    // Arc angles are floating-point even for integer coordinates
    using angle_type = std::conditional_t<std::is_floating_point_v<T>, T, double>;
    
    point2i center_;
    int radius_;
    int x_, y_;  // Current octant pixel, relative to the centre
    
    // The arc's angles; the full turn for a whole circle
    arc_range<angle_type> arc_;
    
    // 8-way symmetry points
    std::array<value_type, 8> octants_;
    int octant_count_;
    int octant_index_;
    
    void generate_octants() {
        octant_count_ = 0;
        octant_index_ = 0;
        
        auto add_if_valid = [this](int x, int y) {
            if (arc_.is_full() || arc_.contains(circle_pixel_angle<angle_type>(x - center_.x, y - center_.y))) {
                octants_[static_cast<size_t>(octant_count_++)].pos = {x, y};
            }
        };
        
        // 8-way symmetry with special case handling
        if (x_ == 0 && y_ == 0) {
            // Center point only (radius 0)
            add_if_valid(center_.x, center_.y);
        } else if (x_ == 0) {
            // On axes - only 4 points
            add_if_valid(center_.x, center_.y + y_);
            add_if_valid(center_.x, center_.y - y_);
            add_if_valid(center_.x + y_, center_.y);
            add_if_valid(center_.x - y_, center_.y);
        } else if (x_ == y_) {
            // On diagonal - only 4 points
            add_if_valid(center_.x + x_, center_.y + y_);
            add_if_valid(center_.x - x_, center_.y + y_);
            add_if_valid(center_.x + x_, center_.y - y_);
            add_if_valid(center_.x - x_, center_.y - y_);
        } else {
            // General case - all 8 points
            add_if_valid(center_.x + x_, center_.y + y_);
            add_if_valid(center_.x - x_, center_.y + y_);
            add_if_valid(center_.x + x_, center_.y - y_);
            add_if_valid(center_.x - x_, center_.y - y_);
            add_if_valid(center_.x + y_, center_.y + x_);
            add_if_valid(center_.x - y_, center_.y + x_);
            add_if_valid(center_.x + y_, center_.y - x_);
            add_if_valid(center_.x - y_, center_.y - x_);
        }
    }
    
    /// Moves to the octant's next column; false once the octant has ended at the diagonal
    bool next_column() {
        if (x_ >= y_) {
            return false;
        }
        ++x_;
        // The column's top is at or below the previous column's
        while (!circle_contains(radius_, x_, y_)) {
            --y_;
        }
        return x_ <= y_;
    }
    
    /// Generates the current column's pixels, skipping columns whose pixels all lie outside the arc
    void settle() {
        generate_octants();
        while (octant_count_ == 0) {
            if (!next_column()) {
                this->done_ = true;
                return;
            }
            generate_octants();
        }
    }
    
    void start() {
        octant_count_ = 0;
        octant_index_ = 0;
        if (radius_ < 0) {
            this->done_ = true;
            return;
        }
        x_ = 0;
        y_ = radius_;
        settle();
    }
    
public:
    /**
     * @brief Construct full circle iterator
     */
    circle_iterator(point2<T> center, T radius) {
        if constexpr (std::is_integral_v<T>) {
            center_ = center;
            radius_ = radius;
        } else {
            center_ = round(center);
            radius_ = static_cast<int>(round(radius));
        }
        
        start();
    }
    
    /**
     * @brief Construct arc iterator
     *
     * Gives the outline pixels whose circle_pixel_angle lies in arc_range(start_angle, end_angle).
     */
    template<typename Angle>
    circle_iterator(point2<T> center, T radius, 
                    const Angle& start_angle, const Angle& end_angle)
        : arc_(start_angle, end_angle) {
        if constexpr (std::is_integral_v<T>) {
            center_ = center;
            radius_ = radius;
        } else {
            center_ = round(center);
            radius_ = static_cast<int>(round(radius));
        }
        
        start();
    }
    
    /**
     * @brief Get current pixel
     */
    value_type operator*() const {
        return octants_[static_cast<size_t>(octant_index_)];
    }
    
    /**
     * @brief Advance to next pixel
     */
    circle_iterator& operator++() {
        if (this->done_) {
            return *this;
        }
        if (++octant_index_ < octant_count_) {
            return *this;
        }
        if (!next_column()) {
            this->done_ = true;
            return *this;
        }
        settle();
        return *this;
    }
};

/**
 * @brief Filled circle iterator using scanline approach
 * @tparam T Coordinate type
 * 
 * Generates one horizontal span per row, from the top row to the bottom one; each span reaches the outline's
 * leftmost and rightmost pixels in its row (see circle_row_half_width).
 */
template<typename T>
class filled_circle_iterator : public dda_iterator_base<filled_circle_iterator<T>, span, T> {
    using base = dda_iterator_base<filled_circle_iterator<T>, span, T>;
    
public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;
    
private:
    point2i center_;
    int radius_;
    int y_;
    span current_;
    
    void make_span() {
        const int half = circle_row_half_width(radius_, y_);
        current_ = {center_.y + y_, center_.x - half, center_.x + half};
    }
    
public:
    /**
     * @brief Construct filled circle iterator
     */
    filled_circle_iterator(point2<T> center, T radius) : y_(0), current_{0, 0, -1} {
        if constexpr (std::is_integral_v<T>) {
            center_ = center;
            radius_ = radius;
        } else {
            center_ = round(center);
            radius_ = static_cast<int>(round(radius));
        }
        
        if (radius_ < 0) {
            this->done_ = true;
            return;
        }
        y_ = -radius_;
        make_span();
    }
    
    /**
     * @brief Get current span
     */
    value_type operator*() const {
        return current_;
    }
    
    /**
     * @brief Advance to next span
     */
    filled_circle_iterator& operator++() {
        if (this->done_) {
            return *this;
        }
        if (y_ >= radius_) {
            this->done_ = true;
            return *this;
        }
        ++y_;
        make_span();
        return *this;
    }
};

/**
 * @brief Helper to create circle iterator
 */
template<typename T>
auto make_circle_iterator(point2<T> center, T radius) {
    return circle_iterator<T>(center, radius);
}

/**
 * @brief Helper to create arc iterator
 */
template<typename T, typename Angle>
auto make_arc_iterator(point2<T> center, T radius, 
                      const Angle& start, const Angle& end) {
    return circle_iterator<T>(center, radius, start, end);
}

/**
 * @brief Helper to create filled circle iterator
 */
template<typename T>
auto make_filled_circle_iterator(point2<T> center, T radius) {
    return filled_circle_iterator<T>(center, radius);
}

/**
 * @brief Range wrapper for circle pixels
 */
template<typename T>
class circle_range {
    point2<T> center_;
    T radius_;
    
public:
    circle_range(point2<T> center, T radius) 
        : center_(center), radius_(radius) {}
    
    auto begin() const { return circle_iterator<T>(center_, radius_); }
    auto end() const { return dda_sentinel{}; }
};

/**
 * @brief Helper to create circle range
 */
template<typename T>
auto circle_pixels(point2<T> center, T radius) {
    return circle_range<T>(center, radius);
}

} // namespace euler::dda