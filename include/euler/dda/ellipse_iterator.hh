/**
 * @file ellipse_iterator.hh
 * @brief Ellipse rasterization using midpoint algorithm
 * @ingroup DDAModule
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
#include <euler/core/compiler.hh>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace euler::dda {

namespace detail {

/// Membership of the pixel (x, y) in the filled ellipse, for magnitudes x, y >= 0; see ellipse_contains
constexpr bool ellipse_holds(std::uint64_t a, std::uint64_t b, std::uint64_t x, std::uint64_t y) noexcept {
    if (x > a || y > b) {
        return false;
    }
    if (a == 0 || b == 0) {
        return true;
    }
    // Horizontal rule b²(2x - 1)² < 4a²(b² - y²) and vertical rule a²(2y - 1)² < 4b²(a² - x²); the factors
    // stay below 2^64 for every int axis, the products need 128 bits once an axis passes 2^15
    const std::uint64_t horizontal = b * (x == 0 ? 1 : 2 * x - 1);
    const std::uint64_t vertical = a * (y == 0 ? 1 : 2 * y - 1);
    const std::uint64_t width_room = 4 * a * a;
    const std::uint64_t height_room = 4 * b * b;
    const std::uint64_t rows_left = (b - y) * (b + y);
    const std::uint64_t columns_left = (a - x) * (a + x);
    if (a < (1u << 15) && b < (1u << 15)) {
        return horizontal * horizontal < width_room * rows_left || vertical * vertical < height_room * columns_left;
    }
    return multiply_wide(horizontal, horizontal) < multiply_wide(width_room, rows_left)
        || multiply_wide(vertical, vertical) < multiply_wide(height_room, columns_left);
}

/**
 * The half-width of the filled ellipse's row y (0 <= y <= b) from floating-point square roots: at most one
 * pixel away from the exact one, for every int pair of axes. The row reaches the farther of the horizontal
 * rule's bound 1/2 + a·sqrt(b² - y²) / b and the vertical rule's a·sqrt(4b² - (2y - 1)²) / 2b.
 */
inline std::uint64_t ellipse_row_estimate(std::uint64_t a, std::uint64_t b, std::uint64_t y) noexcept {
    if (b == 0) {
        return a;
    }
    const auto fa = static_cast<double>(a);
    const auto fb = static_cast<double>(b);
    const double vertical_step = y == 0 ? 1.0 : static_cast<double>(2 * y - 1);
    const double horizontal = 0.5 + fa * std::sqrt(static_cast<double>(b - y) * static_cast<double>(b + y)) / fb;
    const double vertical = fa * std::sqrt((2 * fb - vertical_step) * (2 * fb + vertical_step)) / (2 * fb);
    const double estimate = std::fmax(horizontal, vertical);
    return estimate < fa ? static_cast<std::uint64_t>(estimate) : a;
}

} // namespace detail

/**
 * @brief Whether a pixel belongs to the filled ellipse
 * @param semi_major Horizontal semi-axis a in pixels
 * @param semi_minor Vertical semi-axis b in pixels
 * @param dx Column of the pixel, relative to the centre
 * @param dy Row of the pixel, relative to the centre
 *
 * A pixel belongs when the midpoint of its edge facing the centre, horizontally (|dx| - 1/2, dy) or vertically
 * (dx, |dy| - 1/2), lies strictly inside the ellipse x²/a² + y²/b² = 1. An ellipse with a zero axis is the
 * segment |dx| <= a, |dy| <= b (the centre alone when both are zero); with a negative axis nothing belongs.
 * The outline is the set of these pixels that have a 4-neighbour outside the set; for a = b it is the circle
 * of circle_contains. Swapping the axes transposes the shape. Exact for every int argument.
 */
constexpr bool ellipse_contains(int semi_major, int semi_minor, int dx, int dy) noexcept {
    return semi_major >= 0 && semi_minor >= 0
        && detail::ellipse_holds(static_cast<std::uint64_t>(semi_major), static_cast<std::uint64_t>(semi_minor),
                                 detail::magnitude(dx), detail::magnitude(dy));
}

/**
 * @brief Half-width of a row of the filled ellipse
 * @param semi_major Horizontal semi-axis a in pixels
 * @param semi_minor Vertical semi-axis b in pixels
 * @param dy Row, relative to the centre
 * @return w such that the row covers dx = -w..w; -1 when the row is empty (|dy| > b or a negative axis)
 *
 * The outline's leftmost and rightmost pixels in the row are -w and w, so a fill drawn with these rows covers
 * the outline. ellipse_row_half_width(b, a, dx) is the half-height of column dx. O(1) and exact for every int
 * argument.
 */
inline int ellipse_row_half_width(int semi_major, int semi_minor, int dy) noexcept {
    if (semi_major < 0 || semi_minor < 0) {
        return -1;
    }
    const auto a = static_cast<std::uint64_t>(semi_major);
    const auto b = static_cast<std::uint64_t>(semi_minor);
    const std::uint64_t y = detail::magnitude(dy);
    if (y > b) {
        return -1;
    }
    // Start within a pixel of the answer, then settle on the exact rule; (0, dy) always belongs
    auto w = detail::ellipse_row_estimate(a, b, y);
    while (w < a && detail::ellipse_holds(a, b, w + 1, y)) {
        ++w;
    }
    while (!detail::ellipse_holds(a, b, w, y)) {
        --w;
    }
    return static_cast<int>(w);
}

/**
 * @brief The outline's pixels in a row of the ellipse
 * @param semi_major Horizontal semi-axis a in pixels
 * @param semi_minor Vertical semi-axis b in pixels
 * @param dy Row, relative to the centre
 * @return {dy, first, last}: the outline's pixels in the row with dx >= 0 are dx = first..last, and the others
 *         are their mirror image -last..-first (the two runs meet when first is 0). Empty (first > last) when
 *         the row is outside the ellipse.
 *
 * ellipse_row_outline(b, a, dx) gives the outline's pixels in column dx the same way. O(1) and exact for
 * every int argument.
 */
inline span ellipse_row_outline(int semi_major, int semi_minor, int dy) noexcept {
    const int last = ellipse_row_half_width(semi_major, semi_minor, dy);
    if (last < 0) {
        return {dy, 0, -1};
    }
    // The row next further from the centre ends where this row's run begins
    const std::uint64_t y = detail::magnitude(dy);
    const int outer = y < static_cast<std::uint64_t>(semi_minor)
                          ? ellipse_row_half_width(semi_major, semi_minor, static_cast<int>(y + 1)) : -1;
    return {dy, outer + 1 < last ? outer + 1 : last, last};
}

/**
 * @brief Parametric angle of a pixel of the ellipse, as the arc iterators test it against an arc_range
 * @tparam T Floating-point type of the result
 * @param semi_major Horizontal semi-axis a in pixels
 * @param semi_minor Vertical semi-axis b in pixels
 * @param dx Column of the pixel, relative to the centre
 * @param dy Row of the pixel, relative to the centre
 * @return t with (dx, dy) along (a·cos t, b·sin t): atan2(dy·a, dx·b), computed in T and moved into [0, 2π]
 *         by adding 2π to negative angles; counter-clockwise from the +x axis towards +y. A pixel just below
 *         the +x axis can round up to 2π, which only a wrapping or full arc contains.
 */
template<typename T>
T ellipse_pixel_angle(int semi_major, int semi_minor, int dx, int dy) noexcept {
    static_assert(std::is_floating_point_v<T>, "Pixel angles need a floating-point type");
    T angle = atan2(static_cast<T>(dy) * static_cast<T>(semi_major), static_cast<T>(dx) * static_cast<T>(semi_minor));
    if (angle < 0) {
        angle += constants<T>::two_pi;
    }
    return angle;
}

/**
 * @brief Ellipse iterator: the outline's pixels, quadrant by quadrant
 * @tparam T Coordinate type
 * 
 * Walks the outline of one quadrant from (0, b) to (a, 0), row by row (see ellipse_row_outline), and gives
 * each pixel with its mirror images, every outline pixel exactly once. Supports axis-aligned ellipses and
 * elliptical arcs: an arc gives only the pixels whose parametric angle lies in it.
 */
template<typename T>
class ellipse_iterator : public dda_iterator_base<ellipse_iterator<T>, pixel<int>, T> {
    using base = dda_iterator_base<ellipse_iterator<T>, pixel<int>, T>;
    
public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;
    
private:
    // Arc angles are floating-point even for integer coordinates
    using angle_type = std::conditional_t<std::is_floating_point_v<T>, T, double>;
    
    point2i center_;
    int a_, b_;  // Horizontal and vertical semi-axes
    int x_, y_;  // Current pixel of the quadrant, relative to the centre
    int run_end_;  // Last x of the current row's outline run
    
    // The arc's parametric angles; the full turn for a whole ellipse
    arc_range<angle_type> arc_;
    
    // 4-way symmetry points
    std::array<value_type, 4> quadrants_;
    int quadrant_count_;
    int quadrant_index_;
    
    void generate_quadrants() {
        quadrant_count_ = 0;
        quadrant_index_ = 0;
        
        auto add_if_valid = [this](int x, int y) {
            if (arc_.is_full()
                || arc_.contains(ellipse_pixel_angle<angle_type>(a_, b_, x - center_.x, y - center_.y))) {
                quadrants_[static_cast<size_t>(quadrant_count_++)].pos = {x, y};
            }
        };
        
        // Handle special cases to avoid duplicates
        if (x_ == 0 && y_ == 0) {
            // Center point only (degenerate ellipse)
            add_if_valid(center_.x, center_.y);
        } else if (x_ == 0) {
            // On vertical axis - only 2 points
            add_if_valid(center_.x, center_.y + y_);
            add_if_valid(center_.x, center_.y - y_);
        } else if (y_ == 0) {
            // On horizontal axis - only 2 points
            add_if_valid(center_.x + x_, center_.y);
            add_if_valid(center_.x - x_, center_.y);
        } else {
            // General case - 4-way symmetry
            add_if_valid(center_.x + x_, center_.y + y_);
            add_if_valid(center_.x - x_, center_.y + y_);
            add_if_valid(center_.x + x_, center_.y - y_);
            add_if_valid(center_.x - x_, center_.y - y_);
        }
    }
    
    /// Moves to the quadrant's next outline pixel; false past (a, 0)
    bool next_position() {
        if (x_ < run_end_) {
            ++x_;
            return true;
        }
        if (y_ == 0) {
            return false;
        }
        // The next row towards the centre is at least as wide; its run starts right after the run above it
        // ends, or under that end when the outline steps straight down
        const int outer_end = run_end_;
        --y_;
        while (run_end_ < a_ && ellipse_contains(a_, b_, run_end_ + 1, y_)) {
            ++run_end_;
        }
        x_ = outer_end + 1 < run_end_ ? outer_end + 1 : run_end_;
        return true;
    }
    
    /// Generates the current pixel's mirror images, skipping pixels whose images all lie outside the arc
    void settle() {
        generate_quadrants();
        while (quadrant_count_ == 0) {
            if (!next_position()) {
                this->done_ = true;
                return;
            }
            generate_quadrants();
        }
    }
    
    void start() {
        quadrant_count_ = 0;
        quadrant_index_ = 0;
        if (a_ < 0 || b_ < 0) {
            this->done_ = true;
            return;
        }
        x_ = 0;
        y_ = b_;
        run_end_ = ellipse_row_half_width(a_, b_, b_);
        settle();
    }
    
public:
    /**
     * @brief Construct full ellipse iterator
     */
    ellipse_iterator(point2<T> center, T semi_major, T semi_minor) {
        if constexpr (std::is_integral_v<T>) {
            center_ = center;
            a_ = semi_major;
            b_ = semi_minor;
        } else {
            center_ = round(center);
            a_ = static_cast<int>(round(semi_major));
            b_ = static_cast<int>(round(semi_minor));
        }
        
        start();
    }
    
    /**
     * @brief Construct arc iterator
     *
     * Gives the outline pixels whose ellipse_pixel_angle lies in arc_range(start_angle, end_angle).
     */
    template<typename Angle>
    ellipse_iterator(point2<T> center, T semi_major, T semi_minor,
                     const Angle& start_angle, const Angle& end_angle)
        : arc_(start_angle, end_angle) {
        if constexpr (std::is_integral_v<T>) {
            center_ = center;
            a_ = semi_major;
            b_ = semi_minor;
        } else {
            center_ = round(center);
            a_ = static_cast<int>(round(semi_major));
            b_ = static_cast<int>(round(semi_minor));
        }
        
        start();
    }
    
    /**
     * @brief Get current pixel
     */
    value_type operator*() const {
        return quadrants_[static_cast<size_t>(quadrant_index_)];
    }
    
    /**
     * @brief Advance to next pixel
     */
    ellipse_iterator& operator++() {
        if (this->done_) {
            return *this;
        }
        if (++quadrant_index_ < quadrant_count_) {
            return *this;
        }
        if (!next_position()) {
            this->done_ = true;
            return *this;
        }
        settle();
        return *this;
    }
};

/**
 * @brief Filled ellipse iterator using scanline approach
 * @tparam T Coordinate type
 *
 * Generates one horizontal span per row, from the top row to the bottom one; each span reaches the outline's
 * leftmost and rightmost pixels in its row (see ellipse_row_half_width).
 */
template<typename T>
class filled_ellipse_iterator : public dda_iterator_base<filled_ellipse_iterator<T>, span, T> {
    using base = dda_iterator_base<filled_ellipse_iterator<T>, span, T>;
    
public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;
    
private:
    point2i center_;
    int a_, b_;  // Horizontal and vertical semi-axes
    int y_;
    span current_;
    
    void make_span() {
        const int half = ellipse_row_half_width(a_, b_, y_);
        current_ = {center_.y + y_, center_.x - half, center_.x + half};
    }
    
public:
    /**
     * @brief Construct filled ellipse iterator
     */
    filled_ellipse_iterator(point2<T> center, T semi_major, T semi_minor) : y_(0), current_{0, 0, -1} {
        if constexpr (std::is_integral_v<T>) {
            center_ = center;
            a_ = semi_major;
            b_ = semi_minor;
        } else {
            center_ = round(center);
            a_ = static_cast<int>(round(semi_major));
            b_ = static_cast<int>(round(semi_minor));
        }
        
        if (a_ < 0 || b_ < 0) {
            this->done_ = true;
            return;
        }
        y_ = -b_;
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
    filled_ellipse_iterator& operator++() {
        if (this->done_) {
            return *this;
        }
        if (y_ >= b_) {
            this->done_ = true;
            return *this;
        }
        ++y_;
        make_span();
        return *this;
    }
};

/**
 * @brief Antialiased ellipse iterator
 * @tparam T Coordinate type
 */
template<typename T>
class aa_ellipse_iterator : public dda_iterator_base<aa_ellipse_iterator<T>, aa_pixel<T>, T> {
    static_assert(std::is_floating_point_v<T>, 
                  "Antialiased ellipses require floating point coordinates");
    
    using base = dda_iterator_base<aa_ellipse_iterator<T>, aa_pixel<T>, T>;
    
public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;
    
private:
    point2<T> center_;
    T a_, b_;  // Semi-axes
    T a2_, b2_;
    
    // Current position in parameter space
    T t_;  // Parameter [0, 2π]
    T dt_; // Step size
    
    // Buffer for multiple pixels per step
    std::array<value_type, 4> pixels_;
    int pixel_count_;
    int pixel_index_;
    
    T ellipse_distance(point2<T> p) const {
        // Approximate distance to ellipse boundary
        T dx = (p.x - center_.x) / a_;
        T dy = (p.y - center_.y) / b_;
        T d = dx * dx + dy * dy;
        return abs(sqrt(d) - T(1)) * min(a_, b_);
    }
    
    void generate_pixels() {
        pixel_count_ = 0;
        pixel_index_ = 0;
        
        if (t_ >= constants<T>::two_pi) {
            this->done_ = true;
            return;
        }
        
        // Current point on ellipse
        T cos_t = cos(t_);
        T sin_t = sin(t_);
        point2<T> p{center_.x + a_ * cos_t, center_.y + b_ * sin_t};
        
        // Add main pixel
        point2i nearest = round(p);
        auto& main_pixel = pixels_[static_cast<size_t>(pixel_count_++)];
        main_pixel.pos = point2<T>{static_cast<T>(nearest.x), static_cast<T>(nearest.y)};
        main_pixel.distance = static_cast<float>(ellipse_distance(point2<T>(static_cast<T>(nearest.x) + T(0.5), static_cast<T>(nearest.y) + T(0.5))));
        main_pixel.coverage = max(0.0f, 1.0f - main_pixel.distance);
        
        // Add neighboring pixels with coverage
        auto check_neighbor = [&](int dx, int dy) {
            if (pixel_count_ >= static_cast<int>(pixels_.size())) return;
            point2i np{nearest.x + dx, nearest.y + dy};
            T d = ellipse_distance(point2<T>(static_cast<T>(np.x) + T(0.5), static_cast<T>(np.y) + T(0.5)));
            if (d < T(1)) {
                auto& pixel = pixels_[static_cast<size_t>(pixel_count_++)];
                pixel.pos = point2<T>{static_cast<T>(np.x), static_cast<T>(np.y)};
                pixel.distance = static_cast<float>(d);
                pixel.coverage = static_cast<float>(T(1) - d);
            }
        };
        
        // Check 4-connected neighbors
        check_neighbor(1, 0);
        check_neighbor(-1, 0);
        check_neighbor(0, 1);
        check_neighbor(0, -1);
        
        // Adaptive step size based on curvature
        // Higher curvature at the ends of major axis
        T curvature = abs(a_ * b_ / pow(a2_ * sin_t * sin_t + b2_ * cos_t * cos_t, T(1.5)));
        dt_ = min(T(0.1), T(1) / (T(1) + curvature));
        t_ += dt_;
    }
    
public:
    /**
     * @brief Construct antialiased ellipse iterator
     */
    aa_ellipse_iterator(point2<T> center, T semi_major, T semi_minor)
        : center_(center), a_(semi_major), b_(semi_minor) {
        
        a2_ = a_ * a_;
        b2_ = b_ * b_;
        t_ = T(0);
        dt_ = T(0.01);  // Initial step
        
        if (a_ <= 0 || b_ <= 0) {
            this->done_ = true;
            return;
        }
        
        generate_pixels();
    }
    
    /**
     * @brief Get current pixel
     */
    value_type operator*() const {
        return pixels_[static_cast<size_t>(pixel_index_)];
    }
    
    /**
     * @brief Advance to next pixel
     */
    aa_ellipse_iterator& operator++() {
        pixel_index_++;
        if (pixel_index_ >= pixel_count_) {
            generate_pixels();
        }
        return *this;
    }
};

/**
 * @brief Helper to create ellipse iterator
 */
template<typename T>
auto make_ellipse_iterator(point2<T> center, T semi_major, T semi_minor) {
    return ellipse_iterator<T>(center, semi_major, semi_minor);
}

/**
 * @brief Helper to create ellipse arc iterator
 */
template<typename T, typename Angle>
auto make_ellipse_arc_iterator(point2<T> center, T semi_major, T semi_minor,
                               const Angle& start, const Angle& end) {
    return ellipse_iterator<T>(center, semi_major, semi_minor, start, end);
}

/**
 * @brief Helper to create filled ellipse iterator
 */
template<typename T>
auto make_filled_ellipse_iterator(point2<T> center, T semi_major, T semi_minor) {
    return filled_ellipse_iterator<T>(center, semi_major, semi_minor);
}

/**
 * @brief Helper to create antialiased ellipse iterator
 */
template<typename T>
auto make_aa_ellipse_iterator(point2<T> center, T semi_major, T semi_minor) {
    return aa_ellipse_iterator<T>(center, semi_major, semi_minor);
}

} // namespace euler::dda