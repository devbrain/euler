/**
 * @file thick_line_iterator.hh
 * @brief Thick line rasterization with variable width
 * @ingroup DDAModule
 */
#pragma once

#include <cstddef>
#include <euler/dda/dda_traits.hh>
#include <euler/dda/line_iterator.hh>
#include <euler/dda/circle_iterator.hh>
#include <euler/coordinates/point2.hh>
#include <euler/coordinates/point_ops.hh>
#include <euler/vector/vector_ops.hh>
#include <euler/dda/dda_math.hh>
#include <euler/core/error.hh>
#include <algorithm>
#include <cmath>
#include <unordered_set>
#include <vector>
#include <functional>
#include <limits>
#include <utility>
#include <euler/math/basic.hh>

namespace euler::dda {

// Import necessary types and functions
using std::numeric_limits;
using std::vector;
using std::unordered_set;
using std::pair;
using std::hash;
using std::size_t;
using std::is_floating_point_v;
using euler::clamp;
using euler::vec2;

namespace detail {

/**
 * @brief The pixels of a thick line.
 *
 * A pixel's centre sits at its whole coordinates, as line_iterator places a line's pixels. A
 * pixel belongs to the line when its centre lies within thickness / 2 of the segment: the
 * segment swept by a disc, so the ends are round. A centre on the edge belongs where the edge
 * faces up or left (the top-left rule), so a line of whole thickness t covers exactly t pixels
 * across it: a horizontal line at y = 4 of thickness 2 covers rows 3 and 4, of thickness 3 rows
 * 3 to 5. A thickness under 1 (or not a number) is taken as 1. Each row's pixels are one run.
 */
template<typename T>
class thick_line_shape {
    double ax_, ay_, dx_, dy_, len2_, r_, r2_;

public:
    thick_line_shape(point2<T> start, point2<T> end, T thickness)
        : ax_(static_cast<double>(start.x)), ay_(static_cast<double>(start.y)),
          dx_(static_cast<double>(end.x) - static_cast<double>(start.x)),
          dy_(static_cast<double>(end.y) - static_cast<double>(start.y)),
          len2_(dx_ * dx_ + dy_ * dy_),
          r_((static_cast<double>(thickness) >= 1.0 ? static_cast<double>(thickness) : 1.0) / 2.0),
          r2_(r_ * r_) {}

    /// @brief The first and the last row that can hold a pixel.
    [[nodiscard]] int first_row() const { return static_cast<int>(std::ceil(std::min(ay_, ay_ + dy_) - r_)); }
    [[nodiscard]] int last_row() const { return static_cast<int>(std::floor(std::max(ay_, ay_ + dy_) + r_)); }

    /// @brief Whether the pixel at (x, y) belongs to the line.
    [[nodiscard]] bool covers(int x, int y) const {
        const double px = static_cast<double>(x) - ax_;
        const double py = static_cast<double>(y) - ay_;
        double s = len2_ > 0.0 ? (px * dx_ + py * dy_) / len2_ : 0.0;
        s = s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
        const double ex = px - s * dx_; // from the nearest point of the segment to the centre
        const double ey = py - s * dy_;
        const double d2 = ex * ex + ey * ey;
        if (d2 != r2_) {
            return d2 < r2_;
        }
        return ey < 0.0 || (ey == 0.0 && ex < 0.0);
    }

    /// @brief Row @p y's run of pixels: x_start > x_end when the row holds none.
    [[nodiscard]] span row(int y) const {
        // The segment's points within r of the row, widened by r, bound the row's run.
        double s0 = 0.0;
        double s1 = 1.0;
        if (dy_ != 0.0) {
            s0 = (static_cast<double>(y) - r_ - ay_) / dy_;
            s1 = (static_cast<double>(y) + r_ - ay_) / dy_;
            if (s0 > s1) {
                std::swap(s0, s1);
            }
            s0 = s0 < 0.0 ? 0.0 : (s0 > 1.0 ? 1.0 : s0);
            s1 = s1 < 0.0 ? 0.0 : (s1 > 1.0 ? 1.0 : s1);
        }
        const double xa = ax_ + s0 * dx_;
        const double xb = ax_ + s1 * dx_;
        int lo = static_cast<int>(std::floor(std::min(xa, xb) - r_)) - 1;
        int hi = static_cast<int>(std::ceil(std::max(xa, xb) + r_)) + 1;
        while (lo <= hi && !covers(lo, y)) {
            ++lo;
        }
        while (hi >= lo && !covers(hi, y)) {
            --hi;
        }
        return {y, lo, hi};
    }
};

} // namespace detail

/**
 * @brief Thick line iterator
 * @tparam T Coordinate type
 *
 * Generates the pixels of a line of the given thickness with round ends, row by row from the
 * top, each row from the left (see detail::thick_line_shape for which pixels).
 */
template<typename T>
class thick_line_iterator : public dda_iterator_base<thick_line_iterator<T>, pixel<int>, T> {
    using base = dda_iterator_base<thick_line_iterator<T>, pixel<int>, T>;

public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;

private:
    detail::thick_line_shape<T> shape_;
    int last_row_;
    span row_{};

    void find_row(int y) {
        for (; y <= last_row_; ++y) {
            row_ = shape_.row(y);
            if (row_.x_start <= row_.x_end) {
                return;
            }
        }
        this->done_ = true;
    }

public:
    /**
     * @brief Construct thick line iterator
     * @param start Starting point
     * @param end Ending point
     * @param thickness Line thickness in pixels
     */
    thick_line_iterator(point2<T> start, point2<T> end, T thickness)
        : shape_(start, end, thickness), last_row_(shape_.last_row()) {
        find_row(shape_.first_row());
    }

    /**
     * @brief Get current pixel
     */
    value_type operator*() const {
        return value_type{point2i{row_.x_start, row_.y}};
    }

    /**
     * @brief Advance to next pixel
     */
    thick_line_iterator& operator++() {
        if (row_.x_start < row_.x_end) {
            ++row_.x_start;
        } else {
            find_row(row_.y + 1);
        }
        return *this;
    }
};

/**
 * @brief Antialiased thick line iterator
 * @tparam T Coordinate type (float or double)
 * 
 * Generates antialiased pixels for thick lines.
 * Uses distance field approach for smooth edges.
 */
template<typename T>
class aa_thick_line_iterator : public dda_iterator_base<aa_thick_line_iterator<T>, aa_pixel<T>, T> {
    static_assert(is_floating_point_v<T>, 
                  "Antialiased thick lines require floating point coordinates");
    
    using base = dda_iterator_base<aa_thick_line_iterator<T>, aa_pixel<T>, T>;
    
public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;
    
private:
    point2<T> start_, end_;
    T half_thickness_;
    vec2<T> line_vec_;
    vec2<T> normal_;
    T line_length_;
    
    // Bounding box for the thick line
    int x_min_, x_max_, y_min_, y_max_;
    int current_x_, current_y_;
    
    T distance_to_segment(point2<T> p) const {
        // Handle zero-length line (degenerate case)
        if (line_length_ <= T(0)) {
            return distance(p, start_);
        }
        // Project point onto line segment
        auto v = p - start_;
        T t = clamp(dot(v, line_vec_) / (line_length_ * line_length_), T(0), T(1));
        auto projection = point2<T>{start_.x + t * line_vec_.x(), start_.y + t * line_vec_.y()};
        return distance(p, projection);
    }
    
public:
    /**
     * @brief Construct antialiased thick line iterator
     */
    aa_thick_line_iterator(point2<T> start, point2<T> end, T thickness)
        : start_(start), end_(end), half_thickness_(thickness / T(2)) {
        
        line_vec_ = end - start;
        line_length_ = length(line_vec_);
        
        if (line_length_ > T(0)) {
            // Compute perpendicular normal
            normal_ = normalize(perp(line_vec_));
            
            // Compute bounding box
            auto expand = abs(vec2<T>{normal_.x() * half_thickness_, normal_.y() * half_thickness_}) + vec2<T>{T(1), T(1)};
            auto min_pt = point2<T>{min(start_.x, end_.x) - expand[0], min(start_.y, end_.y) - expand[1]};
            auto max_pt = point2<T>{max(start_.x, end_.x) + expand[0], max(start_.y, end_.y) + expand[1]};
            
            x_min_ = static_cast<int>(floor(min_pt.x));
            y_min_ = static_cast<int>(floor(min_pt.y));
            x_max_ = static_cast<int>(ceil(max_pt.x));
            y_max_ = static_cast<int>(ceil(max_pt.y));
            
            current_x_ = x_min_;
            current_y_ = y_min_;
        } else {
            // Degenerate line - just a circle
            x_min_ = static_cast<int>(floor(start.x - half_thickness_ - 1));
            y_min_ = static_cast<int>(floor(start.y - half_thickness_ - 1));
            x_max_ = static_cast<int>(ceil(start.x + half_thickness_ + 1));
            y_max_ = static_cast<int>(ceil(start.y + half_thickness_ + 1));
            
            current_x_ = x_min_;
            current_y_ = y_min_;
        }
    }
    
    /**
     * @brief Get current pixel
     */
    value_type operator*() const {
        value_type pixel;
        pixel.pos = {static_cast<T>(current_x_), static_cast<T>(current_y_)};
        
        // Sample at pixel center
        point2<T> p{static_cast<T>(current_x_) + T(0.5), static_cast<T>(current_y_) + T(0.5)};
        T d = distance_to_segment(p);
        
        // Compute coverage based on distance
        pixel.distance = static_cast<float>(d - half_thickness_);
        pixel.coverage = static_cast<float>(clamp(T(1) - (d - half_thickness_), T(0), T(1)));
        
        return pixel;
    }
    
    /**
     * @brief Advance to next pixel
     */
    aa_thick_line_iterator& operator++() {
        // Scan through bounding box, skipping pixels with zero coverage
        do {
            current_x_++;
            if (current_x_ > x_max_) {
                current_x_ = x_min_;
                current_y_++;
                if (current_y_ > y_max_) {
                    this->done_ = true;
                    return *this;
                }
            }
            
            // Check if this pixel has non-zero coverage
            point2<T> p{static_cast<T>(current_x_) + T(0.5), static_cast<T>(current_y_) + T(0.5)};
            T d = distance_to_segment(p);
            if (d <= half_thickness_ + T(1)) {
                break;  // Found a pixel with coverage
            }
        } while (current_y_ <= y_max_);
        
        return *this;
    }
};

/**
 * @brief Scanline-based thick line iterator
 * @tparam T Coordinate type
 *
 * Generates the rows of a thick line as horizontal spans, from the top: the same pixels as
 * thick_line_iterator, one span per row. More efficient for very thick lines.
 */
template<typename T>
class thick_line_span_iterator : public dda_iterator_base<thick_line_span_iterator<T>, span, T> {
    using base = dda_iterator_base<thick_line_span_iterator<T>, span, T>;

public:
    using typename base::value_type;
    using typename base::coord_type;
    using typename base::point_type;

private:
    detail::thick_line_shape<T> shape_;
    int last_row_;
    span row_{};

    void find_row(int y) {
        for (; y <= last_row_; ++y) {
            row_ = shape_.row(y);
            if (row_.x_start <= row_.x_end) {
                return;
            }
        }
        this->done_ = true;
    }

public:
    /**
     * @brief Construct thick line span iterator
     */
    thick_line_span_iterator(point2<T> start, point2<T> end, T thickness)
        : shape_(start, end, thickness), last_row_(shape_.last_row()) {
        find_row(shape_.first_row());
    }

    /**
     * @brief Get current span
     */
    value_type operator*() const {
        return row_;
    }

    /**
     * @brief Advance to next span
     */
    thick_line_span_iterator& operator++() {
        find_row(row_.y + 1);
        return *this;
    }
};

/**
 * @brief Helper to create thick line iterator
 */
template<typename T>
auto make_thick_line_iterator(point2<T> start, point2<T> end, T thickness) {
    return thick_line_iterator<T>(start, end, thickness);
}

/**
 * @brief Helper to create antialiased thick line iterator
 */
template<typename T>
auto make_aa_thick_line_iterator(point2<T> start, point2<T> end, T thickness) {
    return aa_thick_line_iterator<T>(start, end, thickness);
}

/**
 * @brief Helper to create thick line span iterator
 */
template<typename T>
auto make_thick_line_spans(point2<T> start, point2<T> end, T thickness) {
    return thick_line_span_iterator<T>(start, end, thickness);
}

} // namespace euler::dda