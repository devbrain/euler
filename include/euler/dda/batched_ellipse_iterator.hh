/**
 * @file batched_ellipse_iterator.hh
 * @brief Batched ellipse rasterization for improved performance
 * @author Euler Library Contributors
 * @date 2024
 * 
 * This file provides batched versions of ellipse rasterization iterators that
 * generate pixels in groups for improved cache utilization. The iterators support
 * both axis-aligned ellipses and elliptical arcs with angle constraints.
 * 
 * @ingroup DDAModule
 */
#pragma once

#include <euler/dda/dda_traits.hh>
#include <euler/dda/ellipse_iterator.hh>
#include <euler/dda/pixel_batch.hh>
#include <euler/coordinates/point2.hh>
#include <euler/coordinates/point_ops.hh>
#include <euler/dda/dda_math.hh>
#include <euler/core/compiler.hh>
#include <array>
#include <type_traits>

namespace euler::dda {

/**
 * @brief Batched ellipse iterator using midpoint algorithm
 * @tparam T Coordinate type (int or float)
 * 
 * This iterator generates ellipse pixels in batches for improved performance.
 * It takes them from ellipse_iterator, which walks one quadrant of the outline
 * and mirrors it (see ellipse_row_outline).
 * 
 * Key features:
 * - Generates pixels in batches of up to 16 for cache efficiency
 * - Supports both full ellipses and elliptical arcs with angle constraints
 * - Handles axis-aligned ellipses only (no rotation support)
 * - Gives every outline pixel exactly once
 * - Gives the same pixels, in the same order, as ellipse_iterator
 * 
 * @note For rotated ellipses, apply a rotation transformation to the output pixels
 * 
 * Example usage:
 * @code
 * auto ellipse = make_batched_ellipse(center, semi_major, semi_minor);
 * while (!ellipse.at_end()) {
 *     const auto& batch = ellipse.current_batch();
 *     for (size_t i = 0; i < batch.count; ++i) {
 *         draw_pixel(batch.pixels[i].pos);
 *     }
 *     ellipse.next_batch();
 * }
 * @endcode
 */
template<typename T>
class batched_ellipse_iterator {
public:
    using coord_type = T;
    using point_type = point2<T>;
    using pixel_type = pixel<int>;
    using batch_type = pixel_batch<pixel_type>;
    
private:
    // The pixels come from the plain iterator, so both give the same pixels in the same order
    ellipse_iterator<T> pixels_;
    batch_type current_batch_;
    
    EULER_HOT
    void fill_batch() {
        current_batch_.clear();
        while (!current_batch_.is_full() && pixels_ != dda_sentinel{}) {
            current_batch_.add(*pixels_);
            ++pixels_;
        }
    }
    
public:
    /**
     * @brief Construct iterator for a full ellipse
     * @param center Center point of the ellipse
     * @param semi_major Length of the semi-major axis (horizontal)
     * @param semi_minor Length of the semi-minor axis (vertical)
     * 
     * Creates an iterator that generates all pixels on the ellipse perimeter.
     * The ellipse is axis-aligned with the semi-major axis along the x-axis
     * and the semi-minor axis along the y-axis.
     * 
     * For floating-point coordinates, values are rounded to nearest integers.
     * 
     * @note An ellipse with a zero axis is a segment; with a negative axis it has no pixels
     */
    batched_ellipse_iterator(point2<T> center, T semi_major, T semi_minor) 
        : pixels_(center, semi_major, semi_minor) {
        fill_batch();
    }
    
    /**
     * @brief Construct iterator for an elliptical arc
     * @tparam Angle Angle type (can be degrees, radians, or raw T)
     * @param center Center point of the ellipse
     * @param semi_major Length of the semi-major axis (horizontal)
     * @param semi_minor Length of the semi-minor axis (vertical)
     * @param start_angle Starting angle of the arc
     * @param end_angle Ending angle of the arc
     * 
     * Creates an iterator that generates only pixels within the specified
     * angular range. Angles are measured counter-clockwise from the positive
     * x-axis, with the angle adjusted for the ellipse's eccentricity.
     * 
     * The arc is drawn from start_angle to end_angle in the counter-clockwise
     * direction. If start_angle > end_angle, the arc wraps around through 0°.
     * 
     * @note The angle calculation accounts for ellipse stretching to ensure
     *       accurate arc endpoints
     */
    template<typename Angle>
    batched_ellipse_iterator(point2<T> center, T semi_major, T semi_minor,
                            const Angle& start_angle, const Angle& end_angle)
        : pixels_(center, semi_major, semi_minor, start_angle, end_angle) {
        fill_batch();
    }
    
    /**
     * @brief Get the current batch of pixels
     * @return Const reference to the current pixel batch
     * 
     * Returns the current batch containing up to 16 pixels. The actual
     * number of valid pixels is indicated by the batch's count member.
     */
    const batch_type& current_batch() const {
        return current_batch_;
    }
    
    /**
     * @brief Check if the iterator has finished generating all pixels
     * @return true if no more pixels are available, false otherwise
     */
    bool at_end() const {
        return current_batch_.is_empty();
    }
    
    /**
     * @brief Advance to the next batch of pixels
     * @return Reference to this iterator for chaining
     * 
     * Fills the internal batch with the next set of pixels. If the iterator
     * has already generated all pixels, this method clears the current batch.
     */
    batched_ellipse_iterator& next_batch() {
        fill_batch();
        return *this;
    }
    
    /**
     * @brief Process all pixels using a callback function
     * @tparam Callback Callable type accepting a const pixel_batch<pixel<int>>& parameter
     * @param callback Function to call for each batch of pixels
     * 
     * This convenience method iterates through all batches and calls the
     * provided callback for each non-empty batch.
     */
    template<typename Callback>
    void process_all(Callback&& callback) {
        while (!at_end()) {
            callback(current_batch_);
            next_batch();
        }
    }
};

/**
 * @brief Batched filled ellipse iterator using horizontal spans
 * @tparam T Coordinate type (int or float)
 * 
 * This iterator generates horizontal spans that fill an ellipse, producing
 * batches of spans for efficient rendering. Each span represents a horizontal
 * line segment within the ellipse.
 * 
 * Each span's extent comes from ellipse_row_half_width, so the spans are those
 * of filled_ellipse_iterator, from the row at +b to the row at -b.
 * 
 * Example usage:
 * @code
 * auto filled = make_batched_filled_ellipse(center, semi_major, semi_minor);
 * while (!filled.at_end()) {
 *     const auto& batch = filled.current_batch();
 *     for (size_t i = 0; i < batch.count; ++i) {
 *         const auto& span = batch.pixels[i];
 *         draw_horizontal_line(span.y, span.x_start, span.x_end);
 *     }
 *     filled.next_batch();
 * }
 * @endcode
 */
template<typename T>
class batched_filled_ellipse_iterator {
public:
    using coord_type = T;
    using point_type = point2<T>;
    using span_type = span;
    using batch_type = pixel_batch<span_type>;
    
private:
    point2i center_;
    int a_, b_;
    int y_;
    
    batch_type current_batch_;
    bool done_;
    
    void fill_batch() {
        current_batch_.clear();
        
        if (EULER_UNLIKELY(done_)) return;
        
        // Generate spans from the row at +b to the row at -b
        while (!current_batch_.is_full() && !done_) {
            const int x = ellipse_row_half_width(a_, b_, y_);
            
            span_type span;
            span.y = center_.y + y_;
            span.x_start = center_.x - x;
            span.x_end = center_.x + x;
            
            current_batch_.add(span);
            if (y_ == -b_) {
                done_ = true;
            } else {
                --y_;
            }
        }
    }
    
public:
    /**
     * @brief Construct filled ellipse iterator
     */
    batched_filled_ellipse_iterator(point2<T> center, T semi_major, T semi_minor)
        : y_(0), done_(false) {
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
            done_ = true;
            return;
        }
        y_ = b_;
        fill_batch();
    }
    
    const batch_type& current_batch() const { return current_batch_; }
    bool at_end() const { return done_ && current_batch_.is_empty(); }
    
    batched_filled_ellipse_iterator& next_batch() {
        if (!done_) {
            fill_batch();
        } else {
            current_batch_.clear();
        }
        return *this;
    }
    
    /**
     * @brief Process all spans with a callback
     */
    template<typename Callback>
    void process_all(Callback&& callback) {
        while (!at_end()) {
            callback(current_batch_);
            next_batch();
        }
    }
};

/**
 * @brief Create a batched iterator for a complete ellipse
 * @tparam T Coordinate type
 * @param center Center point of the ellipse
 * @param semi_major Length of the semi-major axis
 * @param semi_minor Length of the semi-minor axis
 * @return A batched_ellipse_iterator instance
 * 
 * Factory function that creates a batched ellipse iterator. This is the
 * preferred way to create ellipse iterators as it provides type deduction.
 * 
 * @see batched_ellipse_iterator
 */
template<typename T>
auto make_batched_ellipse(point2<T> center, T semi_major, T semi_minor) {
    return batched_ellipse_iterator<T>(center, semi_major, semi_minor);
}

/**
 * @brief Create a batched iterator for an elliptical arc
 * @tparam T Coordinate type
 * @tparam Angle Angle type (degrees, radians, etc.)
 * @param center Center point of the ellipse
 * @param semi_major Length of the semi-major axis
 * @param semi_minor Length of the semi-minor axis
 * @param start_angle Starting angle of the arc
 * @param end_angle Ending angle of the arc
 * @return A batched_ellipse_iterator instance configured for arc generation
 * 
 * Factory function that creates a batched elliptical arc iterator.
 * Angles are automatically converted to radians internally.
 * 
 * @see batched_ellipse_iterator
 */
template<typename T, typename Angle>
auto make_batched_ellipse_arc(point2<T> center, T semi_major, T semi_minor,
                             const Angle& start_angle, const Angle& end_angle) {
    return batched_ellipse_iterator<T>(center, semi_major, semi_minor, start_angle, end_angle);
}

/**
 * @brief Create a batched iterator for a filled ellipse
 * @tparam T Coordinate type
 * @param center Center point of the ellipse
 * @param semi_major Length of the semi-major axis
 * @param semi_minor Length of the semi-minor axis
 * @return A batched_filled_ellipse_iterator instance
 * 
 * Factory function that creates a batched filled ellipse iterator,
 * which generates horizontal spans instead of individual pixels.
 * 
 * @see batched_filled_ellipse_iterator
 */
template<typename T>
auto make_batched_filled_ellipse(point2<T> center, T semi_major, T semi_minor) {
    return batched_filled_ellipse_iterator<T>(center, semi_major, semi_minor);
}

} // namespace euler::dda