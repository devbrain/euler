/**
 * @file batched_thick_line_iterator.hh
 * @brief Batched thick line rasterization for improved performance
 * @author Euler Library Contributors
 * @date 2024
 * 
 * This file provides batched versions of thick line rasterization iterators
 * that generate pixels in groups for improved cache utilization. The iterators
 * support both pixel-based and span-based approaches for rendering lines with
 * specified thickness.
 * 
 * @ingroup DDAModule
 */
#pragma once

#include <euler/dda/dda_traits.hh>
#include <euler/dda/thick_line_iterator.hh>
#include <euler/dda/pixel_batch.hh>
#include <euler/dda/line_iterator.hh>
#include <euler/dda/circle_iterator.hh>
#include <euler/coordinates/point2.hh>
#include <euler/coordinates/point_ops.hh>
#include <euler/vector/vector_ops.hh>
#include <euler/dda/dda_math.hh>
#include <euler/core/compiler.hh>
#include <algorithm>
#include <vector>

namespace euler::dda {

/**
 * @brief Batched thick line iterator
 * @tparam T Coordinate type (int or float)
 *
 * The pixels of thick_line_iterator, in batches of up to 16 for cache efficiency: a line of
 * the given thickness with round ends, each pixel once, row by row from the top (see
 * detail::thick_line_shape for which pixels). A thickness under 1 is taken as 1.
 *
 * Example usage:
 * @code
 * auto thick_line = make_batched_thick_line(start, end, 5.0f);
 * while (!thick_line.at_end()) {
 *     const auto& batch = thick_line.current_batch();
 *     for (size_t i = 0; i < batch.count; ++i) {
 *         draw_pixel(batch.pixels[i].pos);
 *     }
 *     thick_line.next_batch();
 * }
 * @endcode
 */
template<typename T>
class batched_thick_line_iterator {
public:
    using coord_type = T;
    using point_type = point2<T>;
    using pixel_type = pixel<int>;
    using batch_type = pixel_batch<pixel_type>;

private:
    thick_line_iterator<T> pixels_;
    batch_type current_batch_;

    EULER_HOT
    void fill_batch() {
        current_batch_.clear();
        for (; !current_batch_.is_full() && pixels_ != thick_line_iterator<T>::end(); ++pixels_) {
            current_batch_.add(*pixels_);
        }
    }

public:
    /**
     * @brief Construct batched thick line iterator
     * @param start Starting point of the line
     * @param end Ending point of the line
     * @param thickness Line thickness in pixels
     */
    batched_thick_line_iterator(point2<T> start, point2<T> end, T thickness)
        : pixels_(start, end, thickness) {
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
     * Fills the internal batch with the next set of pixels; the batch is
     * empty once every pixel has been given.
     */
    batched_thick_line_iterator& next_batch() {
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
 * @brief Batched thick line iterator using horizontal spans
 * @tparam T Coordinate type (int or float)
 *
 * The rows of thick_line_span_iterator in batches: one span per row of the line, from the
 * top, covering the same pixels as batched_thick_line_iterator.
 *
 * This approach is particularly efficient for:
 * - Hardware-accelerated horizontal line drawing
 * - Fill rate limited rendering systems
 * - Lines with large thickness values
 *
 * Example usage:
 * @code
 * auto thick_line = make_batched_thick_line_spans(start, end, 10.0f);
 * while (!thick_line.at_end()) {
 *     const auto& batch = thick_line.current_batch();
 *     for (size_t i = 0; i < batch.count; ++i) {
 *         const auto& span = batch.pixels[i];
 *         draw_horizontal_line(span.y, span.x_start, span.x_end);
 *     }
 *     thick_line.next_batch();
 * }
 * @endcode
 */
template<typename T>
class batched_thick_line_span_iterator {
public:
    using coord_type = T;
    using point_type = point2<T>;
    using span_type = span;
    using batch_type = pixel_batch<span_type>;

private:
    thick_line_span_iterator<T> spans_;
    batch_type current_batch_;

    EULER_HOT
    void fill_batch() {
        current_batch_.clear();
        for (; !current_batch_.is_full() && spans_ != thick_line_span_iterator<T>::end(); ++spans_) {
            current_batch_.add(*spans_);
        }
    }

public:
    /**
     * @brief Construct batched thick line span iterator
     */
    batched_thick_line_span_iterator(point2<T> start, point2<T> end, T thickness)
        : spans_(start, end, thickness) {
        fill_batch();
    }

    const batch_type& current_batch() const { return current_batch_; }
    bool at_end() const { return current_batch_.is_empty(); }

    batched_thick_line_span_iterator& next_batch() {
        fill_batch();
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
 * @brief Create a batched iterator for a thick line using individual pixels
 * @tparam T Coordinate type
 * @param start Starting point of the line
 * @param end Ending point of the line
 * @param thickness Line thickness in pixels
 * @return A batched_thick_line_iterator instance
 *
 * Factory function that creates a batched thick line iterator. It gives
 * individual pixels and is best for lines with small to medium thickness.
 * 
 * @see batched_thick_line_iterator
 */
template<typename T>
auto make_batched_thick_line(point2<T> start, point2<T> end, T thickness) {
    return batched_thick_line_iterator<T>(start, end, thickness);
}

/**
 * @brief Create a batched iterator for a thick line using horizontal spans
 * @tparam T Coordinate type
 * @param start Starting point of the line
 * @param end Ending point of the line
 * @param thickness Line thickness
 * @return A batched_thick_line_span_iterator instance
 * 
 * Factory function that creates a batched thick line iterator using the
 * span-based approach. This generates horizontal spans and is more efficient
 * for lines with large thickness values or when hardware acceleration is available.
 * 
 * @see batched_thick_line_span_iterator
 */
template<typename T>
auto make_batched_thick_line_spans(point2<T> start, point2<T> end, T thickness) {
    return batched_thick_line_span_iterator<T>(start, end, thickness);
}

} // namespace euler::dda