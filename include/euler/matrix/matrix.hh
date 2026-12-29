/**
 * @file matrix.hh
 * @brief Fixed-size matrix class, a value type: every operation computes its result at once
 * @ingroup MatrixModule
 */
#pragma once

#include <euler/core/compiler.hh>
#include <euler/core/types.hh>
#include <euler/core/traits.hh>
#include <euler/core/error.hh>
#include <euler/core/simd.hh>
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <tuple>

namespace euler {

// Forward declarations
template<typename T> class matrix_view;
template<typename T> class const_matrix_view;

/**
 * @brief Default matrix storage layout configuration
 * 
 * Can be overridden by defining EULER_DEFAULT_MATRIX_LAYOUT_ROW_MAJOR
 * before including any Euler headers.
 */
#ifndef EULER_DEFAULT_MATRIX_LAYOUT_ROW_MAJOR
    /// Default to column-major for OpenGL compatibility
    constexpr bool default_column_major = true;
#else
    /// Row-major layout (DirectX, traditional C arrays)
    constexpr bool default_column_major = false;
#endif

/**
 * @class matrix
 * @brief Fixed-size matrix with configurable storage layout
 * 
 * This class represents a dense matrix with compile-time known dimensions.
 * It supports both row-major and column-major storage layouts. It is a value type:
 * `a + b`, `m * n` and the other operations compute their result at once and return
 * a matrix (or a vector), so `auto` holds a value and `m = m * n` is safe.
 * 
 * @tparam T The scalar type (e.g., float, double)
 * @tparam Rows Number of rows
 * @tparam Cols Number of columns
 * @tparam ColumnMajor If true, uses column-major storage; otherwise row-major
 * 
 * @ingroup MatrixModule
 */
template<typename T, size_t Rows, size_t Cols, bool ColumnMajor = default_column_major>
class matrix {
public:
    using value_type = T;
    using size_type = size_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    
    static constexpr size_t rows = Rows;
    static constexpr size_t cols = Cols;
    static constexpr size_t size = Rows * Cols;

    // Storage order
    static constexpr bool column_major = ColumnMajor;
    
    // Constructors
    constexpr matrix() noexcept : data_{} {}
    
    // Fill constructor
    explicit constexpr matrix(T value) noexcept {
        std::fill(data_.begin(), data_.end(), value);
    }
    
    // Nested initializer list constructor (row-major input)
    constexpr matrix(std::initializer_list<std::initializer_list<T>> init) {
        EULER_CHECK(init.size() == rows, error_code::dimension_mismatch,
                   "Number of rows (", init.size(), ") doesn't match matrix rows (", rows, ")");
        
        size_t i = 0;
        for (const auto& row : init) {
            EULER_CHECK(row.size() == cols, error_code::dimension_mismatch,
                       "Row ", i, " has ", row.size(), " elements, expected ", cols);
            size_t j = 0;
            for (const auto& val : row) {
                (*this)(i, j) = val;
                ++j;
            }
            ++i;
        }
    }
    
    // The same matrix in the other storage layout
    template<bool OtherColumnMajor>
        requires (OtherColumnMajor != ColumnMajor)
    constexpr matrix(const matrix<T, Rows, Cols, OtherColumnMajor>& other) noexcept {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                (*this)(i, j) = other(i, j);
            }
        }
    }

    /**
     * @brief Copies out what a view shows, to compute with it: views have no arithmetic
     *
     * The view has this matrix's dimensions; a vector-shaped matrix also takes a row or
     * column view of as many elements.
     */
    explicit matrix(const const_matrix_view<T>& view);

    /// @copydoc matrix(const const_matrix_view<T>&)
    explicit matrix(const matrix_view<T>& view);
    
    // Constructor from pair of vectors (for 2x2 matrices from build_orthonormal_basis)
    template<typename Vec1, typename Vec2>
    matrix(const std::pair<Vec1, Vec2>& basis) {
        static_assert(Rows == 2 && Cols == 2, 
                      "Pair constructor only valid for 2x2 matrices");
        static_assert(Vec1::size == 2 && Vec2::size == 2,
                      "Pair must contain 2D vectors");
        
        // Store vectors as columns (standard basis matrix format)
        for (size_t i = 0; i < 2; ++i) {
            (*this)(i, 0) = basis.first[i];
            (*this)(i, 1) = basis.second[i];
        }
    }
    
    // Constructor from tuple of 3 vectors (for 3x3 matrices from build_orthonormal_basis)
    template<typename Vec1, typename Vec2, typename Vec3>
    matrix(const std::tuple<Vec1, Vec2, Vec3>& basis) {
        static_assert(Rows == 3 && Cols == 3, 
                      "3-tuple constructor only valid for 3x3 matrices");
        static_assert(Vec1::size == 3 && Vec2::size == 3 && Vec3::size == 3,
                      "Tuple must contain 3D vectors");
        
        // Store vectors as columns (standard basis matrix format)
        for (size_t i = 0; i < 3; ++i) {
            (*this)(i, 0) = std::get<0>(basis)[i];
            (*this)(i, 1) = std::get<1>(basis)[i];
            (*this)(i, 2) = std::get<2>(basis)[i];
        }
    }
    
    // Constructor from tuple of 4 vectors (for 4x4 matrices from build_orthonormal_basis)
    template<typename Vec1, typename Vec2, typename Vec3, typename Vec4>
    matrix(const std::tuple<Vec1, Vec2, Vec3, Vec4>& basis) {
        static_assert(Rows == 4 && Cols == 4, 
                      "4-tuple constructor only valid for 4x4 matrices");
        static_assert(Vec1::size == 4 && Vec2::size == 4 && 
                      Vec3::size == 4 && Vec4::size == 4,
                      "Tuple must contain 4D vectors");
        
        // Store vectors as columns (standard basis matrix format)
        for (size_t i = 0; i < 4; ++i) {
            (*this)(i, 0) = std::get<0>(basis)[i];
            (*this)(i, 1) = std::get<1>(basis)[i];
            (*this)(i, 2) = std::get<2>(basis)[i];
            (*this)(i, 3) = std::get<3>(basis)[i];
        }
    }
    
    // Copy constructor
    matrix(const matrix&) = default;
    
    // Move constructor
    matrix(matrix&&) noexcept = default;
    
    // Assignment operators
    matrix& operator=(const matrix&) = default;
    matrix& operator=(matrix&&) noexcept = default;
    
    // Element access (row, col)
    constexpr reference operator()(size_t row, size_t col) {
        EULER_DEBUG_CHECK(row < rows, error_code::index_out_of_bounds,
                         "Row index ", row, " out of range [0, ", rows, ")");
        EULER_DEBUG_CHECK(col < cols, error_code::index_out_of_bounds,
                         "Column index ", col, " out of range [0, ", cols, ")");
        if constexpr (column_major) {
            return data_[col * rows + row];  // Column-major indexing
        } else {
            return data_[row * cols + col];  // Row-major indexing
        }
    }
    
    constexpr const_reference operator()(size_t row, size_t col) const {
        EULER_DEBUG_CHECK(row < rows, error_code::index_out_of_bounds,
                         "Row index ", row, " out of range [0, ", rows, ")");
        EULER_DEBUG_CHECK(col < cols, error_code::index_out_of_bounds,
                         "Column index ", col, " out of range [0, ", cols, ")");
        if constexpr (column_major) {
            return data_[col * rows + row];  // Column-major indexing
        } else {
            return data_[row * cols + col];  // Row-major indexing
        }
    }
    
    // Linear access (for 1D operations)
    constexpr reference operator[](size_t idx) {
        EULER_DEBUG_CHECK(idx < size, error_code::index_out_of_bounds,
                         "Index ", idx, " out of range [0, ", size, ")");
        return data_[idx];
    }
    
    constexpr const_reference operator[](size_t idx) const {
        EULER_DEBUG_CHECK(idx < size, error_code::index_out_of_bounds,
                         "Index ", idx, " out of range [0, ", size, ")");
        return data_[idx];
    }
    
    // Data access
    constexpr pointer data() noexcept { return data_.data(); }
    constexpr const_pointer data() const noexcept { return data_.data(); }
    
    // View creation methods
    matrix_view<T> view() {
        return matrix_view<T>(*this);
    }
    
    const_matrix_view<T> view() const {
        return const_matrix_view<T>(*this);
    }
    
    matrix_view<T> submatrix(size_t start_row, size_t start_col,
                            size_t num_rows, size_t num_cols) {
        matrix_view<T> full_view(*this);
        return full_view.submatrix(start_row, start_col, num_rows, num_cols);
    }
    
    const_matrix_view<T> submatrix(size_t start_row, size_t start_col,
                                  size_t num_rows, size_t num_cols) const {
        const_matrix_view<T> full_view(*this);
        return full_view.submatrix(start_row, start_col, num_rows, num_cols);
    }
    
    matrix_view<T> row(size_t row_idx) {
        matrix_view<T> full_view(*this);
        return full_view.row(row_idx);
    }
    
    const_matrix_view<T> row(size_t row_idx) const {
        const_matrix_view<T> full_view(*this);
        return full_view.row(row_idx);
    }
    
    matrix_view<T> col(size_t col_idx) {
        matrix_view<T> full_view(*this);
        return full_view.col(col_idx);
    }
    
    const_matrix_view<T> col(size_t col_idx) const {
        const_matrix_view<T> full_view(*this);
        return full_view.col(col_idx);
    }
    
    matrix_view<T> diagonal(int offset = 0) {
        matrix_view<T> full_view(*this);
        return full_view.diagonal(offset);
    }
    
    const_matrix_view<T> diagonal(int offset = 0) const {
        const_matrix_view<T> full_view(*this);
        return full_view.diagonal(offset);
    }
    
    // Column access (only available for column-major matrices)
    pointer col_data(size_t col) {
        static_assert(column_major, "col_data() is only available for column-major matrices");
        EULER_DEBUG_CHECK(col < cols, error_code::index_out_of_bounds,
                         "Column index ", col, " out of range [0, ", cols, ")");
        return &data_[col * rows];
    }
    
    const_pointer col_data(size_t col) const {
        static_assert(column_major, "col_data() is only available for column-major matrices");
        EULER_DEBUG_CHECK(col < cols, error_code::index_out_of_bounds,
                         "Column index ", col, " out of range [0, ", cols, ")");
        return &data_[col * rows];
    }
    
    // Row access (only available for row-major matrices)
    pointer row_data(size_t row) {
        static_assert(!column_major, "row_data() is only available for row-major matrices");
        EULER_DEBUG_CHECK(row < rows, error_code::index_out_of_bounds,
                         "Row index ", row, " out of range [0, ", rows, ")");
        return &data_[row * cols];
    }
    
    const_pointer row_data(size_t row) const {
        static_assert(!column_major, "row_data() is only available for row-major matrices");
        EULER_DEBUG_CHECK(row < rows, error_code::index_out_of_bounds,
                         "Row index ", row, " out of range [0, ", rows, ")");
        return &data_[row * cols];
    }
    
    // Size queries
    static constexpr size_type row_count() noexcept { return rows; }
    static constexpr size_type col_count() noexcept { return cols; }
    static constexpr size_type element_count() noexcept { return size; }
    
    // Comparison operators
    bool operator==(const matrix& other) const {
        return std::equal(data_.begin(), data_.end(), other.data_.begin());
    }
    
    bool operator!=(const matrix& other) const {
        return !(*this == other);
    }
    
    // Convert to different storage layout
    template<bool OtherColumnMajor>
    constexpr matrix<T, Rows, Cols, OtherColumnMajor> to_layout() const {
        if constexpr (column_major == OtherColumnMajor) {
            // Same layout, just copy
            return matrix<T, Rows, Cols, OtherColumnMajor>(*this);
        } else {
            // Different layout, need to transpose storage
            matrix<T, Rows, Cols, OtherColumnMajor> result;
            for (size_t i = 0; i < rows; ++i) {
                for (size_t j = 0; j < cols; ++j) {
                    result(i, j) = (*this)(i, j);
                }
            }
            return result;
        }
    }
    
    // Convenience methods
    constexpr auto to_column_major() const {
        return to_layout<true>();
    }
    
    constexpr auto to_row_major() const {
        return to_layout<false>();
    }
    
    // Static factory methods
    static constexpr matrix zero() noexcept {
        return matrix(T(0));
    }
    
    static constexpr matrix identity() noexcept {
        static_assert(Rows == Cols, "Identity matrix requires square dimensions");
        matrix result(T(0));
        for (size_t i = 0; i < Rows; ++i) {
            result(i, i) = T(1);
        }
        return result;
    }
    
    // Create matrix from rows
    static constexpr matrix from_rows(std::initializer_list<std::initializer_list<T>> rows_data) {
        return matrix(rows_data);
    }
    
    // Create matrix from columns
    static constexpr matrix from_cols(std::initializer_list<std::initializer_list<T>> cols_data) {
        EULER_CHECK(cols_data.size() == cols, error_code::dimension_mismatch,
                   "Number of columns (", cols_data.size(), ") doesn't match matrix columns (", cols, ")");
        
        matrix result;
        size_t j = 0;
        for (const auto& col : cols_data) {
            EULER_CHECK(col.size() == rows, error_code::dimension_mismatch,
                       "Column ", j, " has ", col.size(), " elements, expected ", rows);
            size_t i = 0;
            for (const auto& val : col) {
                result(i, j) = val;
                ++i;
            }
            ++j;
        }
        return result;
    }
    
    // Create matrix from flat array in row-major order
    static constexpr matrix from_row_major(std::initializer_list<T> data) {
        EULER_CHECK(data.size() == size, error_code::dimension_mismatch,
                   "Data size (", data.size(), ") doesn't match matrix size (", size, ")");
        
        matrix result;
        auto it = data.begin();
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                result(i, j) = *it++;
            }
        }
        return result;
    }
    
    // Create matrix from flat array in column-major order
    static constexpr matrix from_col_major(std::initializer_list<T> data) {
        EULER_CHECK(data.size() == size, error_code::dimension_mismatch,
                   "Data size (", data.size(), ") doesn't match matrix size (", size, ")");
        
        matrix result;
        if constexpr (column_major) {
            // Direct copy for column-major matrices
            std::copy(data.begin(), data.end(), result.data_.begin());
        } else {
            // Need to transpose for row-major matrices
            auto it = data.begin();
            for (size_t j = 0; j < cols; ++j) {
                for (size_t i = 0; i < rows; ++i) {
                    result(i, j) = *it++;
                }
            }
        }
        return result;
    }
    
private:
    // Aligned storage for SIMD operations
    alignas(simd_alignment_v<T>::value) std::array<T, size> data_;
};

// Type aliases for common matrix types (using default layout)
template<typename T, bool ColumnMajor = default_column_major> 
using matrix2 = matrix<T, 2, 2, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix3 = matrix<T, 3, 3, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix4 = matrix<T, 4, 4, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix2x3 = matrix<T, 2, 3, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix2x4 = matrix<T, 2, 4, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix3x2 = matrix<T, 3, 2, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix3x4 = matrix<T, 3, 4, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix4x2 = matrix<T, 4, 2, ColumnMajor>;
template<typename T, bool ColumnMajor = default_column_major> 
using matrix4x3 = matrix<T, 4, 3, ColumnMajor>;

// Default precision aliases (using default layout)
using mat2 = matrix2<scalar>;
using mat3 = matrix3<scalar>;
using mat4 = matrix4<scalar>;
using mat2x3 = matrix2x3<scalar>;
using mat2x4 = matrix2x4<scalar>;
using mat3x2 = matrix3x2<scalar>;
using mat3x4 = matrix3x4<scalar>;
using mat4x2 = matrix4x2<scalar>;
using mat4x3 = matrix4x3<scalar>;

// Explicit layout aliases for when you need specific storage
template<typename T> using matrix2_row = matrix<T, 2, 2, false>;
template<typename T> using matrix3_row = matrix<T, 3, 3, false>;
template<typename T> using matrix4_row = matrix<T, 4, 4, false>;
template<typename T> using matrix2_col = matrix<T, 2, 2, true>;
template<typename T> using matrix3_col = matrix<T, 3, 3, true>;
template<typename T> using matrix4_col = matrix<T, 4, 4, true>;

// Generic layout aliases
template<typename T, size_t R, size_t C> using matrix_row = matrix<T, R, C, false>;
template<typename T, size_t R, size_t C> using matrix_col = matrix<T, R, C, true>;

// =============================================================================
// Arithmetic
// =============================================================================
// Every operation computes its result at once and returns a value: a matrix, or
// a vector when the result is one. Element-wise operations keep the operand's own
// type (a vector stays a vector); `*` between two vectors of one shape is
// element-wise, as it is between other same-shaped operands whose matrix product
// is undefined; otherwise `*` is the matrix product.
// =============================================================================

namespace detail {

// The matrix a type is, or derives from (vector, column_vector, row_vector)
template<typename T, size_t R, size_t C, bool L>
matrix<T, R, C, L> matrix_base_of(const matrix<T, R, C, L>*);

template<typename A>
using matrix_base_t = decltype(matrix_base_of(static_cast<const std::remove_cvref_t<A>*>(nullptr)));

template<typename A>
using value_of_t = typename matrix_base_t<A>::value_type;

} // namespace detail

/// A matrix, or a type derived from one: vector, column_vector or row_vector.
template<typename A>
concept matrix_like = requires { typename detail::matrix_base_t<A>; };

/// A matrix-like type of one column or one row: a vector, or an N x 1 or 1 x N matrix.
template<typename A>
concept vector_like = matrix_like<A> &&
    (detail::matrix_base_t<A>::rows == 1 || detail::matrix_base_t<A>::cols == 1);

namespace detail {

template<typename A> inline constexpr bool is_vector_kind = false;
template<typename T, size_t N> inline constexpr bool is_vector_kind<vector<T, N>> = true;
template<typename T, size_t N> inline constexpr bool is_vector_kind<column_vector<T, N>> = true;
template<typename T, size_t N> inline constexpr bool is_vector_kind<row_vector<T, N>> = true;

// A vector kind with another number of components
template<typename A, size_t N> struct resized;
template<typename T, size_t M, size_t N> struct resized<vector<T, M>, N> { using type = vector<T, N>; };
template<typename T, size_t M, size_t N> struct resized<column_vector<T, M>, N> { using type = column_vector<T, N>; };
template<typename T, size_t M, size_t N> struct resized<row_vector<T, M>, N> { using type = row_vector<T, N>; };

template<typename A, typename B>
inline constexpr bool same_shape =
    matrix_base_t<A>::rows == matrix_base_t<B>::rows &&
    matrix_base_t<A>::cols == matrix_base_t<B>::cols &&
    std::is_same_v<typename matrix_base_t<A>::value_type, typename matrix_base_t<B>::value_type>;

// The type of an element-wise result: the left operand's, unless only the right one is a vector
template<typename A, typename B>
using elementwise_result_t = std::conditional_t<!is_vector_kind<A> && is_vector_kind<B>, B, A>;

// `a * b` is the matrix product unless both are vector kinds of one shape (then it is element-wise)
template<typename A, typename B>
inline constexpr bool multiplies_as_matrices =
    matrix_base_t<A>::cols == matrix_base_t<B>::rows &&
    std::is_same_v<typename matrix_base_t<A>::value_type, typename matrix_base_t<B>::value_type> &&
    !(is_vector_kind<A> && is_vector_kind<B> && same_shape<A, B>);

template<typename A, typename B>
inline constexpr bool multiplies_elementwise = !multiplies_as_matrices<A, B> && same_shape<A, B>;

// Whether @p V is a vector kind that, resized to @p M elements, is Rows x Cols
template<typename V, size_t M, size_t Rows, size_t Cols>
constexpr bool resized_has_shape() {
    if constexpr (is_vector_kind<V>) {
        using R = typename resized<V, M>::type;
        return matrix_base_t<R>::rows == Rows && matrix_base_t<R>::cols == Cols;
    } else {
        return false;
    }
}

// The product's type: a vector when the result is one and an operand carries that shape
template<typename A, typename B>
constexpr auto product_result_of() {
    using MA = matrix_base_t<A>;
    using MB = matrix_base_t<B>;
    constexpr size_t count = MA::rows * MB::cols;
    if constexpr (resized_has_shape<B, count, MA::rows, MB::cols>()) {
        return std::type_identity<typename resized<B, count>::type>{};
    } else if constexpr (resized_has_shape<A, count, MA::rows, MB::cols>()) {
        return std::type_identity<typename resized<A, count>::type>{};
    } else {
        return std::type_identity<matrix<typename MA::value_type, MA::rows, MB::cols, MA::column_major>>{};
    }
}

template<typename A, typename B>
using product_result_t = typename decltype(product_result_of<A, B>())::type;

// The value @p u as a T, without a cast when it is one already
template<typename T, typename U>
constexpr T to(U u) noexcept {
    if constexpr (std::is_same_v<T, U>) {
        return u;
    } else {
        return static_cast<T>(u);
    }
}

// The type a T element and an S scalar compute in: T, so the scalar converts to the
// element type, except that a floating-point scalar with an integer element computes in
// the scalar's type (the result then truncates back to T)
template<typename T, typename S>
using scalar_compute_t = std::conditional_t<std::is_integral_v<T> && std::is_floating_point_v<S>, S, T>;

// A scalar operand for T elements: any arithmetic type, or T itself (a complex number, an angle)
template<typename S, typename T>
concept scalar_for = std::is_arithmetic_v<S> || std::is_same_v<S, T>;

// Element (i, j) without the debug bounds check: the loops below stay in range
template<typename M>
constexpr const auto& at(const M& m, size_t i, size_t j) noexcept {
    using MM = matrix_base_t<M>;
    if constexpr (MM::column_major) {
        return m.data()[j * MM::rows + i];
    } else {
        return m.data()[i * MM::cols + j];
    }
}

template<typename M>
constexpr auto& at(M& m, size_t i, size_t j) noexcept {
    using MM = matrix_base_t<M>;
    if constexpr (MM::column_major) {
        return m.data()[j * MM::rows + i];
    } else {
        return m.data()[i * MM::cols + j];
    }
}

// The element loops below carry EULER_LOOP_UNROLL: GCC does not unroll them on its own at -O2,
// which keeps small vectors and matrices on the stack instead of in registers.

// Element-wise over two same-shaped operands; a vector's storage is in index order in any layout
template<typename R, typename A, typename B, typename F>
constexpr R zip(const A& a, const B& b, F f) {
    using MA = matrix_base_t<A>;
    using MB = matrix_base_t<B>;
    using MR = matrix_base_t<R>;
    R r;
    if constexpr ((MA::column_major == MR::column_major && MB::column_major == MR::column_major) ||
                  MR::rows == 1 || MR::cols == 1) {
        EULER_LOOP_UNROLL(16)
        for (size_t i = 0; i < MR::size; ++i) {
            r.data()[i] = to<typename MR::value_type>(f(a.data()[i], b.data()[i]));
        }
    } else {
        EULER_LOOP_UNROLL(16)
        for (size_t i = 0; i < MR::rows; ++i) {
            EULER_LOOP_UNROLL(16)
            for (size_t j = 0; j < MR::cols; ++j) {
                at(r, i, j) = to<typename MR::value_type>(f(at(a, i, j), at(b, i, j)));
            }
        }
    }
    return r;
}

// Element-wise over one operand
template<typename A, typename F>
constexpr A map(const A& a, F f) {
    A r;
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < matrix_base_t<A>::size; ++i) {
        r.data()[i] = to<value_of_t<A>>(f(a.data()[i]));
    }
    return r;
}


} // namespace detail

/// Element-wise sum of two matrices (or vectors) of one shape.
template<matrix_like A, matrix_like B>
    requires detail::same_shape<A, B>
constexpr auto operator+(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return x + y; });
}

/// Element-wise difference of two matrices (or vectors) of one shape.
template<matrix_like A, matrix_like B>
    requires detail::same_shape<A, B>
constexpr auto operator-(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return x - y; });
}

/**
 * @brief The matrix product, or the element-wise product of two vectors of one shape
 *
 * `m * v` is a vector, `row * m` a row vector; `u * v` of two vectors multiplies them
 * component by component. Same-shaped matrices whose product is undefined (N x 1 by
 * N x 1) multiply element-wise too.
 */
template<matrix_like A, matrix_like B>
    requires (detail::multiplies_as_matrices<A, B> || detail::multiplies_elementwise<A, B>)
constexpr auto operator*(const A& a, const B& b) {
    if constexpr (detail::multiplies_as_matrices<A, B>) {
        using R = detail::product_result_t<A, B>;
        using MR = detail::matrix_base_t<R>;
        static_assert(MR::rows == detail::matrix_base_t<A>::rows && MR::cols == detail::matrix_base_t<B>::cols);
        constexpr size_t inner = detail::matrix_base_t<A>::cols;
        R r;
        EULER_LOOP_UNROLL(16)
        for (size_t i = 0; i < MR::rows; ++i) {
            EULER_LOOP_UNROLL(16)
            for (size_t j = 0; j < MR::cols; ++j) {
                detail::value_of_t<A> sum{};
                EULER_LOOP_UNROLL(16)
                for (size_t k = 0; k < inner; ++k) {
                    sum += detail::at(a, i, k) * detail::at(b, k, j);
                }
                detail::at(r, i, j) = sum;
            }
        }
        return r;
    } else {
        return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return x * y; });
    }
}

/// Element-wise quotient of two matrices (or vectors) of one shape.
template<matrix_like A, matrix_like B>
    requires detail::same_shape<A, B>
constexpr auto operator/(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return x / y; });
}

/// Negation of every element.
template<matrix_like A>
constexpr std::remove_cvref_t<A> operator-(const A& a) {
    return detail::map(a, [](auto x) { return -x; });
}

/// Every element with @p s added; `s + a` is the same.
template<matrix_like A, typename S>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator+(const A& a, S s) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(detail::to<K>(x) + k); });
}

template<typename S, matrix_like A>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator+(S s, const A& a) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(k + detail::to<K>(x)); });
}

/// Every element less @p s; `s - a` takes each element from @p s.
template<matrix_like A, typename S>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator-(const A& a, S s) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(detail::to<K>(x) - k); });
}

template<typename S, matrix_like A>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator-(S s, const A& a) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(k - detail::to<K>(x)); });
}

/// Every element times @p s; `s * a` is the same.
template<matrix_like A, typename S>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator*(const A& a, S s) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(detail::to<K>(x) * k); });
}

template<typename S, matrix_like A>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator*(S s, const A& a) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(k * detail::to<K>(x)); });
}

/// Every element divided by @p s; `s / a` divides @p s by each element.
template<matrix_like A, typename S>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator/(const A& a, S s) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(detail::to<K>(x) / k); });
}

template<typename S, matrix_like A>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr std::remove_cvref_t<A> operator/(S s, const A& a) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(k / detail::to<K>(x)); });
}

/**
 * @brief `a += b` is `a = a + b`, wherever that is defined
 *
 * So @p b is a matrix or vector of the same shape, or a scalar. `-=`, `*=` and `/=` follow
 * their operators the same way: `*=` multiplies two vectors element-wise, and a matrix by a
 * matrix whose product has its shape.
 */
template<matrix_like A, typename B>
    requires requires(A& a, const B& b) { a = a + b; }
constexpr A& operator+=(A& a, const B& b) {
    a = a + b;
    return a;
}

/// `a -= b` is `a = a - b`, wherever that is defined.
template<matrix_like A, typename B>
    requires requires(A& a, const B& b) { a = a - b; }
constexpr A& operator-=(A& a, const B& b) {
    a = a - b;
    return a;
}

/// `a *= b` is `a = a * b`, wherever that is defined.
template<matrix_like A, typename B>
    requires requires(A& a, const B& b) { a = a * b; }
constexpr A& operator*=(A& a, const B& b) {
    a = a * b;
    return a;
}

/// `a /= b` is `a = a / b`, wherever that is defined.
template<matrix_like A, typename B>
    requires requires(A& a, const B& b) { a = a / b; }
constexpr A& operator/=(A& a, const B& b) {
    a = a / b;
    return a;
}

/// The reciprocal of every element.
template<matrix_like A>
constexpr std::remove_cvref_t<A> reciprocal(const A& a) {
    using T = detail::value_of_t<A>;
    return detail::map(a, [](T x) { return T(1) / x; });
}

/// The reciprocal of every element (reciprocal()).
template<matrix_like A>
constexpr std::remove_cvref_t<A> element_inverse(const A& a) {
    return reciprocal(a);
}

/// @p s raised to every element: element i of the result is pow(s, a[i]), in a's type.
template<typename S, matrix_like A>
    requires std::is_arithmetic_v<S>
std::remove_cvref_t<A> pow(S s, const A& a) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(s);
    return detail::map(a, [k](T x) { return detail::to<T>(std::pow(k, detail::to<K>(x))); });
}

/// pow(s, a): `^` is element-wise power here, not exclusive or.
template<typename S, matrix_like A>
    requires std::is_arithmetic_v<S>
std::remove_cvref_t<A> operator^(S s, const A& a) {
    return pow(s, a);
}

} // namespace euler