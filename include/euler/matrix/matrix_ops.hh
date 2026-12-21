/**
 * @file matrix_ops.hh
 * @brief Matrix functions: transpose, trace, determinant, inverse, powers and element-wise helpers
 * @ingroup MatrixModule
 *
 * Like the operators in matrix.hh, every function computes its result at once and
 * returns a value.
 */
#pragma once

#include <euler/matrix/matrix.hh>
#include <euler/matrix/specialized.hh>
#include <euler/vector/vector.hh>
#include <euler/core/error.hh>
#include <euler/core/approx_equal.hh>
#include <cmath>
#include <type_traits>

namespace euler {

namespace detail {

template<typename A>
inline constexpr bool is_square_2_to_4 =
    matrix_base_t<A>::rows == matrix_base_t<A>::cols &&
    matrix_base_t<A>::rows >= 2 && matrix_base_t<A>::rows <= 4;

} // namespace detail

/// The transpose: element (i, j) of the result is element (j, i) of @p a.
template<matrix_like A>
constexpr auto transpose(const A& a) {
    using M = detail::matrix_base_t<A>;
    matrix<typename M::value_type, M::cols, M::rows, M::column_major> result;
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < M::rows; ++i) {
        EULER_LOOP_UNROLL(16)
        for (size_t j = 0; j < M::cols; ++j) {
            detail::at(result, j, i) = detail::at(a, i, j);
        }
    }
    return result;
}

/// The sum of the diagonal elements of a square matrix.
template<matrix_like A>
    requires (detail::matrix_base_t<A>::rows == detail::matrix_base_t<A>::cols)
constexpr auto trace(const A& a) {
    using M = detail::matrix_base_t<A>;
    typename M::value_type sum{};
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < M::rows; ++i) {
        sum += detail::at(a, i, i);
    }
    return sum;
}

/// The determinant of a 2x2, 3x3 or 4x4 matrix.
template<matrix_like A>
    requires detail::is_square_2_to_4<A>
constexpr auto determinant(const A& a) {
    using M = detail::matrix_base_t<A>;
    using T = typename M::value_type;
    const matrix<T, M::rows, M::rows> m = static_cast<const M&>(a);
    if constexpr (M::rows == 2) {
        return fast_determinant_2x2(m);
    } else if constexpr (M::rows == 3) {
        return fast_determinant_3x3(m);
    } else {
        return fast_determinant_4x4(m);
    }
}

/// The inverse of a 2x2, 3x3 or 4x4 matrix, in its storage layout.
template<matrix_like A>
    requires detail::is_square_2_to_4<A>
auto inverse(const A& a) -> detail::matrix_base_t<A> {
    using M = detail::matrix_base_t<A>;
    using T = typename M::value_type;
    const matrix<T, M::rows, M::rows> m = static_cast<const M&>(a);
    if constexpr (M::rows == 2) {
#ifdef EULER_DEBUG
        T det = fast_determinant_2x2(m);
        EULER_CHECK(std::abs(det) > constants<T>::epsilon, error_code::singular_matrix,
                    "Matrix is singular (determinant = ", det, ")");
#endif
        return M(fast_inverse_2x2(m));
    } else if constexpr (M::rows == 3) {
#ifdef EULER_DEBUG
        T det = fast_determinant_3x3(m);
        EULER_CHECK(std::abs(det) > constants<T>::epsilon, error_code::singular_matrix,
                    "Matrix is singular (determinant = ", det, ")");
#endif
        return M(fast_inverse_3x3(m));
    } else {
        return M(fast_inverse_4x4(m));
    }
}

/// The square matrix @p a to an integer power; a negative one raises its inverse (2x2 to 4x4).
template<matrix_like A>
    requires (detail::matrix_base_t<A>::rows == detail::matrix_base_t<A>::cols)
auto pow(const A& a, int exponent) -> detail::matrix_base_t<A> {
    using M = detail::matrix_base_t<A>;
    M base = a;
    if constexpr (detail::is_square_2_to_4<A>) {
        if (exponent < 0) {
            base = inverse(a);
        }
    } else {
        EULER_CHECK(exponent >= 0, error_code::invalid_argument,
                    "pow: a negative power needs the inverse, which exists for 2x2 to 4x4 matrices");
    }
    // The magnitude as unsigned, so that the lowest int negates too
    unsigned int n = exponent < 0 ? 0u - static_cast<unsigned int>(exponent) : static_cast<unsigned int>(exponent);
    M result = M::identity();
    while (n > 0) {
        if (n & 1u) {
            result = result * base;
        }
        base = base * base;
        n >>= 1;
    }
    return result;
}

/// The outer product: element (i, j) is u[i] * v[j].
template<typename T, size_t M, size_t N>
constexpr auto outer_product(const vector<T, M>& u, const vector<T, N>& v) -> matrix<T, M, N> {
    matrix<T, M, N> result;
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < M; ++i) {
        EULER_LOOP_UNROLL(16)
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = u[i] * v[j];
        }
    }
    return result;
}

/// The Frobenius norm: the square root of the sum of the squared elements.
template<typename T, size_t M, size_t N, bool ColumnMajor>
T frobenius_norm(const matrix<T, M, N, ColumnMajor>& m) {
    T sum = T(0);
    for (size_t i = 0; i < M * N; ++i) {
        sum += m[i] * m[i];
    }
    return std::sqrt(sum);
}

/// Element-wise (Hadamard) product of two matrices of one shape.
template<matrix_like A, matrix_like B>
    requires detail::same_shape<A, B>
constexpr auto hadamard(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return x * y; });
}

/// Element-wise quotient of two matrices of one shape.
template<matrix_like A, matrix_like B>
    requires detail::same_shape<A, B>
constexpr auto hadamard_div(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return x / y; });
}

} // namespace euler
