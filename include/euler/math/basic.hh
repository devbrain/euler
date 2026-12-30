#pragma once

#include <euler/core/types.hh>
#include <euler/core/traits.hh>
#include <euler/core/error.hh>
#include <euler/complex/complex.hh>
#include <euler/vector/vector.hh>
#include <euler/matrix/matrix.hh>
#include <cmath>
#include <type_traits>

namespace euler {

// ============================================================================
// Power and Exponential Functions
// ============================================================================

// ----------------------------------------------------------------------------
// Square root function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto sqrt(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    EULER_CHECK(x >= T(0), error_code::invalid_argument, "sqrt: negative argument ", x);
    if constexpr (std::is_integral_v<T>) {
        return static_cast<T>(std::sqrt(static_cast<double>(x)));
    } else {
        return std::sqrt(x);
    }
}

// Complex version
template<typename T>
inline complex<T> sqrt(const complex<T>& z) {
    T r = z.abs();
    T arg = z.arg().value() / T(2);
    return complex<T>::polar(std::sqrt(r), arg);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> sqrt(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        EULER_CHECK(v[i] >= T(0), error_code::invalid_argument, "sqrt: negative argument at index ", i, ": ", v[i]);
        result[i] = std::sqrt(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> sqrt(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            EULER_CHECK(m(i, j) >= T(0), error_code::invalid_argument, "sqrt: negative argument at (", i, ",", j, "): ", m(i, j));
            result(i, j) = std::sqrt(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Cube root function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto cbrt(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::cbrt(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> cbrt(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::cbrt(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> cbrt(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::cbrt(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Power function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T1, typename T2>
inline auto pow(T1 base, T2 exponent) -> std::enable_if_t<
    std::is_arithmetic_v<T1> && std::is_arithmetic_v<T2>,
    decltype(std::pow(base, exponent))
> {
    // Check for negative base with non-integer exponent
    if constexpr (std::is_floating_point_v<T2>) {
        EULER_CHECK(base >= T1(0) || std::floor(exponent) == exponent, 
                    error_code::invalid_argument, 
                    "pow: negative base ", base, " with non-integer exponent ", exponent);
    }
    return std::pow(base, exponent);
}

// Complex power - base^exponent = exp(exponent * log(base))
template<typename T>
inline complex<T> pow(const complex<T>& base, const complex<T>& exponent) {
    // Handle special case of zero base
    if (base.real() == T(0) && base.imag() == T(0)) {
        if (exponent.real() == T(0) && exponent.imag() == T(0)) {
            return complex<T>(T(1), T(0)); // 0^0 = 1 by convention
        }
        return complex<T>(T(0), T(0)); // 0^z = 0 for z != 0
    }
    // General case: base^exp = exp(exp * log(base))
    return exp(exponent * log(base));
}

// Complex base, real exponent
template<typename T>
inline complex<T> pow(const complex<T>& base, T exponent) {
    return pow(base, complex<T>(exponent, T(0)));
}

// Real base, complex exponent
template<typename T>
inline complex<T> pow(T base, const complex<T>& exponent) {
    return pow(complex<T>(base, T(0)), exponent);
}

// Vector version (pointwise)
template<typename T, size_t N, typename U>
    requires std::is_arithmetic_v<U>
inline vector<T, N> pow(const vector<T, N>& v, U exponent) {
    using K = detail::scalar_compute_t<T, U>;
    const K power = detail::to<K>(exponent);
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        const K x = detail::to<K>(v[i]);
        // Check for negative base with non-integer exponent
        if constexpr (std::is_floating_point_v<K>) {
            EULER_CHECK(x >= K(0) || std::floor(power) == power,
                        error_code::invalid_argument,
                        "pow: negative base at index ", i, ": ", v[i], " with non-integer exponent ", exponent);
        }
        result[i] = detail::to<T>(std::pow(x, power));
    }
    return result;
}

// Vector base and vector exponent (pointwise)
template<typename T, size_t N>
inline vector<T, N> pow(const vector<T, N>& base, const vector<T, N>& exponent) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        // Check for negative base with non-integer exponent
        if constexpr (std::is_floating_point_v<T>) {
            EULER_CHECK(base[i] >= T(0) || std::floor(exponent[i]) == exponent[i], 
                        error_code::invalid_argument, 
                        "pow: negative base at index ", i, ": ", base[i], " with non-integer exponent ", exponent[i]);
        }
        result[i] = std::pow(base[i], exponent[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM, typename U>
    requires std::is_arithmetic_v<U>
inline matrix<T, M, N, CM> pow(const matrix<T, M, N, CM>& m, U exponent) {
    using K = detail::scalar_compute_t<T, U>;
    const K power = detail::to<K>(exponent);
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = detail::to<T>(std::pow(detail::to<K>(m(i, j)), power));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Exponential function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto exp(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::exp(x);
}

// Complex version - e^(a+bi) = e^a * (cos(b) + i*sin(b))
template<typename T>
inline complex<T> exp(const complex<T>& z) {
    T exp_real = std::exp(z.real());
    T cos_imag = std::cos(z.imag());
    T sin_imag = std::sin(z.imag());
    return complex<T>(exp_real * cos_imag, exp_real * sin_imag);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> exp(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::exp(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> exp(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::exp(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Natural logarithm function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto log(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    EULER_CHECK(x > T(0), error_code::invalid_argument, "log: non-positive argument ", x);
    return std::log(x);
}

// Complex version - log(z) = log(|z|) + i*arg(z)
template<typename T>
inline complex<T> log(const complex<T>& z) {
    return complex<T>(std::log(z.abs()), z.arg().value());
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> log(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        EULER_CHECK(v[i] > T(0), error_code::invalid_argument, "log: non-positive argument at index ", i, ": ", v[i]);
        result[i] = std::log(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> log(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            EULER_CHECK(m(i, j) > T(0), error_code::invalid_argument, "log: non-positive argument at (", i, ",", j, "): ", m(i, j));
            result(i, j) = std::log(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Base 2 logarithm function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto log2(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    EULER_CHECK(x > T(0), error_code::invalid_argument, "log2: non-positive argument ", x);
    return std::log2(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> log2(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        EULER_CHECK(v[i] > T(0), error_code::invalid_argument, "log2: non-positive argument at index ", i, ": ", v[i]);
        result[i] = std::log2(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> log2(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::log2(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Base 10 logarithm function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto log10(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    EULER_CHECK(x > T(0), error_code::invalid_argument, "log10: non-positive argument ", x);
    return std::log10(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> log10(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        EULER_CHECK(v[i] > T(0), error_code::invalid_argument, "log10: non-positive argument at index ", i, ": ", v[i]);
        result[i] = std::log10(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> log10(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::log10(m(i, j));
        }
    }
    return result;
}

// ============================================================================
// Rounding and Remainder Functions
// ============================================================================

// ----------------------------------------------------------------------------
// Floor function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto floor(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::floor(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> floor(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::floor(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> floor(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::floor(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Ceiling function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto ceil(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::ceil(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> ceil(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::ceil(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> ceil(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::ceil(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Round function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto round(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::round(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> round(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::round(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> round(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::round(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Truncate function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto trunc(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::trunc(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> trunc(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::trunc(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> trunc(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::trunc(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Fractional part function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto fract(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return x - std::floor(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> fract(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = v[i] - std::floor(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> fract(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = m(i, j) - std::floor(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Modulo function
// ----------------------------------------------------------------------------

namespace detail {
// x - y * floor(x / y): the remainder takes the sign of y; integers divide exactly
template<typename K>
constexpr K floored_mod(K x, K y) {
    if constexpr (std::is_integral_v<K>) {
        K r = detail::to<K>(x % y);
        if (r != K(0) && ((r < K(0)) != (y < K(0)))) {
            r = detail::to<K>(r + y);
        }
        return r;
    } else {
        return x - y * std::floor(x / y);
    }
}
} // namespace detail

// Scalar version
template<typename T>
constexpr auto mod(T x, T y) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    #ifdef EULER_DEBUG
    EULER_CHECK(y != T(0), error_code::invalid_argument, "mod: division by zero");
    #endif
    return detail::floored_mod(x, y);
}

// Vector version (pointwise)
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> mod(const vector<T, N>& v, S divisor) {
    using K = detail::scalar_compute_t<T, S>;
    const K d = detail::to<K>(divisor);
    #ifdef EULER_DEBUG
    EULER_CHECK(d != K(0), error_code::invalid_argument, "mod: division by zero");
    #endif
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = detail::to<T>(detail::floored_mod(detail::to<K>(v[i]), d));
    }
    return result;
}

// Vector-vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> mod(const vector<T, N>& v1, const vector<T, N>& v2) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        #ifdef EULER_DEBUG
        EULER_CHECK(v2[i] != T(0), error_code::invalid_argument, "mod: division by zero at index ", i);
        #endif
        result[i] = detail::floored_mod(v1[i], v2[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> mod(const matrix<T, M, N, CM>& m, S divisor) {
    using K = detail::scalar_compute_t<T, S>;
    const K d = detail::to<K>(divisor);
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = detail::to<T>(detail::floored_mod(detail::to<K>(m(i, j)), d));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Floating-point remainder function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
inline auto fmod(T x, T y) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    #ifdef EULER_DEBUG
    EULER_CHECK(y != T(0), error_code::invalid_argument, "fmod: division by zero");
    #endif
    return std::fmod(x, y);
}

// Vector version (pointwise)
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> fmod(const vector<T, N>& v, S divisor) {
    using K = detail::scalar_compute_t<T, S>;
    const K d = detail::to<K>(divisor);
    #ifdef EULER_DEBUG
    EULER_CHECK(d != K(0), error_code::invalid_argument, "fmod: division by zero");
    #endif
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = detail::to<T>(std::fmod(detail::to<K>(v[i]), d));
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> fmod(const matrix<T, M, N, CM>& m, S divisor) {
    using K = detail::scalar_compute_t<T, S>;
    const K d = detail::to<K>(divisor);
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = detail::to<T>(std::fmod(detail::to<K>(m(i, j)), d));
        }
    }
    return result;
}

// ============================================================================
// Sign and Step Functions
// ============================================================================

// ----------------------------------------------------------------------------
// Sign function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
constexpr auto sign(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return T((T(0) < x) - (x < T(0)));
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> sign(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = sign(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> sign(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = sign(m(i, j));
        }
    }
    return result;
}

// ----------------------------------------------------------------------------
// Step function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
constexpr auto step(T edge, T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return x < edge ? T(0) : T(1);
}

// Vector version (pointwise)
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> step(S edge, const vector<T, N>& v) {
    using K = detail::scalar_compute_t<T, S>;
    const K threshold = detail::to<K>(edge);
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = detail::to<K>(v[i]) < threshold ? T(0) : T(1);
    }
    return result;
}

// Vector edge version (pointwise)
template<typename T, size_t N>
inline vector<T, N> step(const vector<T, N>& edge, const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = step(edge[i], v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> step(S edge, const matrix<T, M, N, CM>& m) {
    using K = detail::scalar_compute_t<T, S>;
    const K threshold = detail::to<K>(edge);
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = detail::to<K>(m(i, j)) < threshold ? T(0) : T(1);
        }
    }
    return result;
}

// ============================================================================
// Additional utility functions
// ============================================================================

/// a(1 - t) + bt: the scalar lerp, under GLSL's name.
template<typename T>
constexpr auto mix(T a, T b, T t) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return a * (T(1) - t) + b * t;
}

/**
 * @brief (1 - t)a + tb, as mix: what lerp gives each component of two vectors
 *
 * It is @p a at t = 0 and @p b at t = 1 exactly. The lerp of two points is a + t(b - a)
 * instead, exact at t = 0 only, and the two can differ by a rounding between.
 */
template<typename T>
constexpr auto lerp(T a, T b, T t) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return mix(a, b, t);
}

// Clamp function
template<typename T>
constexpr auto clamp(T x, T min_val, T max_val) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return x < min_val ? min_val : (x > max_val ? max_val : x);
}

// Saturate function (clamp to [0, 1])
template<typename T>
constexpr auto saturate(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return clamp(x, T(0), T(1));
}

/**
 * @brief Hermite smoothing of @p x between @p edge0 and @p edge1: what smoothstep gives each
 * component of a vector
 *
 * With t = (x - edge0) / (edge1 - edge0) clamped to [0, 1], it is t * t * (3 - 2t): 0 up to
 * @p edge0, 1 from @p edge1, and smooth between.
 */
template<typename T>
constexpr auto smoothstep(T edge0, T edge1, T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    const T t = clamp((x - edge0) / (edge1 - edge0), T(0), T(1));
    return t * t * (T(3) - T(2) * t);
}

// Vector version
template<typename T, size_t N>
inline vector<T, N> saturate(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = saturate(v[i]);
    }
    return result;
}

// Matrix version
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> saturate(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = saturate(m(i, j));
        }
    }
    return result;
}

// Reciprocal function
template<typename T>
constexpr auto rcp(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    #ifdef EULER_DEBUG
    EULER_CHECK(x != T(0), error_code::invalid_argument, "rcp: division by zero");
    #endif
    return T(1) / x;
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> rcp(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        #ifdef EULER_DEBUG
        EULER_CHECK(v[i] != T(0), error_code::invalid_argument, "rcp: division by zero at index ", i);
        #endif
        result[i] = T(1) / v[i];
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> rcp(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            #ifdef EULER_DEBUG
            EULER_CHECK(m(i, j) != T(0), error_code::invalid_argument, "rcp: division by zero at (", i, ",", j, ")");
            #endif
            result(i, j) = T(1) / m(i, j);
        }
    }
    return result;
}

// ============================================================================
// Special functions for numerical stability
// ============================================================================

// log(1 + x) for small x
template<typename T>
inline auto log1p(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::log1p(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> log1p(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::log1p(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> log1p(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::log1p(m(i, j));
        }
    }
    return result;
}

// exp(x) - 1 for small x
template<typename T>
inline auto expm1(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return std::expm1(x);
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> expm1(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::expm1(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> expm1(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::expm1(m(i, j));
        }
    }
    return result;
}

// ============================================================================
// Absolute value function
// ============================================================================

// Scalar version
template<typename T>
constexpr auto abs(T x) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    if constexpr (std::is_unsigned_v<T>) {
        return x;
    } else if constexpr (std::is_integral_v<T>) {
        return x < T(0) ? T(-x) : x;
    } else {
        // std::abs is constexpr only from C++23: -0 and 0 both give 0 here, as std::abs gives
        if (std::is_constant_evaluated()) {
            return x < T(0) ? -x : (x == T(0) ? T(0) : x);
        }
        return std::abs(x);
    }
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> abs(const vector<T, N>& v) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::abs(v[i]);
    }
    return result;
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> abs(const matrix<T, M, N, CM>& m) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = std::abs(m(i, j));
        }
    }
    return result;
}

// ============================================================================
// Minimum and Maximum functions
// ============================================================================

// ----------------------------------------------------------------------------
// Minimum function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
constexpr auto min(T a, T b) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return a < b ? a : b;
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> min(const vector<T, N>& a, const vector<T, N>& b) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = min(a[i], b[i]);
    }
    return result;
}

// Vector-scalar version
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> min(const vector<T, N>& v, S value) {
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(value);
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        const K x = detail::to<K>(v[i]);
        result[i] = detail::to<T>(x < k ? x : k);
    }
    return result;
}

// Scalar-vector version
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> min(S value, const vector<T, N>& v) {
    return min(v, value);
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> min(const matrix<T, M, N, CM>& a, const matrix<T, M, N, CM>& b) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = min(a(i, j), b(i, j));
        }
    }
    return result;
}

// Matrix-scalar version
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> min(const matrix<T, M, N, CM>& m, S value) {
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(value);
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            const K x = detail::to<K>(m(i, j));
            result(i, j) = detail::to<T>(x < k ? x : k);
        }
    }
    return result;
}

// Scalar-matrix version
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> min(S value, const matrix<T, M, N, CM>& m) {
    return min(m, value);
}

// ----------------------------------------------------------------------------
// Maximum function
// ----------------------------------------------------------------------------

// Scalar version
template<typename T>
constexpr auto max(T a, T b) -> std::enable_if_t<std::is_arithmetic_v<T>, T> {
    return a > b ? a : b;
}

// Vector version (pointwise)
template<typename T, size_t N>
inline vector<T, N> max(const vector<T, N>& a, const vector<T, N>& b) {
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = max(a[i], b[i]);
    }
    return result;
}

// Vector-scalar version
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> max(const vector<T, N>& v, S value) {
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(value);
    vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        const K x = detail::to<K>(v[i]);
        result[i] = detail::to<T>(x > k ? x : k);
    }
    return result;
}

// Scalar-vector version
template<typename T, size_t N, typename S>
    requires detail::scalar_for<S, T>
inline vector<T, N> max(S value, const vector<T, N>& v) {
    return max(v, value);
}

// Matrix version (pointwise)
template<typename T, size_t M, size_t N, bool CM>
inline matrix<T, M, N, CM> max(const matrix<T, M, N, CM>& a, const matrix<T, M, N, CM>& b) {
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result(i, j) = max(a(i, j), b(i, j));
        }
    }
    return result;
}

// Matrix-scalar version
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> max(const matrix<T, M, N, CM>& m, S value) {
    using K = detail::scalar_compute_t<T, S>;
    const K k = detail::to<K>(value);
    matrix<T, M, N, CM> result;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            const K x = detail::to<K>(m(i, j));
            result(i, j) = detail::to<T>(x > k ? x : k);
        }
    }
    return result;
}

// Scalar-matrix version
template<typename T, size_t M, size_t N, bool CM, typename S>
    requires detail::scalar_for<S, T>
inline matrix<T, M, N, CM> max(S value, const matrix<T, M, N, CM>& m) {
    return max(m, value);
}

// ============================================================================
// Element-wise power operator
// ============================================================================

/// pow(base, exponent): `^` is element-wise power here, not exclusive or.
template<typename T, size_t N, typename S>
    requires std::is_arithmetic_v<S>
inline vector<T, N> operator^(const vector<T, N>& base, S exponent) {
    return pow(base, exponent);
}

} // namespace euler