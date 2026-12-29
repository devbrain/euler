/**
 * @file vector_ops.hh
 * @brief Vector functions: dot and cross products, lengths, normalization, interpolation, bases
 * @ingroup VectorModule
 *
 * Every function computes its result at once and returns a value. One that returns a
 * vector returns its first vector argument's type (a column_vector stays one).
 */
#pragma once

#include <euler/vector/vector.hh>
#include <euler/core/types.hh>
#include <euler/core/error.hh>
#include <algorithm>
#include <cmath>
#include <utility>
#include <tuple>
#include <type_traits>

namespace euler {

namespace detail {

template<typename A>
inline constexpr size_t dimension_v = matrix_base_t<A>::size;

template<typename A, typename B>
inline constexpr bool same_dimension =
    dimension_v<A> == dimension_v<B> && std::is_same_v<value_of_t<A>, value_of_t<B>>;

} // namespace detail

// -----------------------------------------------------------------------------
// Products and lengths
// -----------------------------------------------------------------------------

/// The cross product of two 3D vectors.
template<typename T>
constexpr vector<T, 3> cross(const vector<T, 3>& a, const vector<T, 3>& b) {
    return vector<T, 3>(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    );
}

/// The 2D cross product: the z of the 3D one, a scalar.
template<typename T>
constexpr T cross(const vector<T, 2>& a, const vector<T, 2>& b) {
    return a.x() * b.y() - a.y() * b.x();
}

/// The dot product of two vectors of one dimension.
template<vector_like A, vector_like B>
    requires detail::same_dimension<A, B>
constexpr auto dot(const A& a, const B& b) {
    detail::value_of_t<A> result{};
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < detail::dimension_v<A>; ++i) {
        result += a.data()[i] * b.data()[i];
    }
    return result;
}

template<vector_like A>
constexpr auto length_squared(const A& v) {
    return dot(v, v);
}

/// The length, in the element type as v.length() gives it.
template<vector_like A>
auto length(const A& v) -> detail::value_of_t<A> {
    return detail::to<detail::value_of_t<A>>(std::sqrt(length_squared(v)));
}

template<vector_like A, vector_like B>
    requires detail::same_shape<A, B>
auto distance(const A& a, const B& b) -> detail::value_of_t<A> {
    return length(b - a);
}

template<vector_like A, vector_like B>
    requires detail::same_shape<A, B>
auto distance_squared(const A& a, const B& b) {
    return length_squared(b - a);
}

// -----------------------------------------------------------------------------
// Directions
// -----------------------------------------------------------------------------

/// @p v scaled to length 1; a zero vector stays zero.
template<vector_like A>
std::remove_cvref_t<A> normalize(const A& v) {
    using T = detail::value_of_t<A>;
    const T sum = length_squared(v);
    const T inv_length = sum <= T(0) ? T(0) : T(1) / std::sqrt(sum);
    return detail::map(v, [inv_length](T x) { return x * inv_length; });
}

/// @p incident reflected about the plane of @p normal: i - 2 dot(i, n) n.
template<vector_like A, vector_like B>
    requires detail::same_dimension<A, B>
std::remove_cvref_t<A> reflect(const A& incident, const B& normal) {
    using T = detail::value_of_t<A>;
    const T two_dot = T(2) * dot(incident, normal);
    std::remove_cvref_t<A> result;
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < detail::dimension_v<A>; ++i) {
        result.data()[i] = incident.data()[i] - two_dot * normal.data()[i];
    }
    return result;
}

/// @p incident refracted through @p normal with the ratio of indices @p eta; zero on total internal reflection.
template<vector_like A, vector_like B, typename S>
    requires (detail::same_dimension<A, B> && std::is_arithmetic_v<S>)
std::remove_cvref_t<A> refract(const A& incident, const B& normal, S eta) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K ratio = detail::to<K>(eta);
    const K n_dot_i = detail::to<K>(dot(normal, incident));
    const K k = detail::to<K>(K(1) - ratio * ratio * (K(1) - n_dot_i * n_dot_i));
    std::remove_cvref_t<A> result;
    if (k < K(0)) {
        return result;  // total internal reflection
    }
    const K along_normal = detail::to<K>(ratio * n_dot_i + detail::to<K>(std::sqrt(k)));
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < detail::dimension_v<A>; ++i) {
        result.data()[i] = detail::to<T>(ratio * detail::to<K>(incident.data()[i]) -
                                         along_normal * detail::to<K>(normal.data()[i]));
    }
    return result;
}

/// @p n turned to face against @p i: n if dot(i, nref) < 0, else -n.
template<vector_like N, vector_like I, vector_like R>
    requires (detail::same_dimension<N, I> && detail::same_dimension<N, R>)
std::remove_cvref_t<N> faceforward(const N& n, const I& i, const R& nref) {
    using T = detail::value_of_t<N>;
    const T sign = dot(i, nref) < T(0) ? T(1) : T(-1);
    return detail::map(n, [sign](T x) { return sign * x; });
}

/// The projection of @p a onto @p b. ENFORCE (EULER_CHECK): @p b is not zero.
template<vector_like A, vector_like B>
    requires detail::same_shape<A, B>
auto project(const A& a, const B& b) {
    using T = detail::value_of_t<A>;
    const T b_len_sq = length_squared(b);
    EULER_CHECK(b_len_sq > T(0), error_code::invalid_argument,
               "Cannot project onto zero-length vector");
    const T scale = b_len_sq <= T(0) ? T(0) : dot(a, b) / b_len_sq;
    detail::elementwise_result_t<A, B> result;
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < detail::dimension_v<A>; ++i) {
        result.data()[i] = scale * b.data()[i];
    }
    return result;
}

/// What is left of @p a after its projection onto @p b: a - project(a, b).
template<vector_like A, vector_like B>
    requires detail::same_shape<A, B>
auto reject(const A& a, const B& b) {
    return a - project(a, b);
}

/// The angle between two non-zero vectors, in radians as a plain number.
template<vector_like A, vector_like B>
    requires detail::same_dimension<A, B>
auto angle_between(const A& a, const B& b) {
    using T = detail::value_of_t<A>;
    const T d = dot(a, b);
    const T len_a = length(a);
    const T len_b = length(b);
    EULER_CHECK(len_a > T(0) && len_b > T(0), error_code::invalid_argument,
               "Cannot compute angle with zero-length vector");
    // Clamp to handle numerical errors
    const T cos_angle = std::max(T(-1), std::min(T(1), d / (len_a * len_b)));
    return std::acos(cos_angle);
}

// -----------------------------------------------------------------------------
// Component-wise
// -----------------------------------------------------------------------------

/**
 * @brief (1 - t)a + tb, component by component, as the scalar lerp and mix
 *
 * It is @p a at t = 0 and @p b at t = 1 exactly. The lerp of two points is a + t(b - a)
 * instead, exact at t = 0 only, and the two can differ by a rounding between.
 */
template<vector_like A, vector_like B, typename S>
    requires (detail::same_shape<A, B> && std::is_arithmetic_v<S>)
auto lerp(const A& a, const B& b, S t) {
    using T = detail::value_of_t<A>;
    using K = detail::scalar_compute_t<T, S>;
    const K tt = detail::to<K>(t);
    const K one_minus_t = K(1) - tt;
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [tt, one_minus_t](T x, T y) {
        return detail::to<T>(one_minus_t * detail::to<K>(x) + tt * detail::to<K>(y));
    });
}

template<vector_like A, vector_like B>
    requires detail::same_shape<A, B>
auto min(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return std::min(x, y); });
}

template<vector_like A, vector_like B>
    requires detail::same_shape<A, B>
auto max(const A& a, const B& b) {
    return detail::zip<detail::elementwise_result_t<A, B>>(a, b, [](auto x, auto y) { return std::max(x, y); });
}

template<vector_like A>
    requires std::is_arithmetic_v<detail::value_of_t<A>>
std::remove_cvref_t<A> abs(const A& v) {
    return detail::map(v, [](auto x) { return std::abs(x); });
}

/// Every component of @p v clamped to [lo, hi]; each bound is a scalar or a vector.
template<vector_like A, typename Lo, typename Hi>
std::remove_cvref_t<A> clamp(const A& v, const Lo& lo, const Hi& hi) {
    using T = detail::value_of_t<A>;
    const auto bound = [](const auto& b, size_t i) -> T {
        if constexpr (detail::scalar_for<std::remove_cvref_t<decltype(b)>, T>) {
            return detail::to<T>(b);
        } else {
            return b.data()[i];
        }
    };
    std::remove_cvref_t<A> result;
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < detail::dimension_v<A>; ++i) {
        result.data()[i] = std::min(std::max(v.data()[i], bound(lo, i)), bound(hi, i));
    }
    return result;
}

/// Hermite smoothing of @p x between @p edge0 and @p edge1 (scalars or vectors).
template<typename Edge0, typename Edge1, vector_like A>
std::remove_cvref_t<A> smoothstep(const Edge0& edge0, const Edge1& edge1, const A& x) {
    using T = detail::value_of_t<A>;
    const std::remove_cvref_t<A> t = clamp((x - edge0) / (edge1 - edge0), T(0), T(1));
    return t * t * (T(3) - T(2) * t);
}

// -----------------------------------------------------------------------------
// Comparison
// -----------------------------------------------------------------------------

template<vector_like A, typename S = detail::value_of_t<A>>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr bool approx_equal(const A& a, const A& b, S eps = constants<S>::epsilon) {
    using K = detail::scalar_compute_t<detail::value_of_t<A>, S>;
    const K tolerance = detail::to<K>(eps);
    EULER_LOOP_UNROLL(16)
    for (size_t i = 0; i < detail::dimension_v<A>; ++i) {
        const K x = detail::to<K>(a.data()[i]);
        const K y = detail::to<K>(b.data()[i]);
        // The larger less the smaller: no wrap for unsigned elements, and constexpr unlike std::abs
        if (detail::to<K>(x > y ? x - y : y - x) > tolerance) {
            return false;
        }
    }
    return true;
}

template<vector_like A, typename S = detail::value_of_t<A>>
    requires detail::scalar_for<S, detail::value_of_t<A>>
constexpr bool approx_zero(const A& v, S eps = constants<S>::epsilon) {
    using K = detail::scalar_compute_t<detail::value_of_t<A>, S>;
    const K tolerance = detail::to<K>(eps);
    return detail::to<K>(length_squared(v)) <= detail::to<K>(tolerance * tolerance);
}

// -----------------------------------------------------------------------------
// Orthonormal bases
// -----------------------------------------------------------------------------
// orthonormalize() rewrites vectors it is given as variables, and returns the
// basis when given values (const vectors or results of other operations).

/// Gram-Schmidt in place.
template<typename T>
void orthonormalize(vector<T, 2>& v0, vector<T, 2>& v1) {
    v0 = normalize(v0);
    v1 = normalize(v1 - project(v1, v0));
}

/// Gram-Schmidt of values, returned.
template<typename T>
std::pair<vector<T, 2>, vector<T, 2>> orthonormalize(const vector<T, 2>& v0, const vector<T, 2>& v1) {
    vector<T, 2> r0 = v0;
    vector<T, 2> r1 = v1;
    orthonormalize(r0, r1);
    return std::make_pair(r0, r1);
}

/// Gram-Schmidt in place.
template<typename T>
void orthonormalize(vector<T, 3>& v0, vector<T, 3>& v1, vector<T, 3>& v2) {
    v0 = normalize(v0);
    v1 = normalize(v1 - project(v1, v0));
    v2 = normalize(v2 - project(v2, v0) - project(v2, v1));
}

/// Gram-Schmidt of values, returned.
template<typename T>
std::tuple<vector<T, 3>, vector<T, 3>, vector<T, 3>>
orthonormalize(const vector<T, 3>& v0, const vector<T, 3>& v1, const vector<T, 3>& v2) {
    vector<T, 3> r0 = v0;
    vector<T, 3> r1 = v1;
    vector<T, 3> r2 = v2;
    orthonormalize(r0, r1, r2);
    return std::make_tuple(r0, r1, r2);
}

/// Gram-Schmidt in place.
template<typename T>
void orthonormalize(vector<T, 4>& v0, vector<T, 4>& v1, vector<T, 4>& v2, vector<T, 4>& v3) {
    v0 = normalize(v0);
    v1 = normalize(v1 - project(v1, v0));
    v2 = normalize(v2 - project(v2, v0) - project(v2, v1));
    v3 = normalize(v3 - project(v3, v0) - project(v3, v1) - project(v3, v2));
}

/// Gram-Schmidt of values, returned.
template<typename T>
std::tuple<vector<T, 4>, vector<T, 4>, vector<T, 4>, vector<T, 4>>
orthonormalize(const vector<T, 4>& v0, const vector<T, 4>& v1, const vector<T, 4>& v2, const vector<T, 4>& v3) {
    vector<T, 4> r0 = v0;
    vector<T, 4> r1 = v1;
    vector<T, 4> r2 = v2;
    vector<T, 4> r3 = v3;
    orthonormalize(r0, r1, r2, r3);
    return std::make_tuple(r0, r1, r2, r3);
}

/// The 2D tangent of normal @p n: n turned a quarter.
template<typename T>
void build_orthonormal_basis(const vector<T, 2>& n, vector<T, 2>& t) {
    t = vector<T, 2>(-n.y(), n.x());
}

/// The 3D tangent and bitangent of normal @p n.
template<typename T>
void build_orthonormal_basis(const vector<T, 3>& n, vector<T, 3>& t, vector<T, 3>& b) {
    // Choose t perpendicular to n
    if (std::abs(n.x()) < T(0.9)) {
        t = cross(n, vector<T, 3>::unit_x());
    } else {
        t = cross(n, vector<T, 3>::unit_y());
    }
    t = normalize(t);
    b = cross(n, t);
}

/// Three 4D vectors orthogonal to normal @p n and to each other.
template<typename T>
void build_orthonormal_basis(const vector<T, 4>& n, vector<T, 4>& t, vector<T, 4>& b, vector<T, 4>& c) {
    // Start with standard basis vectors and orthogonalize
    vector<T, 4> candidates[4] = {
        vector<T, 4>::unit_x(),
        vector<T, 4>::unit_y(),
        vector<T, 4>::unit_z(),
        vector<T, 4>::unit_w()
    };

    // Find the candidate most orthogonal to n
    int best_idx = 0;
    T min_dot = std::abs(dot(n, candidates[0]));
    for (int i = 1; i < 4; ++i) {
        T d = std::abs(dot(n, candidates[i]));
        if (d < min_dot) {
            min_dot = d;
            best_idx = i;
        }
    }

    // Use Gram-Schmidt to build the rest
    t = normalize(candidates[best_idx] - project(candidates[best_idx], n));

    // Find next best candidate
    int next_idx = (best_idx + 1) % 4;
    min_dot = std::abs(dot(candidates[next_idx], n)) + std::abs(dot(candidates[next_idx], t));
    for (int i = 0; i < 4; ++i) {
        if (i != best_idx) {
            T d = std::abs(dot(candidates[i], n)) + std::abs(dot(candidates[i], t));
            if (d < min_dot) {
                min_dot = d;
                next_idx = i;
            }
        }
    }

    b = normalize(candidates[next_idx] - project(candidates[next_idx], n) - project(candidates[next_idx], t));

    // The fourth vector - find the remaining one
    for (int i = 0; i < 4; ++i) {
        if (i != best_idx && i != next_idx) {
            vector<T, 4> temp = candidates[i] - project(candidates[i], n) - project(candidates[i], t) -
                                project(candidates[i], b);
            T temp_len = length(temp);
            if (temp_len > constants<T>::epsilon) {  // Check if not degenerate
                c = temp / temp_len;
            } else {
                // Fallback: use a different candidate
                for (int j = 0; j < 4; ++j) {
                    if (j != i && j != best_idx && j != next_idx) {
                        c = normalize(candidates[j] - project(candidates[j], n) - project(candidates[j], t) -
                                      project(candidates[j], b));
                        break;
                    }
                }
            }
            break;
        }
    }
}

/// The basis of a 2D normal (normalized first unless zero): (normal, tangent).
template<vector_like A>
    requires (detail::dimension_v<A> == 2)
auto build_orthonormal_basis(const A& n) {
    using T = detail::value_of_t<A>;
    vector<T, 2> normal = n;
    const T len = length(normal);
    if (len > constants<T>::epsilon) {
        normal = normal / len;
    }
    vector<T, 2> tangent;
    build_orthonormal_basis(normal, tangent);
    return std::make_pair(normal, tangent);
}

/// The basis of a 3D normal (normalized first unless zero): (normal, tangent, bitangent).
template<vector_like A>
    requires (detail::dimension_v<A> == 3)
auto build_orthonormal_basis(const A& n) {
    using T = detail::value_of_t<A>;
    vector<T, 3> normal = n;
    const T len = length(normal);
    if (len > constants<T>::epsilon) {
        normal = normal / len;
    }
    vector<T, 3> tangent;
    vector<T, 3> bitangent;
    build_orthonormal_basis(normal, tangent, bitangent);
    return std::make_tuple(normal, tangent, bitangent);
}

/// The basis of a 4D normal (normalized first unless zero): the normal and three vectors orthogonal to it.
template<vector_like A>
    requires (detail::dimension_v<A> == 4)
auto build_orthonormal_basis(const A& n) {
    using T = detail::value_of_t<A>;
    vector<T, 4> normal = n;
    const T len = length(normal);
    if (len > constants<T>::epsilon) {
        normal = normal / len;
    }
    vector<T, 4> tangent;
    vector<T, 4> bitangent;
    vector<T, 4> tritangent;
    build_orthonormal_basis(normal, tangent, bitangent, tritangent);
    return std::make_tuple(normal, tangent, bitangent, tritangent);
}

} // namespace euler
