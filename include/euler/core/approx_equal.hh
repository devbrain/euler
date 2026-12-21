#pragma once

#include <euler/core/traits.hh>
#include <euler/core/types.hh>
#include <euler/matrix/matrix.hh>
#include <type_traits>
#include <cmath>

namespace euler {

// Forward declarations
template<typename T, size_t N> class vector;
template<typename T, size_t Rows, size_t Cols, bool RowMajor> class matrix;
template<typename T, typename Unit> class angle;
template<typename T> class complex;

// A vector, or a matrix of one row or one column
template<typename T>
constexpr bool is_vector_or_vector_like_v = vector_like<T>;

// Remove conflicting are_dimensions_compatible template
template<typename T1, typename T2>
struct are_dimensions_compatible;


// Trait to check if type is an angle
template<typename T>
struct is_angle_type : std::false_type {};

template<typename T, typename Unit>
struct is_angle_type<angle<T, Unit>> : std::true_type {};

template<typename T>
constexpr bool is_angle_type_v = is_angle_type<std::decay_t<T>>::value;

// Trait to check if type is complex
template<typename T>
struct is_complex_type : std::false_type {};

template<typename T>
struct is_complex_type<complex<T>> : std::true_type {};

template<typename T>
constexpr bool is_complex_type_v = is_complex_type<std::decay_t<T>>::value;

// Helper to check scalar types (including angles and complex)
template<typename T>
constexpr bool is_scalar_v = std::is_arithmetic_v<std::decay_t<T>> || is_angle_type_v<T> || is_complex_type_v<T>;

// The number of components of a vector or vector-like matrix
template<typename T>
constexpr size_t get_vector_size() {
    if constexpr (vector_like<T>) {
        return detail::matrix_base_t<T>::size;
    }
    return 0;
}

// Check if two types have compatible dimensions
template<typename T1, typename T2>
constexpr bool have_compatible_dimensions() {
    if constexpr (is_scalar_v<T1> && is_scalar_v<T2>) {
        return true;
    }
    else if constexpr (is_vector_or_vector_like_v<T1> && is_vector_or_vector_like_v<T2>) {
        return get_vector_size<T1>() == get_vector_size<T2>();
    }
    else if constexpr (matrix_like<T1> && matrix_like<T2> &&
                       !is_vector_or_vector_like_v<T1> && !is_vector_or_vector_like_v<T2>) {
        return detail::matrix_base_t<T1>::rows == detail::matrix_base_t<T2>::rows &&
               detail::matrix_base_t<T1>::cols == detail::matrix_base_t<T2>::cols;
    }
    else {
        return false;
    }
}

// Generic approx_equal function
// Helper to get value type
template<typename T, typename = void>
struct get_value_type {
    using type = T;  // For scalars
};

// For matrices and vectors
template<typename T>
struct get_value_type<T, std::enable_if_t<matrix_like<T>>> {
    using type = detail::value_of_t<T>;
};

// For angle types
template<typename T>
struct get_value_type<T, std::enable_if_t<is_angle_type_v<T>>> {
    using type = typename std::decay_t<T>::value_type;
};

// For complex types
template<typename T>
struct get_value_type<T, std::enable_if_t<is_complex_type_v<T>>> {
    using type = typename std::decay_t<T>::value_type;
};


template<typename T>
using get_value_type_t = typename get_value_type<T>::type;

// constexpr-friendly magnitude (std::abs is not constexpr in C++20).
template<typename T>
constexpr T approx_abs(T x) noexcept {
    return x < T(0) ? -x : x;
}

// Generic approximate equality comparison of scalars, angles, complex numbers, vectors and
// matrices, element by element
// The tolerance is any arithmetic type, converted to the elements' type
template<typename T1, typename T2,
         typename S = std::common_type_t<get_value_type_t<T1>, get_value_type_t<T2>>,
         typename = std::enable_if_t<have_compatible_dimensions<T1, T2>()>>
constexpr bool approx_equal(const T1& a, const T2& b, S tolerance_arg = constants<S>::epsilon) {
    
    using value_type = std::common_type_t<get_value_type_t<T1>, get_value_type_t<T2>>;
    const value_type tolerance = detail::to<value_type>(tolerance_arg);
    
    // Static asserts for better error messages
    static_assert(have_compatible_dimensions<T1, T2>(), 
                  "approx_equal: Incompatible dimensions for comparison");
    
    if constexpr (is_vector_or_vector_like_v<T1> && is_vector_or_vector_like_v<T2>) {
        static_assert(get_vector_size<T1>() == get_vector_size<T2>(),
                      "approx_equal: Vector dimensions must match");
    }
    else if constexpr (matrix_like<T1> && matrix_like<T2> &&
                       !is_vector_or_vector_like_v<T1> && !is_vector_or_vector_like_v<T2>) {
        static_assert(detail::matrix_base_t<T1>::rows == detail::matrix_base_t<T2>::rows,
                      "approx_equal: Matrix row dimensions must match");
        static_assert(detail::matrix_base_t<T1>::cols == detail::matrix_base_t<T2>::cols,
                      "approx_equal: Matrix column dimensions must match");
    }
    
    // Handle scalar comparison
    if constexpr (is_scalar_v<T1> && is_scalar_v<T2>) {
        // Handle complex comparison
        if constexpr (is_complex_type_v<T1> || is_complex_type_v<T2>) {
            // If both are complex
            if constexpr (is_complex_type_v<T1> && is_complex_type_v<T2>) {
                return approx_abs(a.real() - b.real()) <= tolerance && 
                       approx_abs(a.imag() - b.imag()) <= tolerance;
            }
            // If only one is complex, convert the other to complex
            else if constexpr (is_complex_type_v<T1>) {
                value_type b_val;
                if constexpr (is_angle_type_v<T2>) {
                    b_val = static_cast<value_type>(b.value());
                } else {
                    b_val = static_cast<value_type>(b);
                }
                return approx_abs(a.real() - b_val) <= tolerance && 
                       approx_abs(a.imag()) <= tolerance;
            }
            else { // T2 is complex
                value_type a_val;
                if constexpr (is_angle_type_v<T1>) {
                    a_val = static_cast<value_type>(a.value());
                } else {
                    a_val = static_cast<value_type>(a);
                }
                return approx_abs(a_val - b.real()) <= tolerance && 
                       approx_abs(b.imag()) <= tolerance;
            }
        }
        // Handle angle/scalar comparison
        else {
            // Extract values, handling both regular scalars and angles
            value_type val_a, val_b;
            if constexpr (is_angle_type_v<T1>) {
                val_a = static_cast<value_type>(a.value());
            } else {
                val_a = static_cast<value_type>(a);
            }
            
            if constexpr (is_angle_type_v<T2>) {
                val_b = static_cast<value_type>(b.value());
            } else {
                val_b = static_cast<value_type>(b);
            }
            
            return approx_abs(val_a - val_b) <= tolerance;
        }
    }
    // Vectors: a vector's components are contiguous in any layout, a row against a column too
    else if constexpr (is_vector_or_vector_like_v<T1> && is_vector_or_vector_like_v<T2>) {
        constexpr size_t size = get_vector_size<T1>();
        for (size_t i = 0; i < size; ++i) {
            if (approx_abs(detail::to<value_type>(a.data()[i]) - detail::to<value_type>(b.data()[i])) > tolerance) {
                return false;
            }
        }
        return true;
    }
    // Matrices, element (i, j) against element (i, j) whatever the layouts
    else if constexpr (matrix_like<T1> && matrix_like<T2> &&
                       !is_vector_or_vector_like_v<T1> && !is_vector_or_vector_like_v<T2>) {
        for (size_t i = 0; i < detail::matrix_base_t<T1>::rows; ++i) {
            for (size_t j = 0; j < detail::matrix_base_t<T1>::cols; ++j) {
                if (approx_abs(detail::to<value_type>(detail::at(a, i, j)) -
                               detail::to<value_type>(detail::at(b, i, j))) > tolerance) {
                    return false;
                }
            }
        }
        return true;
    }
    else {
        // This should never be reached due to SFINAE, but needed for completeness
        return false;
    }
}

} // namespace euler

// Include headers after namespace to avoid circular dependencies
#include <euler/vector/vector.hh>
#include <euler/angles/angle.hh>
#include <euler/complex/complex.hh>