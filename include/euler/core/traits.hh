#pragma once

#include <euler/core/types.hh>
#include <type_traits>

namespace euler {

// Forward declarations
template<typename T, size_t Rows, size_t Cols, bool ColumnMajor> class matrix;
template<typename T, size_t N> class vector;
template<typename T, size_t N> class column_vector;
template<typename T, size_t N> class row_vector;

// Type trait to check if a type is a matrix
template<typename T>
struct is_matrix : std::false_type {};

template<typename T, size_t R, size_t C, bool ColumnMajor>
struct is_matrix<matrix<T, R, C, ColumnMajor>> : std::true_type {};

// Vector types are also matrices
template<typename T, size_t N>
struct is_matrix<vector<T, N>> : std::true_type {};

template<typename T, size_t N>
struct is_matrix<column_vector<T, N>> : std::true_type {};

template<typename T, size_t N>
struct is_matrix<row_vector<T, N>> : std::true_type {};

template<typename T>
constexpr bool is_matrix_v = is_matrix<T>::value;

// Get dimensions of a matrix type
template<typename T>
struct matrix_traits {
    static constexpr bool is_matrix = false;
    static constexpr size_t rows = 0;
    static constexpr size_t cols = 0;
    using value_type = void;
};

template<typename T, size_t R, size_t C, bool ColumnMajor>
struct matrix_traits<matrix<T, R, C, ColumnMajor>> {
    static constexpr bool is_matrix = true;
    static constexpr size_t rows = R;
    static constexpr size_t cols = C;
    static constexpr bool column_major = ColumnMajor;
    using value_type = T;
};

// Specialization for vector
template<typename T, size_t N>
struct matrix_traits<vector<T, N>> {
    static constexpr bool is_matrix = true;
    #ifndef EULER_DEFAULT_MATRIX_LAYOUT_ROW_MAJOR
        static constexpr size_t rows = N;
        static constexpr size_t cols = 1;
        static constexpr bool column_major = true;
    #else
        static constexpr size_t rows = 1;
        static constexpr size_t cols = N;
        static constexpr bool column_major = false;
    #endif
    using value_type = T;
};

// Specialization for column_vector
template<typename T, size_t N>
struct matrix_traits<column_vector<T, N>> {
    static constexpr bool is_matrix = true;
    static constexpr size_t rows = N;
    static constexpr size_t cols = 1;
    static constexpr bool column_major = true;
    using value_type = T;
};

// Specialization for row_vector
template<typename T, size_t N>
struct matrix_traits<row_vector<T, N>> {
    static constexpr bool is_matrix = true;
    static constexpr size_t rows = 1;
    static constexpr size_t cols = N;
    static constexpr bool column_major = false;
    using value_type = T;
};

// Check if a matrix is a vector (Nx1 or 1xN)
template<typename T>
struct is_vector {
    static constexpr bool value = matrix_traits<T>::is_matrix && 
        (matrix_traits<T>::rows == 1 || matrix_traits<T>::cols == 1);
};

template<typename T>
constexpr bool is_vector_v = is_vector<T>::value;

// Check if a matrix is square
template<typename T>
struct is_square_matrix {
    static constexpr bool value = matrix_traits<T>::is_matrix && 
        matrix_traits<T>::rows == matrix_traits<T>::cols;
};

template<typename T>
constexpr bool is_square_matrix_v = is_square_matrix<T>::value;

// Get the size of a vector (total elements)
template<typename T>
struct vector_size {
    static constexpr size_t value = matrix_traits<T>::rows * matrix_traits<T>::cols;
};

template<typename T>
constexpr size_t vector_size_v = vector_size<T>::value;

// Check if two matrix types have the same dimensions
template<typename T1, typename T2>
struct have_same_dimensions {
    static constexpr bool value = 
        matrix_traits<T1>::rows == matrix_traits<T2>::rows &&
        matrix_traits<T1>::cols == matrix_traits<T2>::cols;
};

template<typename T1, typename T2>
constexpr bool have_same_dimensions_v = have_same_dimensions<T1, T2>::value;

// Check if matrices can be multiplied (cols of first == rows of second)
template<typename T1, typename T2>
struct can_multiply {
    static constexpr bool value = 
        matrix_traits<T1>::is_matrix && 
        matrix_traits<T2>::is_matrix &&
        matrix_traits<T1>::cols == matrix_traits<T2>::rows;
};

template<typename T1, typename T2>
constexpr bool can_multiply_v = can_multiply<T1, T2>::value;

// Result type of matrix multiplication
template<typename T1, typename T2>
struct multiplication_result {
    using type = matrix<
        typename matrix_traits<T1>::value_type,
        matrix_traits<T1>::rows,
        matrix_traits<T2>::cols,
        matrix_traits<T1>::column_major  // Use the layout of the first matrix
    >;
};

template<typename T1, typename T2>
using multiplication_result_t = typename multiplication_result<T1, T2>::type;

// SFINAE helpers for C++17
template<typename T>
using enable_if_matrix_t = std::enable_if_t<is_matrix_v<T>>;

template<typename T>
using enable_if_vector_t = std::enable_if_t<is_vector_v<T>>;

template<typename T>
using enable_if_square_matrix_t = std::enable_if_t<is_square_matrix_v<T>>;

template<typename T>
using enable_if_floating_point_t = std::enable_if_t<is_floating_point_v<T>>;

// Common type promotion
template<typename T1, typename T2>
using common_type_t = std::common_type_t<T1, T2>;

// Helper to check if all types in a parameter pack are the same
template<typename T, typename... Ts>
struct are_same : std::conjunction<std::is_same<T, Ts>...> {};

template<typename T, typename... Ts>
constexpr bool are_same_v = are_same<T, Ts...>::value;

// Helper to check if a type is convertible to another
template<typename From, typename To>
constexpr bool is_convertible_v = std::is_convertible_v<From, To>;

// Storage order enum
enum class storage_order {
    column_major,  // OpenGL style
    row_major      // DirectX style
};

// Default storage order
constexpr storage_order default_storage_order = storage_order::column_major;

} // namespace euler