#include <doctest/doctest.h>
#include <euler/euler.hh>
#include <type_traits>

// Vectors and matrices are values: every operation computes its result at once.
// These are the traps of the expression templates euler used to have.

namespace {
    template<typename Target, typename Source>
    concept assignable_to = requires(Target target, const Source& source) { target = source; };

    euler::vec3<float> sum_of_locals() {
        const euler::vec3<float> a(1, 2, 3);
        const euler::vec3<float> b(10, 20, 30);
        return a + b;
    }

    auto deduced_sum_of_locals() {
        const euler::vec3<float> a(1, 2, 3);
        const euler::vec3<float> b(10, 20, 30);
        return a + b;
    }
}

TEST_CASE("euler operations return values") {
    using namespace euler;

    SUBCASE("a matrix can be its own product's operand") {
        mat2 m{{1, 2}, {3, 4}};
        const mat2 n{{0, 1}, {1, 0}};  // swaps the columns
        m = m * n;
        CHECK(m(0, 0) == 2);
        CHECK(m(0, 1) == 1);
        CHECK(m(1, 0) == 4);
        CHECK(m(1, 1) == 3);

        mat2 p{{1, 2}, {3, 4}};
        p = n * p;  // swaps the rows
        CHECK(p(0, 0) == 3);
        CHECK(p(1, 1) == 2);
    }

    SUBCASE("a vector can be its own operand") {
        vec3<float> v(1, 2, 3);
        v = v + v * 2.0f;
        CHECK(v[0] == 3.0f);
        CHECK(v[2] == 9.0f);

        mat3 rotate{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}};
        vec3<scalar> w(1, 0, 0);
        w = rotate * w;
        CHECK(w[0] == 0);
        CHECK(w[1] == 1);
    }

    SUBCASE("auto holds the result, not its operands") {
        vec3<float> v1(1, 2, 3);
        const vec3<float> v2(4, 5, 6);
        const auto v3 = v1 + 2.0f * v2;
        static_assert(std::is_same_v<std::remove_cv_t<decltype(v3)>, vec3<float>>);
        v1[0] = 100;
        CHECK(v3[0] == 9.0f);

        mat2 m{{1, 2}, {3, 4}};
        const auto t = transpose(m);
        m(0, 1) = 50;
        CHECK(t(1, 0) == 2);
    }

    SUBCASE("a result of locals outlives them") {
        CHECK(sum_of_locals()[0] == 11.0f);
        const auto d = deduced_sum_of_locals();
        static_assert(std::is_same_v<std::remove_cv_t<decltype(d)>, vec3<float>>);
        CHECK(d[0] == 11.0f);
        CHECK(d[2] == 33.0f);
    }

    SUBCASE("a chain of products is computed once per product") {
        const mat2 a{{1, 2}, {3, 4}};
        const mat2 b{{0, 1}, {1, 0}};
        const mat2 c{{2, 0}, {0, 3}};
        const mat2 abc = a * b * c;
        const mat2 ab = a * b;
        const mat2 expected = ab * c;
        CHECK(abc == expected);
    }

    SUBCASE("the result keeps the operand's kind") {
        const column_vector<float, 3> c1(vec3<float>(1, 2, 3));
        const auto c2 = c1 + c1;
        static_assert(std::is_same_v<std::remove_cv_t<decltype(c2)>, column_vector<float, 3>>);
        CHECK(c2[2] == 6.0f);

        const mat3 m = mat3::identity();
        const auto mv = m * vec3<scalar>(1, 2, 3);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(mv)>, vec3<scalar>>);
        CHECK(mv[1] == 2);
    }

    SUBCASE("operations work in constant expressions") {
        constexpr vec3<float> a(1, 2, 3);
        constexpr vec3<float> b(4, 5, 6);
        constexpr auto sum = a + b * 2.0f;
        static_assert(sum[0] == 9.0f && sum[2] == 15.0f);
        static_assert(dot(a, b) == 32.0f);
        static_assert(cross(a, b)[2] == -3.0f);
        CHECK(sum[1] == 12.0f);
    }
}

TEST_CASE("a scalar of another type keeps the operand's type") {
    using namespace euler;
    const vec3<float> v(1, 2, 3);

    SUBCASE("a floating-point element takes the scalar in its own type") {
        static_assert(std::is_same_v<decltype(2.0 * v), vec3<float>>);
        static_assert(std::is_same_v<decltype(v / 2), vec3<float>>);
        static_assert(std::is_same_v<decltype(pow(2.0, v)), vec3<float>>);
        static_assert(std::is_same_v<decltype(2.0 ^ v), vec3<float>>);
        static_assert(std::is_same_v<decltype(2 ^ v), vec3<float>>);
        static_assert(std::is_same_v<decltype(pow(v, 2.0)), vec3<float>>);
        static_assert(std::is_same_v<decltype(v ^ 2), vec3<float>>);
        static_assert(std::is_same_v<decltype(mod(v, 2.0)), vec3<float>>);
        static_assert(std::is_same_v<decltype(fmod(v, 2.0)), vec3<float>>);
        static_assert(std::is_same_v<decltype(step(0.5, v)), vec3<float>>);
        static_assert(std::is_same_v<decltype(min(v, 2.0)), vec3<float>>);
        static_assert(std::is_same_v<decltype(max(2, v)), vec3<float>>);
        static_assert(std::is_same_v<decltype(lerp(v, v, 0.5)), vec3<float>>);

        CHECK((2.0 ^ v)[2] == 8.0f);
        CHECK((2 ^ v)[0] == 2.0f);
        CHECK(pow(v, 2.0)[2] == 9.0f);
        CHECK(mod(v, 2.0)[2] == 1.0f);
        CHECK(fmod(v, 2.0)[1] == 0.0f);
        CHECK(step(1.5, v)[0] == 0.0f);
        CHECK(step(1.5, v)[1] == 1.0f);
        CHECK(min(v, 2.0)[2] == 2.0f);
        CHECK(max(2, v)[0] == 2.0f);
    }

    SUBCASE("an integer element converts an integer scalar to its own type") {
        const vec2<int> iv(-6, 9);
        const auto third = iv / 3u;
        static_assert(std::is_same_v<std::remove_cv_t<decltype(third)>, vec2<int>>);
        CHECK(third[0] == -2);
        CHECK(third[1] == 3);

        const size_t three = 3;
        CHECK((iv / three)[0] == -2);
        CHECK((iv * 2u)[0] == -12);
    }

    SUBCASE("an integer element with a floating-point scalar computes in floating point") {
        const vec2<int> iv(-6, 9);
        const auto half = iv * 0.5;
        static_assert(std::is_same_v<std::remove_cv_t<decltype(half)>, vec2<int>>);
        CHECK(half[0] == -3);
        CHECK(half[1] == 4);  // 4.5 truncates

        const auto mid = lerp(vec2<int>(0, 0), vec2<int>(10, 20), 0.5f);
        CHECK(mid[0] == 5);
        CHECK(mid[1] == 10);

        CHECK(min(vec2<int>(1, 5), 2.5)[1] == 2);
        CHECK(step(0.5, vec2<int>(0, 1))[1] == 1);
    }

    SUBCASE("a row-major matrix keeps its layout and type") {
        const matrix<float, 2, 2, false> m{{1, 2}, {3, 4}};
        static_assert(std::is_same_v<decltype(mod(m, 2.0)), matrix<float, 2, 2, false>>);
        CHECK(mod(m, 2.0)(1, 0) == 1.0f);
        CHECK(pow(m, 2.0)(1, 1) == 16.0f);
        CHECK(min(m, 2.5)(1, 1) == 2.5f);
        CHECK(step(2.5, m)(0, 1) == 0.0f);
        CHECK(sqrt(m)(1, 1) == 2.0f);
        CHECK(abs(-m)(0, 1) == 2.0f);
        CHECK(sin(m * 0.0f)(1, 0) == 0.0f);
    }

    SUBCASE("tolerances convert to the element type") {
        CHECK(approx_zero(vec3<float>(1e-7f, 0, 0), 1e-6));
        CHECK(approx_equal(v, vec3<float>(1.0000001f, 2, 3), 1e-6));
    }
}

TEST_CASE("one-element vectors and products of vector kinds") {
    using namespace euler;

    SUBCASE("a row times a column is a 1-element column") {
        const row_vector<float, 3> rv(1.0f, 2.0f, 3.0f);
        const column_vector<float, 3> cv(vec3<float>(1, 2, 3));
        const auto rc = rv * cv;
        static_assert(std::is_same_v<std::remove_cv_t<decltype(rc)>, column_vector<float, 1>>);
        CHECK(rc[0] == 14.0f);
        CHECK((transpose(cv) * cv)(0, 0) == 14.0f);
    }

    SUBCASE("a 1-element vector times a row is a row") {
        const auto product = vector<float, 1>(2.0f) * row_vector<float, 3>(1.0f, 2.0f, 3.0f);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(product)>, row_vector<float, 3>>);
        CHECK(product[0] == 2.0f);
        CHECK(product[1] == 4.0f);
        CHECK(product[2] == 6.0f);

        const auto column = column_vector<float, 3>(vec3<float>(1, 2, 3)) * row_vector<float, 1>(2.0f);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(column)>, column_vector<float, 3>>);
        CHECK(column[2] == 6.0f);
    }

    SUBCASE("length and distance of an integer vector are integers, like length()") {
        const vec2<int> a(3, 4);
        static_assert(std::is_same_v<decltype(length(a)), int>);
        static_assert(std::is_same_v<decltype(distance(a, a)), int>);
        CHECK(length(a) == 5);
        CHECK(length(a) == a.length());
        CHECK(vec2<int>(2, 2).length() == 2);  // sqrt(8) truncates
        CHECK(vec2<float>(3, 4).length() == 5.0f);
        CHECK(distance(vec2<int>(0, 0), a) == 5);
    }
}

TEST_CASE("a const view copies into a view") {
    using namespace euler;
    matrix<float, 2, 3> m{{1, 2, 3}, {4, 5, 6}};
    const matrix<float, 2, 3> source{{7, 8, 9}, {10, 11, 12}};

    m.row(0) = source.row(1);
    CHECK(m(0, 0) == 10.0f);
    CHECK(m(0, 2) == 12.0f);
    CHECK(m(1, 0) == 4.0f);

    // A row and a column of as many elements
    matrix<float, 3, 3> square = matrix<float, 3, 3>::zero();
    const matrix<float, 3, 3> rows{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    square.col(1) = rows.row(2);
    CHECK(square(0, 1) == 7.0f);
    CHECK(square(2, 1) == 9.0f);
    CHECK(square(0, 0) == 0.0f);
}


TEST_CASE("a scalar of the element type itself works for any element type") {
    using namespace euler;

    SUBCASE("complex elements") {
        const vector<complex<float>, 2> v{complex<float>(1, 2), complex<float>(0, 1)};
        const complex<float> two(2, 0);
        const auto doubled = v * two;
        static_assert(std::is_same_v<std::remove_cv_t<decltype(doubled)>, vector<complex<float>, 2>>);
        CHECK(doubled[0].imag() == 4.0f);
        CHECK((two * v)[1].imag() == 2.0f);
        CHECK((v + two)[0].real() == 3.0f);
        CHECK((v / two)[0].imag() == 1.0f);
    }

    SUBCASE("angle elements") {
        const vector<radian<float>, 3> a{radian<float>(0.1f), radian<float>(0.2f), radian<float>(0.3f)};
        const radian<float> limit(0.15f);
        CHECK(min(a, limit)[2].value() == doctest::Approx(0.15f));
        CHECK(max(limit, a)[0].value() == doctest::Approx(0.15f));
        const auto clamped = clamp(a, radian<float>(0.15f), radian<float>(0.25f));
        CHECK(clamped[0].value() == doctest::Approx(0.15f));
        CHECK(clamped[2].value() == doctest::Approx(0.25f));
    }
}

TEST_CASE("integer mod is the floored modulo whatever the divisor's type") {
    using namespace euler;
    const vec3<int> v(-7, 7, -1);
    const auto by_int = mod(v, 3);
    const auto by_double = mod(v, 3.0);
    CHECK(by_int[0] == 2);
    CHECK(by_int[1] == 1);
    CHECK(by_int[2] == 2);
    CHECK(by_int == by_double);
    CHECK(mod(-7, 3) == 2);
    CHECK(mod(7, -3) == -2);
    CHECK(mod(vec3<int>(1, -2, 3), vec3<int>(3, 3, 3))[1] == 1);
}

TEST_CASE("edge cases of the review") {
    using namespace euler;

    SUBCASE("abs of a column of complex numbers") {
        const column_vector<complex<float>, 2> c(vector<complex<float>, 2>{complex<float>(3, 4), complex<float>(0, 2)});
        CHECK(abs(c)(0, 0) == doctest::Approx(5.0f));
        CHECK(abs(c)(1, 0) == doctest::Approx(2.0f));
    }

    SUBCASE("approximate comparisons of unsigned and integer vectors") {
        // (not "small" and "large": Windows headers define small as char)
        const vec2<unsigned> lower(1, 1);
        const vec2<unsigned> upper(2, 2);
        CHECK(approx_equal(lower, upper, 5u));
        CHECK(approx_equal(upper, lower, 5u));
        CHECK_FALSE(approx_equal(lower, vec2<unsigned>(9, 1), 5u));
        CHECK(approx_zero(vec3<int>(0, 0, 0)));
        CHECK(approx_equal(mat2{{1, 2}, {3, 4}}, mat2{{1, 2}, {3, 4.0001f}}, 1e-3));
    }

    SUBCASE("a view takes only its own element type") {
        static_assert(!assignable_to<matrix_view<float>, vec3<double>>);
        static_assert(!assignable_to<matrix_view<float>, vec3<int>>);
        static_assert(assignable_to<matrix_view<float>, vec3<float>>);
    }
}
