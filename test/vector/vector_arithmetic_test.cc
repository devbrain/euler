#include <doctest/doctest.h>
#include <euler/vector/vector.hh>
#include <euler/vector/vector_ops.hh>

namespace {
    template<typename A, typename B>
    concept adds_in_place = requires(A& a, const B& b) { a += b; };

    template<typename A, typename B>
    concept multiplies_in_place = requires(A& a, const B& b) { a *= b; };
}

TEST_CASE("euler::vector arithmetic is element-wise") {
    using namespace euler;

    SUBCASE("vector and vector") {
        const vec4<float> v1(1, 2, 3, 4);
        const vec4<float> v2(5, 6, 7, 8);

        const auto sum = v1 + v2;
        CHECK(sum[0] == 6.0f);
        CHECK(sum[1] == 8.0f);
        CHECK(sum[2] == 10.0f);
        CHECK(sum[3] == 12.0f);

        const auto diff = v2 - v1;
        CHECK(diff[0] == 4.0f);
        CHECK(diff[1] == 4.0f);
        CHECK(diff[2] == 4.0f);
        CHECK(diff[3] == 4.0f);

        const auto prod = v1 * v2;
        CHECK(prod[0] == 5.0f);
        CHECK(prod[1] == 12.0f);
        CHECK(prod[2] == 21.0f);
        CHECK(prod[3] == 32.0f);

        const auto quot = v2 / v1;
        CHECK(quot[0] == 5.0f);
        CHECK(quot[1] == 3.0f);
        CHECK(quot[2] == doctest::Approx(7.0f / 3.0f));
        CHECK(quot[3] == 2.0f);
    }

    SUBCASE("vector and scalar, either side") {
        const vec4<float> v(2, 4, 6, 8);

        const auto sum = v + 3.0f;
        CHECK(sum[0] == 5.0f);
        CHECK(sum[1] == 7.0f);
        CHECK(sum[2] == 9.0f);
        CHECK(sum[3] == 11.0f);

        const auto sum2 = 3.0f + v;
        CHECK(sum2[0] == 5.0f);
        CHECK(sum2[1] == 7.0f);

        const auto diff = 10.0f - v;
        CHECK(diff[0] == 8.0f);
        CHECK(diff[3] == 2.0f);

        const auto prod = v * 2.0f;
        CHECK(prod[0] == 4.0f);
        CHECK(prod[1] == 8.0f);
        CHECK(prod[2] == 12.0f);
        CHECK(prod[3] == 16.0f);

        const auto quot = v / 2.0f;
        CHECK(quot[0] == 1.0f);
        CHECK(quot[1] == 2.0f);
        CHECK(quot[2] == 3.0f);
        CHECK(quot[3] == 4.0f);

        const auto over = 24.0f / v;
        CHECK(over[0] == 12.0f);
        CHECK(over[3] == 3.0f);
    }

    SUBCASE("negation") {
        const vec4<float> v(1, -2, 3, -4);

        const auto neg = -v;
        CHECK(neg[0] == -1.0f);
        CHECK(neg[1] == 2.0f);
        CHECK(neg[2] == -3.0f);
        CHECK(neg[3] == 4.0f);
    }

    SUBCASE("a compound formula") {
        const vec4<float> a(1, 2, 3, 4);
        const vec4<float> b(5, 6, 7, 8);
        const vec4<float> c(9, 10, 11, 12);

        // (a + b) * c - 2
        const auto result = (a + b) * c - 2.0f;
        CHECK(result[0] == 52.0f);
        CHECK(result[1] == 78.0f);
        CHECK(result[2] == 108.0f);
        CHECK(result[3] == 142.0f);
    }

    SUBCASE("precedence") {
        const vec4<float> v1(10, 20, 30, 40);
        const vec4<float> v2(1, 2, 3, 4);

        // (v1 / v2) + 5, not v1 / (v2 + 5)
        const auto result = v1 / v2 + 5.0f;
        CHECK(result[0] == 15.0f);
        CHECK(result[1] == 15.0f);
        CHECK(result[2] == 15.0f);
        CHECK(result[3] == 15.0f);
    }

    SUBCASE("an integer vector with a floating-point scalar computes in the scalar's type") {
        const vec3<int> v(3, 5, 7);
        const auto half = v * 0.5;
        CHECK(half[0] == 1);
        CHECK(half[1] == 2);
        CHECK(half[2] == 3);
    }

    SUBCASE("compound assignment is the operator, assigned back") {
        const vec4<float> a(1, 2, 3, 4);
        const vec4<float> b(5, 6, 7, 9);

        vec4<float> v = a;
        CHECK(&(v += b) == &v);
        CHECK(v == a + b);
        v = a;
        CHECK(&(v -= b) == &v);
        CHECK(v == a - b);
        v = a;
        CHECK(&(v *= b) == &v);
        CHECK(v == a * b);
        v = a;
        CHECK(&(v /= b) == &v);
        CHECK(v == a / b);

        v = a;
        v += 2.5f;
        CHECK(v == a + 2.5f);
        v = a;
        v -= 2.5f;
        CHECK(v == a - 2.5f);
        v = a;
        v *= 2.5f;
        CHECK(v == a * 2.5f);
        v = a;
        v /= 2.5f;
        CHECK(v == a / 2.5f);

        // In the scalar's type, as the operator
        vec3<int> n(3, 5, 7);
        n *= 0.5;
        CHECK(n == vec3<int>(1, 2, 3));

        // Only where the operator's result fits the vector
        static_assert(adds_in_place<vec3<float>, vec3<float>>);
        static_assert(!adds_in_place<vec4<float>, vec3<float>>);
        static_assert(!adds_in_place<vec3<float>, row_vector<float, 3>>);
        static_assert(!multiplies_in_place<vec3<float>, row_vector<float, 3>>);
        static_assert(!adds_in_place<const vec3<float>, vec3<float>>);
    }
}
