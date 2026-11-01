# Euler Library - TODO

## Completed

- [x] Fix undefined behavior in `point2.hh`, `point3.hh`, `projective2.hh`, `projective3.hh`, `quaternion.hh` - replaced `(&x)[i]` pointer arithmetic with if-chains
- [x] Remove unused SIMD complexity from `direct/vector_ops.hh`, `matrix_ops.hh`, `transcendental_ops.hh`
- [x] Simplify `matrix/specialized.hh` - remove SSE intrinsics
- [x] Clean up `core/simd.hh` - remove `simd_ops`, `aligned_alloc`, `aligned_free`
- [x] Simplify `core/approx_equal.hh` - remove `simd_approx_equal`
- [x] Remove test MESSAGE output noise
- [x] Fix division by zero in Bezier curvature calculation (`dda/bezier_iterator.hh`)
- [x] Fix `matrix_temp_holder` detection and member names (`core/temp_value.hh`)
- [x] Fix NaN in `normalized_expr` for zero vectors (`vector/vector_expr.hh`)
- [x] Fix precision loss in circle iterator - use `constants<T>::two_pi` (`dda/circle_iterator.hh`)
- [x] Add `noexcept` to quaternion `norm()`/`length()` functions
- [x] Document epsilon scaling in matrix inverse functions
- [x] Implement remaining euler angle orders (XZY, YXZ, YZX, ZXY, ZYX)
- [x] Add `[[nodiscard]]` to `trace()` and `determinant()` functions

## Remaining Minor Issues

### API Consistency

#### Inconsistent `length()` vs `norm()` Naming
- `vector.hh`: uses `length()`, `length_squared()`, `magnitude()`
- `quaternion.hh`: uses `norm()`, `norm_squared()`, `length()`
- `direct/vector_ops.hh`: uses `norm()`, `norm_squared()`
- **Status:** Low priority - would be a breaking API change

#### Redundant Type Trait Aliases
- **File:** `include/euler/core/types.hh:117-121`
- `euler::is_floating_point_v` and `euler::is_arithmetic_v` just alias std versions
- **Status:** Low priority - no functional impact

### Documentation

#### Missing Thread Safety Documentation
- No headers document thread safety guarantees
- Should document: random_generator is not thread-safe (uses thread_local internally)
