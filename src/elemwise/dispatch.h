/**
 * @file dispatch.h
 * @brief Element-wise ND iteration, shape validation, and dispatch helpers.
 *
 * Provides recursive ND traversal with stride arithmetic, shape/dtype
 * validation for binary/unary/ternary/quaternary ops, and table-driven
 * dispatch wrappers.
 */
#ifndef NUMC_MATH_DISPATCH_H
#define NUMC_MATH_DISPATCH_H

#include "kernel.h"
#include <numc/error.h>
#include <string.h>

/* -- ND iteration --------------------------------------------------
 *
 * Recursive — calls kernel on innermost dimension.
 * Outer dimensions loop to compute base pointers.
 * Max recursion depth = NUMC_MAX_DIMENSIONS.
 *
 * For contiguous arrays this is never called — the flat fast path
 * in _binary_op / _unary_op handles it directly.
 */

/**
 * @brief Recursive N-dimensional iteration for binary operations.
 *
 * @param kern  Binary kernel function.
 * @param a     Pointer to first input data.
 * @param sa    Strides for first input.
 * @param b     Pointer to second input data.
 * @param sb    Strides for second input.
 * @param out   Pointer to output data.
 * @param so    Strides for output.
 * @param shape Array of dimensions.
 * @param ndim  Number of dimensions.
 */
static inline void
_elemwise_binary_nd(NumcBinaryKernel kern, NumcFastBinKern fast_kern,
                    intptr_t elem_size, const char *a, const size_t *sa,
                    const char *b, const size_t *sb, char *out,
                    const size_t *so, const size_t *shape, size_t ndim) {
  if (ndim == 1) {
    /* When the inner dimension is contiguous for all operands and a SIMD
     * fast kernel is available, use it.  The SIMD kernels use unaligned
     * loads/stores so they are safe even when the N-D walker produced
     * pointers that are not NUMC_SIMD_ALIGN-byte aligned. */
    if (fast_kern && (intptr_t)sa[0] == elem_size &&
        (intptr_t)sb[0] == elem_size && (intptr_t)so[0] == elem_size) {
      fast_kern(a, b, out, shape[0]);
    } else {
      kern(a, b, out, shape[0], (intptr_t)sa[0], (intptr_t)sb[0],
           (intptr_t)so[0]);
    }
    return;
  }

  for (size_t i = 0; i < shape[0]; i++) {
    _elemwise_binary_nd(kern, fast_kern, elem_size, a + i * sa[0], sa + 1,
                        b + i * sb[0], sb + 1, out + i * so[0], so + 1,
                        shape + 1, ndim - 1);
  }
}

/**
 * @brief Recursive N-dimensional iteration for unary operations.
 *
 * @param kern  Unary kernel function.
 * @param a     Pointer to input data.
 * @param sa    Strides for input.
 * @param out   Pointer to output data.
 * @param so    Strides for output.
 * @param shape Array of dimensions.
 * @param ndim  Number of dimensions.
 */
static inline void _elemwise_unary_nd(NumcUnaryKernel kern, const char *a,
                                      const size_t *sa, char *out,
                                      const size_t *so, const size_t *shape,
                                      size_t ndim) {
  if (ndim == 1) {
    kern(a, out, shape[0], (intptr_t)sa[0], (intptr_t)so[0]);
    return;
  }

  for (size_t i = 0; i < shape[0]; i++) {
    _elemwise_unary_nd(kern, a + i * sa[0], sa + 1, out + i * so[0], so + 1,
                       shape + 1, ndim - 1);
  }
}

/**
 * @brief Recursive N-dimensional iteration for clip operation.
 *
 * @param kern  Clip kernel function.
 * @param a     Pointer to input data.
 * @param sa    Strides for input.
 * @param out   Pointer to output data.
 * @param so    Strides for output.
 * @param shape Array of dimensions.
 * @param ndim  Number of dimensions.
 * @param min   Minimum value.
 * @param max   Maximum value.
 */
static inline void _elemwise_clip_nd(NumcClipKernel kern, const char *a,
                                     const size_t *sa, char *out,
                                     const size_t *so, const size_t *shape,
                                     size_t ndim, double min, double max) {
  if (ndim == 1) {
    kern(a, out, shape[0], (intptr_t)sa[0], (intptr_t)so[0], min, max);
    return;
  }

  for (size_t i = 0; i < shape[0]; i++) {
    _elemwise_clip_nd(kern, a + i * sa[0], sa + 1, out + i * so[0], so + 1,
                      shape + 1, ndim - 1, min, max);
  }
}

/**
 * @brief Recursive N-dimensional iteration for ternary operations.
 *
 * @param kern  Ternary kernel function.
 * @param cond  Pointer to condition data.
 * @param sc    Strides for condition.
 * @param a     Pointer to first input data.
 * @param sa    Strides for first input.
 * @param b     Pointer to second input data.
 * @param sb    Strides for second input.
 * @param out   Pointer to output data.
 * @param so    Strides for output.
 * @param shape Array of dimensions.
 * @param ndim  Number of dimensions.
 */
static inline void _elemwise_ternary_nd(NumcTernaryKernel kern,
                                        const char *cond, const size_t *sc,
                                        const char *a, const size_t *sa,
                                        const char *b, const size_t *sb,
                                        char *out, const size_t *so,
                                        const size_t *shape, size_t ndim) {
  if (ndim == 1) {
    kern(cond, a, b, out, shape[0], (intptr_t)sc[0], (intptr_t)sa[0],
         (intptr_t)sb[0], (intptr_t)so[0]);
    return;
  }

  for (size_t i = 0; i < shape[0]; i++) {
    _elemwise_ternary_nd(kern, cond + i * sc[0], sc + 1, a + i * sa[0], sa + 1,
                         b + i * sb[0], sb + 1, out + i * so[0], so + 1,
                         shape + 1, ndim - 1);
  }
}

/**
 * @brief Recursive N-dimensional iteration for quaternary operations.
 *
 * @param kern  Quaternary kernel function.
 * @param a     Pointer to first input data.
 * @param sa    Strides for first input.
 * @param b     Pointer to second input data.
 * @param sb    Strides for second input.
 * @param c     Pointer to third input data.
 * @param sc    Strides for third input.
 * @param out   Pointer to output data.
 * @param so    Strides for output.
 * @param shape Array of dimensions.
 * @param ndim  Number of dimensions.
 */
static inline void _elemwise_quaternary_nd(NumcQuaternaryKernel kern,
                                           const char *a, const size_t *sa,
                                           const char *b, const size_t *sb,
                                           const char *c, const size_t *sc,
                                           char *out, const size_t *so,
                                           const size_t *shape, size_t ndim) {
  if (ndim == 1) {
    kern(a, b, c, out, shape[0], (intptr_t)sa[0], (intptr_t)sb[0],
         (intptr_t)sc[0], (intptr_t)so[0]);
    return;
  }

  for (size_t i = 0; i < shape[0]; i++) {
    _elemwise_quaternary_nd(kern, a + i * sa[0], sa + 1, b + i * sb[0], sb + 1,
                            c + i * sc[0], sc + 1, out + i * so[0], so + 1,
                            shape + 1, ndim - 1);
  }
}

/* -- Axis sorting for optimal iteration order ------------------------
 *
 * Sort dimensions by descending stride sum so the smallest-stride axis
 * ends up innermost (where the kernel runs).  This maximises spatial
 * locality: when two inputs are transposed and one output is contiguous,
 * the sum metric naturally places the axis with the most contiguous
 * operands innermost — the standard nditer axis-sorting heuristic.
 *
 * Insertion sort (stable, max NUMC_MAX_DIMENSIONS = 8 elements).
 */

/**
 * @brief Sort axes for optimal binary operation performance.
 *
 * @param ndim  Number of dimensions.
 * @param shape Original shape.
 * @param sa    Original strides of a.
 * @param sb    Original strides of b.
 * @param so    Original strides of out.
 * @param ps    Permuted shape (output).
 * @param pa    Permuted strides of a (output).
 * @param pb    Permuted strides of b (output).
 * @param po    Permuted strides of out (output).
 */
static inline void _sort_axes_binary(size_t ndim, const size_t *shape,
                                     const size_t *sa, const size_t *sb,
                                     const size_t *so, size_t *ps, size_t *pa,
                                     size_t *pb, size_t *po) {
  size_t perm[ndim];
  for (size_t i = 0; i < ndim; i++)
    perm[i] = i;

  for (size_t i = 1; i < ndim; i++) {
    size_t key = perm[i];
    size_t kv = sa[key] + sb[key] + so[key];
    size_t j = i;
    while (j > 0) {
      size_t p = perm[j - 1];
      if (sa[p] + sb[p] + so[p] >= kv)
        break;
      perm[j] = perm[j - 1];
      j--;
    }
    perm[j] = key;
  }

  for (size_t i = 0; i < ndim; i++) {
    ps[i] = shape[perm[i]];
    pa[i] = sa[perm[i]];
    pb[i] = sb[perm[i]];
    po[i] = so[perm[i]];
  }
}

/**
 * @brief Sort axes for optimal ternary operation performance.
 *
 * @param ndim  Number of dimensions.
 * @param shape Original shape.
 * @param sc    Original strides of cond.
 * @param sa    Original strides of a.
 * @param sb    Original strides of b.
 * @param so    Original strides of out.
 * @param ps    Permuted shape (output).
 * @param pc    Permuted strides of cond (output).
 * @param pa    Permuted strides of a (output).
 * @param pb    Permuted strides of b (output).
 * @param po    Permuted strides of out (output).
 */
static inline void _sort_axes_ternary(size_t ndim, const size_t *shape,
                                      const size_t *sc, const size_t *sa,
                                      const size_t *sb, const size_t *so,
                                      size_t *ps, size_t *pc, size_t *pa,
                                      size_t *pb, size_t *po) {
  size_t perm[ndim];
  for (size_t i = 0; i < ndim; i++)
    perm[i] = i;

  for (size_t i = 1; i < ndim; i++) {
    size_t key = perm[i];
    size_t kv = sc[key] + sa[key] + sb[key] + so[key];
    size_t j = i;
    while (j > 0) {
      size_t p = perm[j - 1];
      if (sc[p] + sa[p] + sb[p] + so[p] >= kv)
        break;
      perm[j] = perm[j - 1];
      j--;
    }
    perm[j] = key;
  }

  for (size_t i = 0; i < ndim; i++) {
    ps[i] = shape[perm[i]];
    pc[i] = sc[perm[i]];
    pa[i] = sa[perm[i]];
    pb[i] = sb[perm[i]];
    po[i] = so[perm[i]];
  }
}

/**
 * @brief Sort axes for optimal quaternary operation performance.
 *
 * @param ndim  Number of dimensions.
 * @param shape Original shape.
 * @param sa    Original strides of a.
 * @param sb    Original strides of b.
 * @param sc    Original strides of c.
 * @param so    Original strides of out.
 * @param ps    Permuted shape (output).
 * @param pa    Permuted strides of a (output).
 * @param pb    Permuted strides of b (output).
 * @param pc    Permuted strides of c (output).
 * @param po    Permuted strides of out (output).
 */
static inline void _sort_axes_quaternary(size_t ndim, const size_t *shape,
                                         const size_t *sa, const size_t *sb,
                                         const size_t *sc, const size_t *so,
                                         size_t *ps, size_t *pa, size_t *pb,
                                         size_t *pc, size_t *po) {
  size_t perm[ndim];
  for (size_t i = 0; i < ndim; i++)
    perm[i] = i;

  for (size_t i = 1; i < ndim; i++) {
    size_t key = perm[i];
    size_t kv = sa[key] + sb[key] + sc[key] + so[key];
    size_t j = i;
    while (j > 0) {
      size_t p = perm[j - 1];
      if (sa[p] + sb[p] + sc[p] + so[p] >= kv)
        break;
      perm[j] = perm[j - 1];
      j--;
    }
    perm[j] = key;
  }

  for (size_t i = 0; i < ndim; i++) {
    ps[i] = shape[perm[i]];
    pa[i] = sa[perm[i]];
    pb[i] = sb[perm[i]];
    pc[i] = sc[perm[i]];
    po[i] = so[perm[i]];
  }
}

/**
 * @brief Sort axes for optimal unary operation performance.
 *
 * @param ndim  Number of dimensions.
 * @param shape Original shape.
 * @param sa    Original strides of a.
 * @param so    Original strides of out.
 * @param ps    Permuted shape (output).
 * @param pa    Permuted strides of a (output).
 * @param po    Permuted strides of out (output).
 */
static inline void _sort_axes_unary(size_t ndim, const size_t *shape,
                                    const size_t *sa, const size_t *so,
                                    size_t *ps, size_t *pa, size_t *po) {
  size_t perm[ndim];
  for (size_t i = 0; i < ndim; i++)
    perm[i] = i;

  for (size_t i = 1; i < ndim; i++) {
    size_t key = perm[i];
    size_t kv = sa[key] + so[key];
    size_t j = i;
    while (j > 0) {
      size_t p = perm[j - 1];
      if (sa[p] + so[p] >= kv)
        break;
      perm[j] = perm[j - 1];
      j--;
    }
    perm[j] = key;
  }

  for (size_t i = 0; i < ndim; i++) {
    ps[i] = shape[perm[i]];
    pa[i] = sa[perm[i]];
    po[i] = so[perm[i]];
  }
}

/* -- Validation ----------------------------------------------------- */

/**
 * @brief Validate shapes and types for binary operations.
 *
 * @param a   First input array.
 * @param b   Second input array.
 * @param out Output array.
 * @return 0 on success, negative error code on failure.
 */
/* Comparison-specific check: a,b same dtype, out must be UINT8 */
static inline int _check_cmp_binary(const struct NumcArray *a,
                                    const struct NumcArray *b,
                                    const struct NumcArray *out) {
  if (!a || !b || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "comparison op: NULL pointer (a=%p b=%p out=%p)", a, b, out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != b->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "comparison op: input dtype mismatch (a=%d b=%d)", a->dtype,
                   b->dtype);
    return NUMC_ERR_TYPE;
  }
  if (out->dtype != NUMC_DTYPE_UINT8) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "comparison op: output must be uint8 (got %d)", out->dtype);
    return NUMC_ERR_TYPE;
  }

  size_t bcast_ndim = a->dim > b->dim ? a->dim : b->dim;
  if (out->dim != bcast_ndim) {
    NUMC_SET_ERROR(
        NUMC_ERR_SHAPE,
        "comparison op: output ndim mismatch (expected %zu, got %zu)",
        bcast_ndim, out->dim);
    return NUMC_ERR_SHAPE;
  }

  size_t a_off = bcast_ndim - a->dim;
  size_t b_off = bcast_ndim - b->dim;

  for (size_t i = 0; i < bcast_ndim; i++) {
    size_t da = (i < a_off) ? 1 : a->shape[i - a_off];
    size_t db = (i < b_off) ? 1 : b->shape[i - b_off];

    if (da != db && da != 1 && db != 1) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "comparison op: incompatible broadcast shapes at dim %zu "
                     "(a=%zu b=%zu)",
                     i, da, db);
      return NUMC_ERR_SHAPE;
    }

    size_t expected = da > db ? da : db;
    if (out->shape[i] != expected) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "comparison op: output shape mismatch at dim %zu "
                     "(expected %zu, got %zu)",
                     i, expected, out->shape[i]);
      return NUMC_ERR_SHAPE;
    }
  }
  return 0;
}

/* Comparison-specific check for scalar ops: out must be UINT8 */
static inline int _check_cmp_unary(const struct NumcArray *a,
                                   const struct NumcArray *out) {
  if (!a || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "comparison scalar op: NULL pointer (a=%p out=%p)", a, out);
    return NUMC_ERR_NULL;
  }
  if (out->dtype != NUMC_DTYPE_UINT8) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "comparison scalar op: output must be uint8 (got %d)",
                   out->dtype);
    return NUMC_ERR_TYPE;
  }
  if (a->dim != out->dim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "comparison scalar op: ndim mismatch (a=%zu out=%zu)",
                   a->dim, out->dim);
    return NUMC_ERR_SHAPE;
  }
  for (size_t i = 0; i < a->dim; i++) {
    if (a->shape[i] != out->shape[i]) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "comparison scalar op: shape mismatch at dim %zu "
                     "(a=%zu out=%zu)",
                     i, a->shape[i], out->shape[i]);
      return NUMC_ERR_SHAPE;
    }
  }
  return 0;
}

static inline int _check_binary(const struct NumcArray *a,
                                const struct NumcArray *b,
                                const struct NumcArray *out) {
  if (!a || !b || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "binary op: NULL pointer (a=%p b=%p out=%p)",
                   a, b, out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != b->dtype || a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "binary op: dtype mismatch (a=%d b=%d out=%d)", a->dtype,
                   b->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }

  size_t bcast_ndim = a->dim > b->dim ? a->dim : b->dim;
  if (out->dim != bcast_ndim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "binary op: output ndim mismatch (expected %zu, got %zu)",
                   bcast_ndim, out->dim);
    return NUMC_ERR_SHAPE;
  }

  size_t a_off = bcast_ndim - a->dim;
  size_t b_off = bcast_ndim - b->dim;

  for (size_t i = 0; i < bcast_ndim; i++) {
    size_t da = (i < a_off) ? 1 : a->shape[i - a_off];
    size_t db = (i < b_off) ? 1 : b->shape[i - b_off];

    if (da != db && da != 1 && db != 1) {
      NUMC_SET_ERROR(
          NUMC_ERR_SHAPE,
          "binary op: incompatible broadcast shapes at dim %zu (a=%zu b=%zu)",
          i, da, db);
      return NUMC_ERR_SHAPE;
    }

    size_t expected = da > db ? da : db;
    if (out->shape[i] != expected) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "binary op: output shape mismatch at dim %zu "
                     "(expected %zu, got %zu)",
                     i, expected, out->shape[i]);
      return NUMC_ERR_SHAPE;
    }
  }
  return 0;
}

/**
 * @brief Validate shapes and types for unary operations.
 *
 * @param a   Input array.
 * @param out Output array.
 * @return 0 on success, negative error code on failure.
 */
static inline int _check_unary(const struct NumcArray *a,
                               const struct NumcArray *out) {
  if (!a || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "unary op: NULL pointer (a=%p out=%p)", a,
                   out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE, "unary op: dtype mismatch (a=%d out=%d)",
                   a->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }
  if (a->dim != out->dim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "unary op: ndim mismatch (a.dim=%zu out.dim=%zu)", a->dim,
                   out->dim);
    return NUMC_ERR_SHAPE;
  }
  for (size_t d = 0; d < a->dim; d++) {
    if (a->shape[d] != out->shape[d]) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "unary op: shape mismatch at dim %zu (a=%zu out=%zu)", d,
                     a->shape[d], out->shape[d]);
      return NUMC_ERR_SHAPE;
    }
  }
  return 0;
}

/**
 * @brief Validate shapes and types for ternary operations.
 *
 * @param cond Condition array.
 * @param a    First input array.
 * @param b    Second input array.
 * @param out  Output array.
 * @return 0 on success, negative error code on failure.
 */
static inline int _check_ternary(const struct NumcArray *cond,
                                 const struct NumcArray *a,
                                 const struct NumcArray *b,
                                 const struct NumcArray *out) {
  if (!cond || !a || !b || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "ternary op: NULL pointer (cond=%p a=%p b=%p out=%p)", cond,
                   a, b, out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != b->dtype || a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "ternary op: dtype mismatch (cond=%d a=%d b=%d out=%d)",
                   cond->dtype, a->dtype, b->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }
  /* cond must be either same type as a/b/out or uint8 (bool from comparison) */
  if (cond->dtype != a->dtype && cond->dtype != NUMC_DTYPE_UINT8) {
    NUMC_SET_ERROR(
        NUMC_ERR_TYPE,
        "ternary op: cond dtype mismatch (cond=%d, expected %d or uint8)",
        cond->dtype, a->dtype);
    return NUMC_ERR_TYPE;
  }

  /* All four must have the same shape */
  size_t ndim = cond->dim;
  if (a->dim != ndim || b->dim != ndim || out->dim != ndim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "ternary op: ndim mismatch (cond=%zu a=%zu b=%zu out=%zu)",
                   cond->dim, a->dim, b->dim, out->dim);
    return NUMC_ERR_SHAPE;
  }
  for (size_t d = 0; d < ndim; d++) {
    if (cond->shape[d] != out->shape[d] || a->shape[d] != out->shape[d] ||
        b->shape[d] != out->shape[d]) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "ternary op: shape mismatch at dim %zu (cond=%zu a=%zu "
                     "b=%zu out=%zu)",
                     d, cond->shape[d], a->shape[d], b->shape[d],
                     out->shape[d]);
      return NUMC_ERR_SHAPE;
    }
  }
  return 0;
}

/**
 * @brief Validate shapes and types for quaternary operations.
 *
 * @param a   First input array.
 * @param b   Second input array.
 * @param c   Third input array.
 * @param out Output array.
 * @return 0 on success, negative error code on failure.
 */
static inline int _check_quaternary(const struct NumcArray *a,
                                    const struct NumcArray *b,
                                    const struct NumcArray *c,
                                    const struct NumcArray *out) {
  if (!a || !b || !c || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "quaternary op: NULL pointer (a=%p b=%p c=%p out=%p)", a, b,
                   c, out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != b->dtype || a->dtype != c->dtype || a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "quaternary op: dtype mismatch (a=%d b=%d c=%d out=%d)",
                   a->dtype, b->dtype, c->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }

  /* All four must have the same shape (broadcasting not supported for FMA yet)
   */
  size_t ndim = a->dim;
  if (b->dim != ndim || c->dim != ndim || out->dim != ndim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "quaternary op: ndim mismatch (a=%zu b=%zu c=%zu out=%zu)",
                   a->dim, b->dim, c->dim, out->dim);
    return NUMC_ERR_SHAPE;
  }
  for (size_t d = 0; d < ndim; d++) {
    if (a->shape[d] != out->shape[d] || b->shape[d] != out->shape[d] ||
        c->shape[d] != out->shape[d]) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "quaternary op: shape mismatch at dim %zu (a=%zu b=%zu "
                     "c=%zu out=%zu)",
                     d, a->shape[d], b->shape[d], c->shape[d], out->shape[d]);
      return NUMC_ERR_SHAPE;
    }
  }
  return 0;
}

/**
 * @brief Dispatch element-wise binary operation.
 *
 * @param a     First input array.
 * @param b     Second input array.
 * @param out   Output array.
 * @param table Kernel function table for the operation.
 */
static inline void _binary_op_ex(const struct NumcArray *a,
                                 const struct NumcArray *b,
                                 struct NumcArray *out,
                                 const NumcBinaryKernel *table,
                                 NumcFastBinKern fast_kern) {
  NumcBinaryKernel kern = table[a->dtype];
  intptr_t es = (intptr_t)a->elem_size;

  /* Check if broadcasting is needed */
  bool needs_broadcast = (a->dim != b->dim);
  if (!needs_broadcast) {
    for (size_t i = 0; i < a->dim; i++) {
      if (a->shape[i] != b->shape[i]) {
        needs_broadcast = true;
        break;
      }
    }
  }

  if (!needs_broadcast) {
    /* Same shapes — original fast paths */
    if (a->is_contiguous && b->is_contiguous && out->is_contiguous) {
      kern((const char *)a->data, (const char *)b->data, (char *)out->data,
           a->size, es, es, es);
    } else {
      size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
          pb[NUMC_MAX_DIMENSIONS], po[NUMC_MAX_DIMENSIONS];
      _sort_axes_binary(a->dim, a->shape, a->strides, b->strides, out->strides,
                        ps, pa, pb, po);
      _elemwise_binary_nd(kern, fast_kern, es, (const char *)a->data, pa,
                          (const char *)b->data, pb, (char *)out->data, po, ps,
                          a->dim);
    }
  } else {
    /* Broadcast path: compute virtual strides (stride=0 where dim==1) */
    size_t bcast_ndim = a->dim > b->dim ? a->dim : b->dim;
    size_t a_off = bcast_ndim - a->dim;
    size_t b_off = bcast_ndim - b->dim;
    size_t va[NUMC_MAX_DIMENSIONS], vb[NUMC_MAX_DIMENSIONS];

    for (size_t i = 0; i < bcast_ndim; i++) {
      size_t da = (i < a_off) ? 1 : a->shape[i - a_off];
      size_t db = (i < b_off) ? 1 : b->shape[i - b_off];
      va[i] = (i >= a_off && da > 1) ? a->strides[i - a_off] : 0;
      vb[i] = (i >= b_off && db > 1) ? b->strides[i - b_off] : 0;
    }

    size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
        pb[NUMC_MAX_DIMENSIONS], po[NUMC_MAX_DIMENSIONS];
    _sort_axes_binary(bcast_ndim, out->shape, va, vb, out->strides, ps, pa, pb,
                      po);
    _elemwise_binary_nd(kern, fast_kern, es, (const char *)a->data, pa,
                        (const char *)b->data, pb, (char *)out->data, po, ps,
                        bcast_ndim);
  }
}

/* Backward-compatible wrapper — no SIMD fast kernel */
static inline void _binary_op(const struct NumcArray *a,
                              const struct NumcArray *b, struct NumcArray *out,
                              const NumcBinaryKernel *table) {
  _binary_op_ex(a, b, out, table, nullptr);
}

/* -- Ternary op dispatch -------------------------------------------- */

/**
 * @brief Dispatch element-wise ternary operation.
 *
 * @param cond  Condition array.
 * @param a     First input array.
 * @param b     Second input array.
 * @param out   Output array.
 * @param table Kernel function table for the operation.
 */
static inline void _ternary_op(const struct NumcArray *cond,
                               const struct NumcArray *a,
                               const struct NumcArray *b, struct NumcArray *out,
                               const NumcTernaryKernel *table,
                               const NumcTernaryKernel *u8cond_table) {
  /* cond is validated to be either a/b/out's dtype or uint8. When it is a
   * uint8 mask over a wider value dtype, use the uint8-cond kernels and the
   * mask's own element size as the cond stride. */
  int u8cond = cond->dtype != a->dtype;
  NumcTernaryKernel kern = u8cond ? u8cond_table[a->dtype] : table[a->dtype];
  intptr_t es = (intptr_t)a->elem_size;
  intptr_t esc = (intptr_t)cond->elem_size;

  if (cond->is_contiguous && a->is_contiguous && b->is_contiguous &&
      out->is_contiguous) {
    kern((const char *)cond->data, (const char *)a->data, (const char *)b->data,
         (char *)out->data, a->size, esc, es, es, es);
  } else {
    size_t ps[NUMC_MAX_DIMENSIONS], pc[NUMC_MAX_DIMENSIONS],
        pa[NUMC_MAX_DIMENSIONS], pb[NUMC_MAX_DIMENSIONS],
        po[NUMC_MAX_DIMENSIONS];
    _sort_axes_ternary(a->dim, a->shape, cond->strides, a->strides, b->strides,
                       out->strides, ps, pc, pa, pb, po);
    _elemwise_ternary_nd(kern, (const char *)cond->data, pc,
                         (const char *)a->data, pa, (const char *)b->data, pb,
                         (char *)out->data, po, ps, a->dim);
  }
}

/**
 * @brief Dispatch element-wise quaternary operation.
 *
 * @param a     First input array.
 * @param b     Second input array.
 * @param c     Third input array.
 * @param out   Output array.
 * @param table Kernel function table for the operation.
 */
static inline void _quaternary_op(const struct NumcArray *a,
                                  const struct NumcArray *b,
                                  const struct NumcArray *c,
                                  struct NumcArray *out,
                                  const NumcQuaternaryKernel *table) {
  NumcQuaternaryKernel kern = table[a->dtype];
  intptr_t es = (intptr_t)a->elem_size;

  if (a->is_contiguous && b->is_contiguous && c->is_contiguous &&
      out->is_contiguous) {
    kern((const char *)a->data, (const char *)b->data, (const char *)c->data,
         (char *)out->data, a->size, es, es, es, es);
  } else {
    size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
        pb[NUMC_MAX_DIMENSIONS], pc[NUMC_MAX_DIMENSIONS],
        po[NUMC_MAX_DIMENSIONS];
    _sort_axes_quaternary(a->dim, a->shape, a->strides, b->strides, c->strides,
                          out->strides, ps, pa, pb, pc, po);
    _elemwise_quaternary_nd(kern, (const char *)a->data, pa,
                            (const char *)b->data, pb, (const char *)c->data,
                            pc, (char *)out->data, po, ps, a->dim);
  }
}

/* -- Scalar Conversion ------------------------------------------------ */

/**
 * @brief Convert a double value to the target data type in a buffer.
 *
 * @param value The double value to convert.
 * @param dtype The target data type.
 * @param buf   The destination buffer (must be at least 8 bytes).
 */
static inline void _double_to_dtype(double value, NumcDType dtype,
                                    char buf[static 8]) {
  memset(buf, 0, 8);

  switch (dtype) {
  case NUMC_DTYPE_INT8:
    *(int8_t *)buf = (int8_t)value;
    break;
  case NUMC_DTYPE_INT16:
    *(int16_t *)buf = (int16_t)value;
    break;
  case NUMC_DTYPE_INT32:
    *(int32_t *)buf = (int32_t)value;
    break;
  case NUMC_DTYPE_INT64:
    *(int64_t *)buf = (int64_t)value;
    break;
  case NUMC_DTYPE_UINT8:
    *(uint8_t *)buf = (uint8_t)value;
    break;
  case NUMC_DTYPE_UINT16:
    *(uint16_t *)buf = (uint16_t)value;
    break;
  case NUMC_DTYPE_UINT32:
    *(uint32_t *)buf = (uint32_t)value;
    break;
  case NUMC_DTYPE_UINT64:
    *(uint64_t *)buf = (uint64_t)value;
    break;
  case NUMC_DTYPE_FLOAT32:
    *(float *)buf = (float)value;
    break;
  case NUMC_DTYPE_FLOAT64:
    *(double *)buf = (double)value;
    break;
  default:
    break;
  }
}

/* -- Scalar op dispatch --------------------------------------------- */

/**
 * @brief Dispatch element-wise scalar operation.
 *
 * @param a          Input array.
 * @param scalar_buf Pointer to the scalar value in target data type.
 * @param out        Output array.
 * @param table      Kernel function table for the operation.
 */
static inline void _scalar_op(const struct NumcArray *a, const char *scalar_buf,
                              struct NumcArray *out,
                              const NumcBinaryKernel *table) {
  NumcBinaryKernel kern = table[a->dtype];

  if (a->is_contiguous && out->is_contiguous) {
    /* Flat fast path: sa = es, sb = 0, so = es -> hits kernel PATH 2 */
    intptr_t es = (intptr_t)a->elem_size;
    kern((const char *)a->data, scalar_buf, (char *)out->data, a->size, es, 0,
         es);
  } else {
    size_t zero_strides[NUMC_MAX_DIMENSIONS] = {0};
    size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
        pb[NUMC_MAX_DIMENSIONS], po[NUMC_MAX_DIMENSIONS];
    _sort_axes_binary(a->dim, a->shape, a->strides, zero_strides, out->strides,
                      ps, pa, pb, po);
    _elemwise_binary_nd(kern, nullptr, 0, (const char *)a->data, pa, scalar_buf,
                        pb, (char *)out->data, po, ps, a->dim);
  }
}

/**
 * @brief Dispatch element-wise scalar operation in-place.
 *
 * @param a     Array to be modified.
 * @param scalar Scalar value (double).
 * @param table Kernel function table for the operation.
 * @return 0 on success, negative error code on failure.
 */
static inline int _scalar_op_inplace(struct NumcArray *a, double scalar,
                                     const NumcBinaryKernel *table) {
  if (!a) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "scalar op in-place: arr is NULL");
    return NUMC_ERR_NULL;
  }

  char buf[8];
  _double_to_dtype(scalar, a->dtype, buf);
  NumcBinaryKernel kern = table[a->dtype];

  if (a->is_contiguous) {
    intptr_t es = (intptr_t)a->elem_size;
    kern((const char *)a->data, buf, (char *)a->data, a->size, es, 0, es);
  } else {
    size_t zero_strides[NUMC_MAX_DIMENSIONS] = {0};
    size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
        pb[NUMC_MAX_DIMENSIONS], po[NUMC_MAX_DIMENSIONS];
    _sort_axes_binary(a->dim, a->shape, a->strides, zero_strides, a->strides,
                      ps, pa, pb, po);
    _elemwise_binary_nd(kern, nullptr, 0, (const char *)a->data, pa, buf, pb,
                        (char *)a->data, po, ps, a->dim);
  }
  return 0;
}

/* -- Unary op dispatch ---------------------------------------------- */

/**
 * @brief Dispatch element-wise unary operation.
 *
 * @param a     Input array.
 * @param out   Output array.
 * @param table Kernel function table for the operation.
 * @return 0 on success, negative error code on failure.
 */
static inline int _unary_op(const struct NumcArray *a, struct NumcArray *out,
                            const NumcUnaryKernel *table) {
  NumcUnaryKernel kern = table[a->dtype];

  if (a->is_contiguous && out->is_contiguous) {
    intptr_t es = (intptr_t)a->elem_size;
    kern((const char *)a->data, (char *)out->data, a->size, es, es);
  } else {
    size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
        po[NUMC_MAX_DIMENSIONS];
    _sort_axes_unary(a->dim, a->shape, a->strides, out->strides, ps, pa, po);
    _elemwise_unary_nd(kern, (const char *)a->data, pa, (char *)out->data, po,
                       ps, a->dim);
  }

  return 0;
}

/**
 * @brief Dispatch element-wise unary operation in-place.
 *
 * @param a     Array to be modified.
 * @param table Kernel function table for the operation.
 * @return 0 on success, negative error code on failure.
 */
static inline int _unary_op_inplace(struct NumcArray *a,
                                    const NumcUnaryKernel *table) {
  if (!a) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "unary op in-place: arr is NULL");
    return NUMC_ERR_NULL;
  }

  NumcUnaryKernel kern = table[a->dtype];

  if (a->is_contiguous) {
    intptr_t es = (intptr_t)a->elem_size;
    kern((const char *)a->data, (char *)a->data, a->size, es, es);
  } else {
    size_t ps[NUMC_MAX_DIMENSIONS], pa[NUMC_MAX_DIMENSIONS],
        po[NUMC_MAX_DIMENSIONS];
    _sort_axes_unary(a->dim, a->shape, a->strides, a->strides, ps, pa, po);
    _elemwise_unary_nd(kern, (const char *)a->data, pa, (char *)a->data, po, ps,
                       a->dim);
  }
  return 0;
}

#endif
