#ifndef NUMC_MATH_H
#define NUMC_MATH_H

#include "numc/export.h"

typedef struct NumcArray NumcArray;

/* Every function returns 0 on success and a negative error code on failure.
 * Views and slices work as inputs and outputs. */

/* --- Arithmetic: out = a op b --- */

NUMC_API int numc_add(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_sub(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_mul(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_div(const NumcArray *a, const NumcArray *b, NumcArray *out);

/* --- Arithmetic with a scalar, which is first converted to the dtype of a ---
 */

NUMC_API int numc_add_scalar(const NumcArray *a, double scalar, NumcArray *out);
NUMC_API int numc_sub_scalar(const NumcArray *a, double scalar, NumcArray *out);
NUMC_API int numc_mul_scalar(const NumcArray *a, double scalar, NumcArray *out);
NUMC_API int numc_div_scalar(const NumcArray *a, double scalar, NumcArray *out);
NUMC_API int numc_add_scalar_inplace(NumcArray *a, double scalar);
NUMC_API int numc_sub_scalar_inplace(NumcArray *a, double scalar);
NUMC_API int numc_mul_scalar_inplace(NumcArray *a, double scalar);
NUMC_API int numc_div_scalar_inplace(NumcArray *a, double scalar);

/* Element-wise math: out = f(a). The _inplace forms write back to a. */

/** out = a ^ b. */
NUMC_API int numc_pow(NumcArray *a, NumcArray *b, NumcArray *out);
/** out = -a. */
NUMC_API int numc_neg(NumcArray *a, NumcArray *out);
NUMC_API int numc_neg_inplace(NumcArray *a);
/** out = |a|. */
NUMC_API int numc_abs(NumcArray *a, NumcArray *out);
NUMC_API int numc_abs_inplace(NumcArray *a);
/** Natural logarithm. */
NUMC_API int numc_log(NumcArray *a, NumcArray *out);
NUMC_API int numc_log_inplace(NumcArray *a);
/** out = e ^ a. */
NUMC_API int numc_exp(NumcArray *a, NumcArray *out);
NUMC_API int numc_exp_inplace(NumcArray *a);
/** Hyperbolic tangent. */
NUMC_API int numc_tanh(NumcArray *a, NumcArray *out);
NUMC_API int numc_tanh_inplace(NumcArray *a);
/** out = 1 / (1 + exp(-a)). */
NUMC_API int numc_sigmoid(NumcArray *a, NumcArray *out);
NUMC_API int numc_sigmoid_inplace(NumcArray *a);
/** Square root. */
NUMC_API int numc_sqrt(NumcArray *a, NumcArray *out);
NUMC_API int numc_sqrt_inplace(NumcArray *a);
/** Limit every element to [min, max]. */
NUMC_API int numc_clip(NumcArray *a, NumcArray *out, double min, double max);
NUMC_API int numc_clip_inplace(NumcArray *a, double min, double max);
/** Larger of a and b, per element. */
NUMC_API int numc_maximum(const NumcArray *a, const NumcArray *b,
                          NumcArray *out);
/** Smaller of a and b, per element. */
NUMC_API int numc_minimum(const NumcArray *a, const NumcArray *b,
                          NumcArray *out);

/* Comparisons. out must be uint8 and gets 1 where true, 0 elsewhere. The
 * _scalar forms compare an integer array with the exact value of the scalar,
 * and round the scalar to float32 for a float32 array. */

/** a == b. */
NUMC_API int numc_eq(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_eq_scalar(const NumcArray *a, double scalar, NumcArray *out);
/** a > b. */
NUMC_API int numc_gt(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_gt_scalar(const NumcArray *a, double scalar, NumcArray *out);
/** a < b. */
NUMC_API int numc_lt(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_lt_scalar(const NumcArray *a, double scalar, NumcArray *out);
/** a >= b. */
NUMC_API int numc_ge(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_ge_scalar(const NumcArray *a, double scalar, NumcArray *out);
/** a <= b. */
NUMC_API int numc_le(const NumcArray *a, const NumcArray *b, NumcArray *out);
NUMC_API int numc_le_scalar(const NumcArray *a, double scalar, NumcArray *out);

/* --- Three inputs --- */

/** out = a * b + c, rounded once. */
NUMC_API int numc_fma(const NumcArray *a, const NumcArray *b,
                      const NumcArray *c, NumcArray *out);
/** out = cond ? a : b. cond has the dtype of a, or uint8. */
NUMC_API int numc_where(const NumcArray *cond, const NumcArray *a,
                        const NumcArray *b, NumcArray *out);

/* Reductions. The plain form covers the whole array, the _axis form one axis.
 * keepdim keeps the reduced axis with size 1. The plain form allocates nothing,
 * so threads may reduce arrays of a shared context at the same time. */

NUMC_API int numc_sum(const NumcArray *a, NumcArray *out);
NUMC_API int numc_sum_axis(const NumcArray *a, int axis, int keepdim,
                           NumcArray *out);
/* The mean of an integer type is exact and truncated toward zero, and the sum
 * cannot overflow. */
NUMC_API int numc_mean(const NumcArray *a, NumcArray *out);
NUMC_API int numc_mean_axis(const NumcArray *a, int axis, int keepdim,
                            NumcArray *out);
NUMC_API int numc_max(const NumcArray *a, NumcArray *out);
NUMC_API int numc_max_axis(const NumcArray *a, int axis, int keepdim,
                           NumcArray *out);
NUMC_API int numc_min(const NumcArray *a, NumcArray *out);
NUMC_API int numc_min_axis(const NumcArray *a, int axis, int keepdim,
                           NumcArray *out);

/* Index of the largest or smallest element. out must be int64. */

NUMC_API int numc_argmax(const NumcArray *a, NumcArray *out);
NUMC_API int numc_argmax_axis(const NumcArray *a, int axis, int keepdim,
                              NumcArray *out);
NUMC_API int numc_argmin(const NumcArray *a, NumcArray *out);
NUMC_API int numc_argmin_axis(const NumcArray *a, int axis, int keepdim,
                              NumcArray *out);

/* --- Linear algebra --- */

/** (M, K) @ (K, N) = (M, N). Integers wrap around on overflow. If b or out is
 * transposed or has gaps between columns, it works on a temporary copy. */
NUMC_API int numc_matmul(const NumcArray *a, const NumcArray *b,
                         NumcArray *out);
/**
 * Dot product, chosen by the ranks of a and b:
 * - 1-D and 1-D: inner product.
 * - 2-D and 2-D: matrix product.
 * - One is 0-D: element-wise product.
 * - N-D and 1-D: sum of products over the last axis of both.
 * - N-D and M-D: over the last axis of a and the second-to-last axis of b.
 */
NUMC_API int numc_dot(const NumcArray *a, const NumcArray *b, NumcArray *out);
/** numc_matmul without SIMD, for testing. */
NUMC_API int numc_matmul_naive(const NumcArray *a, const NumcArray *b,
                               NumcArray *out);

#endif
