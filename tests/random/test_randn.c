#include "../helpers.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* -- Box-Muller spare caching — consecutive calls differ ------------*/

static int test_randn_consecutive_differ(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(42);

  NumcArray *a = numc_array_randn(ctx, (size_t[]){64}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a != nullptr, "randn float32 must not be NULL");

  float *p = (float *)numc_array_data(a);
  /* With Box-Muller spare, pairs of elements come from the same call.
   * Across 64 elements we expect non-identical adjacent pairs. */
  int pairs_differ = 0;
  for (size_t i = 0; i + 1 < 64; i += 2) {
    if (p[i] != p[i + 1])
      pairs_differ++;
  }
  ASSERT_MSG(pairs_differ > 0,
             "randn pairs should not all be equal (spare caching)");

  numc_ctx_free(ctx);
  return 0;
}

/* -- float32 N(0,1): mean ~ 0, std ~ 1 over large sample -----------*/

static int test_randn_float32_stats(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(1234);

  const size_t n = 4096;
  NumcArray *a = numc_array_randn(ctx, (size_t[]){n}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a != nullptr, "randn float32 large must not be NULL");

  float *p = (float *)numc_array_data(a);
  double sum = 0.0, sum2 = 0.0;
  for (size_t i = 0; i < n; i++) {
    sum += p[i];
    sum2 += (double)p[i] * p[i];
  }
  double mean = sum / (double)n;
  double var = sum2 / (double)n - mean * mean;
  double std = sqrt(var);

  /* With n=4096 the CLT gives very tight bounds:
   * |mean| < 3 * (1/sqrt(n)) ~ 0.047   =>  use 0.15 for safety
   * std in (0.9, 1.1)                                              */
  ASSERT_MSG(fabs(mean) < 0.15, "randn float32 mean should be close to 0");
  ASSERT_MSG(std > 0.9 && std < 1.1, "randn float32 std should be close to 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- float64 N(0,1): mean ~ 0, std ~ 1 over large sample -----------*/

static int test_randn_float64_stats(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(5678);

  const size_t n = 4096;
  NumcArray *a = numc_array_randn(ctx, (size_t[]){n}, 1, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG(a != nullptr, "randn float64 large must not be NULL");

  double *p = (double *)numc_array_data(a);
  double sum = 0.0, sum2 = 0.0;
  for (size_t i = 0; i < n; i++) {
    sum += p[i];
    sum2 += p[i] * p[i];
  }
  double mean = sum / (double)n;
  double var = sum2 / (double)n - mean * mean;
  double std = sqrt(var);

  ASSERT_MSG(fabs(mean) < 0.15, "randn float64 mean should be close to 0");
  ASSERT_MSG(std > 0.9 && std < 1.1, "randn float64 std should be close to 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- A uniform draw of exactly 0 ------------------------------------*/

/* This seed makes the first raw draw less than 2^41, so the first float32 u1
 * is 0. The cosine it is paired with is above 0.7 at every vector length, so
 * a radius that is too large shows up in the output. 5.8 is just above the
 * radius of the smallest nonzero u1, 2^-23, which is 5.65, and of the value
 * that stands in for 0, 2^-24, which is 5.77. */
static int test_randn_float32_zero_draw(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(UINT64_C(0xca9cb67091bc2a6e));

  const size_t n = 128;
  NumcArray *a = numc_array_randn(ctx, (size_t[]){n}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG_CTX(a, "randn must not return NULL", ctx);

  const float *p = numc_array_data(a);
  for (size_t i = 0; i < n; i++)
    ASSERT_MSG_CTX(isfinite(p[i]) && fabsf(p[i]) < 5.8f,
                   "randn float32 value out of reach of a 23 bit draw", ctx);

  numc_ctx_free(ctx);
  return 0;
}

/* -- reproducibility ------------------------------------------------*/

static int test_randn_seed_reproducible(void) {
  NumcCtx *ctx = numc_ctx_create();

  numc_manual_seed(99);
  NumcArray *a = numc_array_randn(ctx, (size_t[]){16}, 1, NUMC_DTYPE_FLOAT64);

  numc_manual_seed(99);
  NumcArray *b = numc_array_randn(ctx, (size_t[]){16}, 1, NUMC_DTYPE_FLOAT64);

  ASSERT_MSG(a != nullptr && b != nullptr, "randn arrays must not be NULL");

  double *pa = (double *)numc_array_data(a);
  double *pb = (double *)numc_array_data(b);
  for (size_t i = 0; i < 16; i++) {
    ASSERT_MSG(pa[i] == pb[i], "same seed must produce same randn sequence");
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- integer dtypes produce near-zero values (N(0,1) cast) ---------*/

static int test_randn_int32_near_zero(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(77);

  const size_t n = 512;
  NumcArray *a = numc_array_randn(ctx, (size_t[]){n}, 1, NUMC_DTYPE_INT32);
  ASSERT_MSG(a != nullptr, "randn int32 must not be NULL");

  int32_t *p = (int32_t *)numc_array_data(a);
  /* N(0,1) cast to int: ~99.7% of values in [-3, 3] */
  size_t in_range = 0;
  for (size_t i = 0; i < n; i++) {
    if (p[i] >= -3 && p[i] <= 3)
      in_range++;
  }
  /* Expect at least 95% in [-3, 3] */
  ASSERT_MSG(in_range > n * 95 / 100, "randn int32 should mostly be near zero");

  numc_ctx_free(ctx);
  return 0;
}

/* -- multi-dimensional ----------------------------------------------*/

static int test_randn_2d(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(33);

  NumcArray *a =
      numc_array_randn(ctx, (size_t[]){8, 16}, 2, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a != nullptr, "randn 2D must not be NULL");
  ASSERT_MSG(numc_array_size(a) == 128, "randn 2D size should be 128");
  ASSERT_MSG(numc_array_ndim(a) == 2, "randn 2D ndim should be 2");

  numc_ctx_free(ctx);
  return 0;
}

/* -- error cases ----------------------------------------------------*/

static int test_randn_null_ctx(void) {
  NumcArray *a =
      numc_array_randn(nullptr, (size_t[]){4}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a == nullptr, "randn with NULL ctx must return NULL");
  return 0;
}

static int test_randn_null_shape(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = numc_array_randn(ctx, nullptr, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a == nullptr, "randn with NULL shape must return NULL");
  numc_ctx_free(ctx);
  return 0;
}

/* -- Large arrays, which are filled by several threads -------------*/

static int _compare_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

/* 53 random bits collide rarely enough to expect no repeats. */
static int test_randn_large_no_repeats(void) {
  size_t shape[] = {300001};
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(42);
  NumcArray *a = numc_array_randn(ctx, shape, 1, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG_CTX(a, "randn must not return NULL", ctx);

  double *v = numc_array_data(a);
  double sum = 0, squares = 0;
  for (size_t i = 0; i < shape[0]; i++) {
    sum += v[i];
    squares += v[i] * v[i];
  }
  /* 0.01 is over 3.8 standard errors for both, and the seed is fixed. */
  ASSERT_MSG_CTX(fabs(sum / (double)shape[0]) < 0.01, "mean must be 0", ctx);
  ASSERT_MSG_CTX(fabs(squares / (double)shape[0] - 1) < 0.01,
                 "variance must be 1", ctx);

  qsort(v, shape[0], sizeof *v, _compare_double);
  size_t repeats = 0;
  for (size_t i = 1; i < shape[0]; i++)
    repeats += v[i] == v[i - 1];
  numc_ctx_free(ctx);
  ASSERT_MSG(repeats == 0, "large randn arrays must not repeat values");
  return 0;
}

/* The seed must reach every part of the array, and a second call must go on
 * with new values. */
static int test_randn_large_follows_seed(void) {
  size_t shape[] = {300001};
  size_t bytes = shape[0] * sizeof(double);
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(1);
  NumcArray *a = numc_array_randn(ctx, shape, 1, NUMC_DTYPE_FLOAT64);
  NumcArray *next = numc_array_randn(ctx, shape, 1, NUMC_DTYPE_FLOAT64);
  numc_manual_seed(1);
  NumcArray *same = numc_array_randn(ctx, shape, 1, NUMC_DTYPE_FLOAT64);
  numc_manual_seed(2);
  NumcArray *other = numc_array_randn(ctx, shape, 1, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG_CTX(a && next && same && other, "randn returned NULL", ctx);

  const double *va = numc_array_data(a), *vn = numc_array_data(next),
               *vo = numc_array_data(other);
  ASSERT_MSG_CTX(memcmp(va, numc_array_data(same), bytes) == 0,
                 "same seed must give the same values", ctx);
  size_t equal = 0;
  for (size_t i = 0; i < shape[0]; i++)
    equal += (va[i] == vn[i]) + (va[i] == vo[i]);
  numc_ctx_free(ctx);
  ASSERT_MSG(equal == 0, "another call or seed must give other values");
  return 0;
}

/* An odd count leaves half of a Box-Muller pair over. */
static int test_randn_seed_drops_leftover(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(7);
  NumcArray *a = numc_array_randn(ctx, (size_t[]){3}, 1, NUMC_DTYPE_FLOAT64);
  numc_manual_seed(7);
  NumcArray *b = numc_array_randn(ctx, (size_t[]){3}, 1, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG_CTX(a && b, "randn must not return NULL", ctx);
  ASSERT_MSG_CTX(
      memcmp(numc_array_data(a), numc_array_data(b), 3 * sizeof(double)) == 0,
      "same seed must give the same values", ctx);
  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== random/test_randn ===\n\n");

  printf("numc_array_randn correctness:\n");
  RUN_TEST(test_randn_consecutive_differ);
  RUN_TEST(test_randn_float32_stats);
  RUN_TEST(test_randn_float64_stats);
  RUN_TEST(test_randn_float32_zero_draw);
  RUN_TEST(test_randn_seed_reproducible);

  printf("\nnumc_array_randn integer dtypes:\n");
  RUN_TEST(test_randn_int32_near_zero);

  printf("\nnumc_array_randn multi-dimensional:\n");
  RUN_TEST(test_randn_2d);

  printf("\nnumc_array_randn error cases:\n");
  RUN_TEST(test_randn_null_ctx);
  RUN_TEST(test_randn_null_shape);
  RUN_TEST(test_randn_large_no_repeats);
  RUN_TEST(test_randn_large_follows_seed);
  RUN_TEST(test_randn_seed_drops_leftover);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
