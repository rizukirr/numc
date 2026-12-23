#include "../helpers.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* -- numc_manual_seed reproducibility ------------------------------*/

static int test_seed_reproducible(void) {
  NumcCtx *ctx = numc_ctx_create();

  numc_manual_seed(42);
  NumcArray *a = numc_array_rand(ctx, (size_t[]){8}, 1, NUMC_DTYPE_FLOAT32);

  numc_manual_seed(42);
  NumcArray *b = numc_array_rand(ctx, (size_t[]){8}, 1, NUMC_DTYPE_FLOAT32);

  ASSERT_MSG(a != nullptr && b != nullptr, "rand arrays must not be NULL");

  float *pa = (float *)numc_array_data(a);
  float *pb = (float *)numc_array_data(b);
  for (size_t i = 0; i < 8; i++) {
    ASSERT_MSG(pa[i] == pb[i], "same seed must produce same sequence");
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_seed_different(void) {
  NumcCtx *ctx = numc_ctx_create();

  numc_manual_seed(1);
  NumcArray *a = numc_array_rand(ctx, (size_t[]){8}, 1, NUMC_DTYPE_FLOAT64);

  numc_manual_seed(2);
  NumcArray *b = numc_array_rand(ctx, (size_t[]){8}, 1, NUMC_DTYPE_FLOAT64);

  ASSERT_MSG(a != nullptr && b != nullptr, "rand arrays must not be NULL");

  double *pa = (double *)numc_array_data(a);
  double *pb = (double *)numc_array_data(b);
  int differs = 0;
  for (size_t i = 0; i < 8; i++) {
    if (pa[i] != pb[i])
      differs = 1;
  }
  ASSERT_MSG(differs, "different seeds must produce different sequences");

  numc_ctx_free(ctx);
  return 0;
}

/* -- float32 uniform [0, 1) -----------------------------------------*/

static int test_rand_float32_range(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(123);

  NumcArray *a = numc_array_rand(ctx, (size_t[]){1024}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a != nullptr, "rand float32 must not be NULL");

  float *p = (float *)numc_array_data(a);
  for (size_t i = 0; i < 1024; i++) {
    ASSERT_MSG(p[i] >= 0.0f && p[i] < 1.0f, "rand float32 must be in [0, 1)");
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_rand_float32_not_all_zero(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(7);

  NumcArray *a = numc_array_rand(ctx, (size_t[]){64}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a != nullptr, "rand float32 must not be NULL");

  float *p = (float *)numc_array_data(a);
  float sum = 0.0f;
  for (size_t i = 0; i < 64; i++)
    sum += p[i];
  ASSERT_MSG(sum > 0.0f, "rand float32 array should not be all zeros");

  numc_ctx_free(ctx);
  return 0;
}

/* -- float64 uniform [0, 1) -----------------------------------------*/

static int test_rand_float64_range(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(456);

  NumcArray *a = numc_array_rand(ctx, (size_t[]){1024}, 1, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG(a != nullptr, "rand float64 must not be NULL");

  double *p = (double *)numc_array_data(a);
  for (size_t i = 0; i < 1024; i++) {
    ASSERT_MSG(p[i] >= 0.0 && p[i] < 1.0, "rand float64 must be in [0, 1)");
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- integer types — basic sanity ----------------------------------*/

static int test_rand_int32_not_uniform_zero(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(99);

  NumcArray *a = numc_array_rand(ctx, (size_t[]){64}, 1, NUMC_DTYPE_INT32);
  ASSERT_MSG(a != nullptr, "rand int32 must not be NULL");

  int32_t *p = (int32_t *)numc_array_data(a);
  int nonzero = 0;
  for (size_t i = 0; i < 64; i++) {
    if (p[i] != 0)
      nonzero++;
  }
  ASSERT_MSG(nonzero > 0, "rand int32 should produce non-zero values");

  numc_ctx_free(ctx);
  return 0;
}

static int test_rand_uint8_range(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(55);

  NumcArray *a = numc_array_rand(ctx, (size_t[]){256}, 1, NUMC_DTYPE_UINT8);
  ASSERT_MSG(a != nullptr, "rand uint8 must not be NULL");

  uint8_t *p = (uint8_t *)numc_array_data(a);
  /* uint8 is always in [0, 255] by type — just check array was created */
  (void)p;

  numc_ctx_free(ctx);
  return 0;
}

/* -- multi-dimensional ----------------------------------------------*/

static int test_rand_2d(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(11);

  NumcArray *a = numc_array_rand(ctx, (size_t[]){4, 8}, 2, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a != nullptr, "rand 2D must not be NULL");
  ASSERT_MSG(numc_array_ndim(a) == 2, "rand 2D ndim should be 2");
  ASSERT_MSG(numc_array_size(a) == 32, "rand 2D size should be 32");

  float *p = (float *)numc_array_data(a);
  for (size_t i = 0; i < 32; i++) {
    ASSERT_MSG(p[i] >= 0.0f && p[i] < 1.0f,
               "rand 2D float32 must be in [0, 1)");
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_rand_3d(void) {
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(22);

  NumcArray *a =
      numc_array_rand(ctx, (size_t[]){2, 3, 4}, 3, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG(a != nullptr, "rand 3D must not be NULL");
  ASSERT_MSG(numc_array_size(a) == 24, "rand 3D size should be 24");

  double *p = (double *)numc_array_data(a);
  for (size_t i = 0; i < 24; i++) {
    ASSERT_MSG(p[i] >= 0.0 && p[i] < 1.0, "rand 3D float64 must be in [0, 1)");
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- error cases ----------------------------------------------------*/

static int test_rand_null_ctx(void) {
  NumcArray *a = numc_array_rand(nullptr, (size_t[]){4}, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a == nullptr, "rand with NULL ctx must return NULL");
  return 0;
}

static int test_rand_null_shape(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = numc_array_rand(ctx, nullptr, 1, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a == nullptr, "rand with NULL shape must return NULL");
  numc_ctx_free(ctx);
  return 0;
}

static int test_rand_zero_dim(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = numc_array_rand(ctx, (size_t[]){4}, 0, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a == nullptr, "rand with dim=0 must return NULL");
  numc_ctx_free(ctx);
  return 0;
}

/* -- Large arrays must not repeat values ---------------------------*/

static int _compare_u64(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

/* 64-bit values almost never collide, so every repeat is a bug. The odd size
 * also covers the leftovers after the last group of four. */
static int test_rand_large_no_repeats(void) {
  size_t shape[] = {300001};
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(42);
  NumcArray *a = numc_array_rand(ctx, shape, 1, NUMC_DTYPE_UINT64);
  NumcArray *b = numc_array_rand(ctx, shape, 1, NUMC_DTYPE_UINT64);
  ASSERT_MSG_CTX(a && b, "rand must not return NULL", ctx);

  uint64_t *all = malloc(2 * shape[0] * sizeof *all);
  ASSERT_MSG_CTX(all, "malloc failed", ctx);
  memcpy(all, numc_array_data(a), shape[0] * sizeof *all);
  memcpy(all + shape[0], numc_array_data(b), shape[0] * sizeof *all);
  numc_ctx_free(ctx);

  qsort(all, 2 * shape[0], sizeof *all, _compare_u64);
  size_t repeats = 0;
  for (size_t i = 1; i < 2 * shape[0]; i++)
    repeats += all[i] == all[i - 1];
  free(all);
  ASSERT_MSG(repeats == 0, "large rand arrays must not repeat values");
  return 0;
}

/* float64 has its own AVX2 kernel. 53 random bits collide rarely enough to
 * expect none in 300,001 values. */
static int test_rand_large_f64_no_repeats(void) {
  size_t shape[] = {300001};
  NumcCtx *ctx = numc_ctx_create();
  numc_manual_seed(42);
  NumcArray *a = numc_array_rand(ctx, shape, 1, NUMC_DTYPE_FLOAT64);
  ASSERT_MSG_CTX(a, "rand must not return NULL", ctx);

  /* Positive doubles sort the same way as their bits. */
  uint64_t *v = numc_array_data(a);
  qsort(v, shape[0], sizeof *v, _compare_u64);
  for (size_t i = 1; i < shape[0]; i++)
    ASSERT_MSG_CTX(v[i] != v[i - 1], "large f64 arrays must not repeat", ctx);
  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== random/test_rand ===\n\n");

  printf("numc_manual_seed:\n");
  RUN_TEST(test_seed_reproducible);
  RUN_TEST(test_seed_different);

  printf("\nnumc_array_rand float:\n");
  RUN_TEST(test_rand_float32_range);
  RUN_TEST(test_rand_float32_not_all_zero);
  RUN_TEST(test_rand_float64_range);

  printf("\nnumc_array_rand integer:\n");
  RUN_TEST(test_rand_int32_not_uniform_zero);
  RUN_TEST(test_rand_uint8_range);

  printf("\nnumc_array_rand multi-dimensional:\n");
  RUN_TEST(test_rand_2d);
  RUN_TEST(test_rand_3d);

  printf("\nnumc_array_rand error cases:\n");
  RUN_TEST(test_rand_null_ctx);
  RUN_TEST(test_rand_null_shape);
  RUN_TEST(test_rand_zero_dim);
  RUN_TEST(test_rand_large_no_repeats);
  RUN_TEST(test_rand_large_f64_no_repeats);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
