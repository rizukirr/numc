#include "../helpers.h"
#include <math.h>
#include <stdlib.h>

/*
 * Tests for the unified numc_matmul() API, which dispatches to packed
 * SIMD GEMM for large ops and naive kernels otherwise.
 *
 * We use 64x64 matrices to exercise the packed GEMM path.
 */

#define N 64

/* -- Float32 ---------------------------------------------------- */

static int test_matmul_f32_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};

  /* A = sequential values, B = identity matrix */
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float *da = (float *)numc_array_data(a);
  float *db = (float *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (float)(i + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1.0f;

  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul f32 identity should succeed", ctx);

  /* A * I = A */
  float *rc = (float *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul f32 A*I should equal A", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_f32_known_result(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sha[] = {2, N};
  size_t shb[] = {N, 2};
  size_t shc[] = {2, 2};

  NumcArray *a = numc_array_create(ctx, sha, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shb, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c = numc_array_create(ctx, shc, 2, NUMC_DTYPE_FLOAT32, nullptr);

  /* a[i][j] = 1.0 for all, b[i][j] = 1.0 for all
   * C = A @ B => each element = N (dot product of N ones) */
  float *da = (float *)numc_array_data(a);
  float *db = (float *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)2 * N; i++)
    da[i] = 1.0f;
  for (size_t i = 0; i < (size_t)N * 2; i++)
    db[i] = 1.0f;

  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul f32 ones should succeed", ctx);

  float *rc = (float *)numc_array_data(c);
  for (size_t i = 0; i < 4; i++) {
    ASSERT_MSG_CTX(rc[i] == (float)N, "matmul f32 ones result should equal N",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- Float64 ---------------------------------------------------- */

static int test_matmul_f64_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};

  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);

  double *da = (double *)numc_array_data(a);
  double *db = (double *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (double)(i + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1.0;

  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul f64 identity should succeed", ctx);

  double *rc = (double *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul f64 A*I should equal A", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_f64_known_result(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sha[] = {2, N};
  size_t shb[] = {N, 2};
  size_t shc[] = {2, 2};

  NumcArray *a = numc_array_create(ctx, sha, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *b = numc_array_create(ctx, shb, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *c = numc_array_create(ctx, shc, 2, NUMC_DTYPE_FLOAT64, nullptr);

  double *da = (double *)numc_array_data(a);
  double *db = (double *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)2 * N; i++)
    da[i] = 1.0;
  for (size_t i = 0; i < (size_t)N * 2; i++)
    db[i] = 1.0;

  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul f64 ones should succeed", ctx);

  double *rc = (double *)numc_array_data(c);
  for (size_t i = 0; i < 4; i++) {
    ASSERT_MSG_CTX(rc[i] == (double)N, "matmul f64 ones result should equal N",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- Rectangular shapes ------------------------------------------ */

static int test_matmul_f32_rect(void) {
  /* (4 x 128) @ (128 x 8) = (4 x 8), ops = 4*128*8 = 4096 * ... > 32k */
  size_t M = 4, K = 128, NN = 64; /* 4*128*64 = 32768, exactly at threshold */
  NumcCtx *ctx = numc_ctx_create();
  size_t sha[] = {M, K}, shb[] = {K, NN}, shc[] = {M, NN};

  NumcArray *a = numc_array_create(ctx, sha, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shb, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c = numc_array_create(ctx, shc, 2, NUMC_DTYPE_FLOAT32, nullptr);

  /* Fill with 1s: each output element = K */
  float *da = (float *)numc_array_data(a);
  float *db = (float *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)M * K; i++)
    da[i] = 1.0f;
  for (size_t i = 0; i < (size_t)K * NN; i++)
    db[i] = 1.0f;

  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul f32 rect should succeed", ctx);

  float *rc = (float *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)M * NN; i++) {
    ASSERT_MSG_CTX(rc[i] == (float)K, "matmul f32 rect result should equal K",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- Verify GEMM and naive agree --------------------------------- */

static int test_matmul_gemm_vs_naive_f32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};

  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c_gemm =
      numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c_naive =
      numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);

  /* Fill with small integers to avoid float rounding differences */
  float *da = (float *)numc_array_data(a);
  float *db = (float *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (float)((i % 7) + 1);
    db[i] = (float)((i % 5) + 1);
  }

  int err1 = numc_matmul(a, b, c_gemm);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0 && err2 == 0, "both matmul paths should succeed",
                 ctx);

  float *rb = (float *)numc_array_data(c_gemm);
  float *rn = (float *)numc_array_data(c_naive);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    float diff = fabsf(rb[i] - rn[i]);
    ASSERT_MSG_CTX(diff < 1e-3f, "BLIS and naive f32 results should match",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_gemm_vs_naive_f64(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};

  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *c_gemm =
      numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *c_naive =
      numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT64, nullptr);

  double *da = (double *)numc_array_data(a);
  double *db = (double *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (double)((i % 7) + 1);
    db[i] = (double)((i % 5) + 1);
  }

  int err1 = numc_matmul(a, b, c_gemm);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0 && err2 == 0, "both matmul paths should succeed",
                 ctx);

  double *rb = (double *)numc_array_data(c_gemm);
  double *rn = (double *)numc_array_data(c_naive);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    double diff = fabs(rb[i] - rn[i]);
    ASSERT_MSG_CTX(diff < 1e-10, "BLIS and naive f64 results should match",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_packed_256_f32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {256, 256};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c_fast =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c_naive =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float *ad = (float *)numc_array_data(a);
  float *bd = (float *)numc_array_data(b);
  for (size_t i = 0; i < 256 * 256; i++) {
    ad[i] = (float)((i % 7) + 1);
    bd[i] = (float)((i % 5) + 1);
  }

  int err1 = numc_matmul(a, b, c_fast);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0, "matmul failed", ctx);
  ASSERT_MSG_CTX(err2 == 0, "matmul_naive failed", ctx);

  const float *r1 = (const float *)numc_array_data(c_fast);
  const float *r2 = (const float *)numc_array_data(c_naive);
  for (size_t i = 0; i < 256 * 256; i++) {
    float diff = r1[i] - r2[i];
    if (diff < 0)
      diff = -diff;
    ASSERT_MSG_CTX(diff < 1e-2f, "packed vs naive mismatch at 256x256", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_packed_256_f64(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {256, 256};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *c_fast =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *c_naive =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT64, nullptr);

  double *ad = (double *)numc_array_data(a);
  double *bd = (double *)numc_array_data(b);
  for (size_t i = 0; i < 256 * 256; i++) {
    ad[i] = (double)((i % 7) + 1);
    bd[i] = (double)((i % 5) + 1);
  }

  int err1 = numc_matmul(a, b, c_fast);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0, "matmul failed", ctx);
  ASSERT_MSG_CTX(err2 == 0, "matmul_naive failed", ctx);

  const double *r1 = (const double *)numc_array_data(c_fast);
  const double *r2 = (const double *)numc_array_data(c_naive);
  for (size_t i = 0; i < 256 * 256; i++) {
    double diff = r1[i] - r2[i];
    if (diff < 0)
      diff = -diff;
    ASSERT_MSG_CTX(diff < 1e-6, "packed vs naive mismatch at 256x256", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

/* -- Int32 ------------------------------------------------------ */

static int test_matmul_i32_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t *da = (int32_t *)numc_array_data(a);
  int32_t *db = (int32_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (int32_t)((i % 10) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul i32 identity should succeed", ctx);
  int32_t *rc = (int32_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul i32 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_gemm_vs_naive_i32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c_gemm = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c_naive = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t *da = (int32_t *)numc_array_data(a);
  int32_t *db = (int32_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (int32_t)((i % 7) + 1);
    db[i] = (int32_t)((i % 5) + 1);
  }
  int err1 = numc_matmul(a, b, c_gemm);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0 && err2 == 0, "both matmul paths should succeed",
                 ctx);
  int32_t *rg = (int32_t *)numc_array_data(c_gemm);
  int32_t *rn = (int32_t *)numc_array_data(c_naive);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rg[i] == rn[i], "GEMM and naive i32 results should match",
                   ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- UInt32 ----------------------------------------------------- */

static int test_matmul_u32_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT32, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT32, nullptr);
  uint32_t *da = (uint32_t *)numc_array_data(a);
  uint32_t *db = (uint32_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (uint32_t)((i % 10) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul u32 identity should succeed", ctx);
  uint32_t *rc = (uint32_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul u32 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- Int16 ------------------------------------------------------ */

static int test_matmul_i16_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  int16_t *da = (int16_t *)numc_array_data(a);
  int16_t *db = (int16_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (int16_t)((i % 10) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul i16 identity should succeed", ctx);
  int16_t *rc = (int16_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul i16 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_gemm_vs_naive_i16(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *c_gemm = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *c_naive = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT16, nullptr);
  int16_t *da = (int16_t *)numc_array_data(a);
  int16_t *db = (int16_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (int16_t)((i % 7) + 1);
    db[i] = (int16_t)((i % 5) + 1);
  }
  int err1 = numc_matmul(a, b, c_gemm);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0 && err2 == 0, "both should succeed", ctx);
  int16_t *rg = (int16_t *)numc_array_data(c_gemm);
  int16_t *rn = (int16_t *)numc_array_data(c_naive);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rg[i] == rn[i], "GEMM and naive i16 should match", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- UInt16 ----------------------------------------------------- */

static int test_matmul_u16_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT16, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT16, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT16, nullptr);
  uint16_t *da = (uint16_t *)numc_array_data(a);
  uint16_t *db = (uint16_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (uint16_t)((i % 10) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul u16 identity should succeed", ctx);
  uint16_t *rc = (uint16_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul u16 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- Int64 ------------------------------------------------------ */

static int test_matmul_i64_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  int64_t *da = (int64_t *)numc_array_data(a);
  int64_t *db = (int64_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (int64_t)((i % 10) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul i64 identity should succeed", ctx);
  int64_t *rc = (int64_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul i64 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_gemm_vs_naive_i64(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  NumcArray *c_gemm = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  NumcArray *c_naive = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT64, nullptr);
  int64_t *da = (int64_t *)numc_array_data(a);
  int64_t *db = (int64_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (int64_t)((i % 7) + 1);
    db[i] = (int64_t)((i % 5) + 1);
  }
  int err1 = numc_matmul(a, b, c_gemm);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0 && err2 == 0, "both should succeed", ctx);
  int64_t *rg = (int64_t *)numc_array_data(c_gemm);
  int64_t *rn = (int64_t *)numc_array_data(c_naive);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rg[i] == rn[i], "GEMM and naive i64 should match", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- UInt64 ----------------------------------------------------- */

static int test_matmul_u64_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT64, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT64, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT64, nullptr);
  uint64_t *da = (uint64_t *)numc_array_data(a);
  uint64_t *db = (uint64_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (uint64_t)((i % 10) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul u64 identity should succeed", ctx);
  uint64_t *rc = (uint64_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul u64 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- Int8 ------------------------------------------------------- */

static int test_matmul_i8_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  int8_t *da = (int8_t *)numc_array_data(a);
  int8_t *db = (int8_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (int8_t)((i % 5) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul i8 identity should succeed", ctx);
  int8_t *rc = (int8_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul i8 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_gemm_vs_naive_i8(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  NumcArray *c_gemm = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  NumcArray *c_naive = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT8, nullptr);
  int8_t *da = (int8_t *)numc_array_data(a);
  int8_t *db = (int8_t *)numc_array_data(b);
  /* Use small values so accumulation stays within i8 range [-128,127].
   * Max per-element: 1*1*64 = 64, well within range. */
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (int8_t)(i % 2);
    db[i] = (int8_t)(i % 2);
  }
  int err1 = numc_matmul(a, b, c_gemm);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0 && err2 == 0, "both should succeed", ctx);
  int8_t *rg = (int8_t *)numc_array_data(c_gemm);
  int8_t *rn = (int8_t *)numc_array_data(c_naive);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rg[i] == rn[i], "GEMM and naive i8 should match", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- UInt8 ------------------------------------------------------ */

static int test_matmul_u8_identity(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT8, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT8, nullptr);
  NumcArray *c = numc_array_create(ctx, sh, 2, NUMC_DTYPE_UINT8, nullptr);
  uint8_t *da = (uint8_t *)numc_array_data(a);
  uint8_t *db = (uint8_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++)
    da[i] = (uint8_t)((i % 5) + 1);
  for (size_t i = 0; i < N; i++)
    db[i * N + i] = 1;
  int err = numc_matmul(a, b, c);
  ASSERT_MSG_CTX(err == 0, "matmul u8 identity should succeed", ctx);
  uint8_t *rc = (uint8_t *)numc_array_data(c);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(rc[i] == da[i], "matmul u8 A*I should equal A", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- Transposed Input Tests --------------------------------------- */

static int test_matmul_f32_transposed_b(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  size_t axes[] = {1, 0};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c1 = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *c2 = numc_array_create(ctx, sh, 2, NUMC_DTYPE_FLOAT32, nullptr);
  float *da = (float *)numc_array_data(a);
  float *db = (float *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (float)((i % 7) + 1);
    db[i] = (float)((i % 5) + 1);
  }
  /* c1 = A @ B (normal) */
  int err1 = numc_matmul(a, b, c1);
  ASSERT_MSG_CTX(err1 == 0, "normal matmul should succeed", ctx);
  /* c2 = A @ (B^T)^T — double in-place transpose is identity (same data) */
  ASSERT_MSG(numc_array_transpose(b, axes) == 0, "transpose should succeed");
  ASSERT_MSG(numc_array_transpose(b, axes) == 0, "transpose should succeed");
  int err2 = numc_matmul(a, b, c2);
  ASSERT_MSG_CTX(err2 == 0, "transposed matmul should succeed", ctx);
  float *r1 = (float *)numc_array_data(c1);
  float *r2 = (float *)numc_array_data(c2);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    float diff = r1[i] - r2[i];
    if (diff < 0)
      diff = -diff;
    ASSERT_MSG_CTX(diff < 1e-3f, "transposed result should match normal", ctx);
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_i32_transposed_a(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sh[] = {N, N};
  size_t axes[] = {1, 0};
  NumcArray *a = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c1 = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c2 = numc_array_create(ctx, sh, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t *da = (int32_t *)numc_array_data(a);
  int32_t *db = (int32_t *)numc_array_data(b);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    da[i] = (int32_t)((i % 7) + 1);
    db[i] = (int32_t)((i % 5) + 1);
  }
  int err1 = numc_matmul(a, b, c1);
  ASSERT_MSG_CTX(err1 == 0, "normal matmul should succeed", ctx);
  /* double in-place transpose is identity */
  ASSERT_MSG(numc_array_transpose(a, axes) == 0, "transpose should succeed");
  ASSERT_MSG(numc_array_transpose(a, axes) == 0, "transpose should succeed");
  int err2 = numc_matmul(a, b, c2);
  ASSERT_MSG_CTX(err2 == 0, "transposed matmul should succeed", ctx);
  int32_t *r1 = (int32_t *)numc_array_data(c1);
  int32_t *r2 = (int32_t *)numc_array_data(c2);
  for (size_t i = 0; i < (size_t)N * N; i++)
    ASSERT_MSG_CTX(r1[i] == r2[i], "transposed result should match normal",
                   ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- Packed GEMM Coverage Tests (Larger Sizes) -------------------- */

static int test_matmul_packed_128_i32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {128, 128};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c_fast =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c_naive =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t *ad = (int32_t *)numc_array_data(a);
  int32_t *bd = (int32_t *)numc_array_data(b);
  for (size_t i = 0; i < 128 * 128; i++) {
    ad[i] = (int32_t)((i % 7) + 1);
    bd[i] = (int32_t)((i % 5) + 1);
  }
  int err1 = numc_matmul(a, b, c_fast);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0, "matmul failed", ctx);
  ASSERT_MSG_CTX(err2 == 0, "matmul_naive failed", ctx);
  const int32_t *r1 = (const int32_t *)numc_array_data(c_fast);
  const int32_t *r2 = (const int32_t *)numc_array_data(c_naive);
  for (size_t i = 0; i < 128 * 128; i++)
    ASSERT_MSG_CTX(r1[i] == r2[i], "packed vs naive i32 mismatch at 128x128",
                   ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_matmul_packed_67_i16(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {67, 67};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *c_fast =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT16, nullptr);
  NumcArray *c_naive =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT16, nullptr);
  int16_t *ad = (int16_t *)numc_array_data(a);
  int16_t *bd = (int16_t *)numc_array_data(b);
  for (size_t i = 0; i < 67 * 67; i++) {
    ad[i] = (int16_t)((i % 5) + 1);
    bd[i] = (int16_t)((i % 3) + 1);
  }
  int err1 = numc_matmul(a, b, c_fast);
  int err2 = numc_matmul_naive(a, b, c_naive);
  ASSERT_MSG_CTX(err1 == 0, "matmul failed", ctx);
  ASSERT_MSG_CTX(err2 == 0, "matmul_naive failed", ctx);
  const int16_t *r1 = (const int16_t *)numc_array_data(c_fast);
  const int16_t *r2 = (const int16_t *)numc_array_data(c_naive);
  for (size_t i = 0; i < 67 * 67; i++)
    ASSERT_MSG_CTX(r1[i] == r2[i], "packed vs naive i16 mismatch at 67x67",
                   ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* -- Edge cases: MR/NR remainder, vector-matrix, fused IR-loop -- */

/* Generic cross-validation helper: GEMM vs naive for arbitrary M×K×N.
 * Uses small integer fills so integer dtypes match exactly and float
 * dtypes match within tolerance. */
#define DEFINE_EDGE_TEST(NAME, M, K, NN, DTYPE, CTYPE, TOL)                \
  static int NAME(void) {                                                  \
    NumcCtx *ctx = numc_ctx_create();                                      \
    size_t sha[] = {M, K}, shb[] = {K, NN}, shc[] = {M, NN};               \
    NumcArray *a = numc_array_create(ctx, sha, 2, DTYPE, nullptr);         \
    NumcArray *b = numc_array_create(ctx, shb, 2, DTYPE, nullptr);         \
    NumcArray *c1 = numc_array_create(ctx, shc, 2, DTYPE, nullptr);        \
    NumcArray *c2 = numc_array_create(ctx, shc, 2, DTYPE, nullptr);        \
    CTYPE *da = (CTYPE *)numc_array_data(a);                               \
    CTYPE *db = (CTYPE *)numc_array_data(b);                               \
    for (size_t i = 0; i < (size_t)(M) * (K); i++)                         \
      da[i] = (CTYPE)((i % 7) + 1);                                        \
    for (size_t i = 0; i < (size_t)(K) * (NN); i++)                        \
      db[i] = (CTYPE)((i % 5) + 1);                                        \
    int e1 = numc_matmul(a, b, c1);                                        \
    int e2 = numc_matmul_naive(a, b, c2);                                  \
    ASSERT_MSG_CTX(e1 == 0 && e2 == 0, #NAME " both should succeed", ctx); \
    CTYPE *r1 = (CTYPE *)numc_array_data(c1);                              \
    CTYPE *r2 = (CTYPE *)numc_array_data(c2);                              \
    for (size_t i = 0; i < (size_t)(M) * (NN); i++) {                      \
      double d = (double)r1[i] - (double)r2[i];                            \
      if (d < 0)                                                           \
        d = -d;                                                            \
      ASSERT_MSG_CTX(d <= TOL, #NAME " GEMM vs naive mismatch", ctx);      \
    }                                                                      \
    numc_ctx_free(ctx);                                                    \
    return 0;                                                              \
  }

/* 1×N and N×1 (vector-matrix multiply) */
DEFINE_EDGE_TEST(test_matmul_f32_1xN, 1, 128, 64, NUMC_DTYPE_FLOAT32, float,
                 1e-3)
DEFINE_EDGE_TEST(test_matmul_f32_Nx1, 64, 128, 1, NUMC_DTYPE_FLOAT32, float,
                 1e-3)
DEFINE_EDGE_TEST(test_matmul_f64_1xN, 1, 64, 32, NUMC_DTYPE_FLOAT64, double,
                 1e-10)
DEFINE_EDGE_TEST(test_matmul_f64_Nx1, 32, 64, 1, NUMC_DTYPE_FLOAT64, double,
                 1e-10)

/* MR remainder: M not divisible by MR=6 */
DEFINE_EDGE_TEST(test_matmul_f32_mr_rem, 100, 128, 64, NUMC_DTYPE_FLOAT32,
                 float, 1e-3)
DEFINE_EDGE_TEST(test_matmul_f64_mr_rem, 100, 64, 32, NUMC_DTYPE_FLOAT64,
                 double, 1e-10)
DEFINE_EDGE_TEST(test_matmul_i32_mr_rem, 100, 128, 64, NUMC_DTYPE_INT32,
                 int32_t, 0)
DEFINE_EDGE_TEST(test_matmul_u32_packed, 100, 128, 100, NUMC_DTYPE_UINT32,
                 uint32_t, 0)
DEFINE_EDGE_TEST(test_matmul_i64_mr_rem, 100, 64, 64, NUMC_DTYPE_INT64, int64_t,
                 0)

/* NR remainder: N not divisible by NR (16 for f32, 8 for f64) */
DEFINE_EDGE_TEST(test_matmul_f32_nr_rem, 64, 128, 100, NUMC_DTYPE_FLOAT32,
                 float, 1e-3)
DEFINE_EDGE_TEST(test_matmul_f64_nr_rem, 32, 64, 100, NUMC_DTYPE_FLOAT64,
                 double, 1e-10)

/* Both MR and NR remainder */
DEFINE_EDGE_TEST(test_matmul_f32_mr_nr_rem, 100, 128, 100, NUMC_DTYPE_FLOAT32,
                 float, 1e-3)
DEFINE_EDGE_TEST(test_matmul_f64_mr_nr_rem, 50, 64, 50, NUMC_DTYPE_FLOAT64,
                 double, 1e-10)

/* Exact MC boundary: exercises fused IR-loop with zero remainder.
 * f32: MC=144, MR=6 → 144/6=24 full tiles. */
DEFINE_EDGE_TEST(test_matmul_f32_exact_mc, 144, 256, 64, NUMC_DTYPE_FLOAT32,
                 float, 1e-2)

/* MC+remainder: 148 rows → 24 full MR tiles + 4-row remainder */
DEFINE_EDGE_TEST(test_matmul_f32_mc_rem, 148, 256, 64, NUMC_DTYPE_FLOAT32,
                 float, 1e-2)

/* KC boundary: K exactly equals KC (256 for f32) → single KC iteration */
DEFINE_EDGE_TEST(test_matmul_f32_exact_kc, 64, 256, 64, NUMC_DTYPE_FLOAT32,
                 float, 1e-2)

/* KC+remainder: K > KC → multiple KC iterations with remainder */
DEFINE_EDGE_TEST(test_matmul_f32_kc_rem, 64, 300, 64, NUMC_DTYPE_FLOAT32, float,
                 1e-2)

/* Small edge: 7×7 (just above MR, below GEMMSUP threshold for some types) */
DEFINE_EDGE_TEST(test_matmul_f32_7x7, 7, 7, 7, NUMC_DTYPE_FLOAT32, float, 1e-3)
DEFINE_EDGE_TEST(test_matmul_i32_7x7, 7, 7, 7, NUMC_DTYPE_INT32, int32_t, 0)

/* Prime dimensions: 97×101×103 (no nice divisibility) */
DEFINE_EDGE_TEST(test_matmul_f32_prime, 97, 101, 103, NUMC_DTYPE_FLOAT32, float,
                 1e-2)
DEFINE_EDGE_TEST(test_matmul_f64_prime, 97, 101, 103, NUMC_DTYPE_FLOAT64,
                 double, 1e-8)
DEFINE_EDGE_TEST(test_matmul_i32_prime, 97, 101, 103, NUMC_DTYPE_INT32, int32_t,
                 0)
DEFINE_EDGE_TEST(test_matmul_i16_prime, 37, 41, 43, NUMC_DTYPE_INT16, int16_t,
                 0)

#undef DEFINE_EDGE_TEST

/* -- main --------------------------------------------------------- */

/* -- Strided inputs and 8-bit overflow, against a plain loop --------- */

static double _load(const NumcArray *x, size_t i, size_t j) {
  size_t s[2];
  numc_array_strides(x, s);
  const char *p = (const char *)numc_array_data(x) + i * s[0] + j * s[1];
  switch (numc_array_dtype(x)) {
  case NUMC_DTYPE_INT8:
    return *(const int8_t *)p;
  case NUMC_DTYPE_UINT8:
    return *(const uint8_t *)p;
  case NUMC_DTYPE_INT16:
    return *(const int16_t *)p;
  case NUMC_DTYPE_UINT16:
    return *(const uint16_t *)p;
  case NUMC_DTYPE_INT32:
    return *(const int32_t *)p;
  case NUMC_DTYPE_UINT32:
    return *(const uint32_t *)p;
  case NUMC_DTYPE_INT64:
    return (double)*(const int64_t *)p;
  case NUMC_DTYPE_UINT64:
    return (double)*(const uint64_t *)p;
  case NUMC_DTYPE_FLOAT32:
    return *(const float *)p;
  default:
    return *(const double *)p;
  }
}

/* rows x cols filled with 0..mod-1. Transposed arrays are created the other way
 * round and then transposed, so their columns are not packed. */
static NumcArray *_filled(NumcCtx *ctx, size_t rows, size_t cols, int mod,
                          NumcDType dtype, bool transposed) {
  size_t shape[] = {transposed ? cols : rows, transposed ? rows : cols};
  NumcArray *x = numc_array_create(ctx, shape, 2, dtype, nullptr);
  if (!x)
    return nullptr;
  size_t elem = numc_dtype_size(dtype);
  char *p = numc_array_data(x);
  for (size_t i = 0; i < rows * cols; i++, p += elem) {
    int v = (int)((i * 7 + i / 11) % (size_t)mod);
    if (dtype == NUMC_DTYPE_FLOAT32)
      *(float *)p = (float)v;
    else if (dtype == NUMC_DTYPE_FLOAT64)
      *(double *)p = v;
    else
      for (size_t b = 0; b < elem; b++)
        p[b] = (char)(b < sizeof v ? v >> (8 * b) : 0);
  }
  if (transposed && numc_array_transpose(x, (size_t[]){1, 0}) != 0)
    return nullptr;
  return x;
}

typedef int (*MatmulFn)(const NumcArray *, const NumcArray *, NumcArray *);

static int _check_against_loop(MatmulFn fn, NumcDType dtype, size_t m, size_t k,
                               size_t n, int mod, bool ta, bool tb, bool tout) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = _filled(ctx, m, k, mod, dtype, ta);
  NumcArray *b = _filled(ctx, k, n, mod, dtype, tb);
  NumcArray *out = _filled(ctx, m, n, mod, dtype, tout);
  ASSERT_MSG_CTX(a && b && out, "setup failed", ctx);
  ASSERT_MSG_CTX(fn(a, b, out) == 0, "matmul should succeed", ctx);

  int64_t *bv = malloc(k * n * sizeof *bv);
  int64_t *row = malloc(n * sizeof *row);
  bool ok = bv && row;
  for (size_t i = 0; ok && i < k * n; i++)
    bv[i] = (int64_t)_load(b, i / n, i % n);
  for (size_t i = 0; ok && i < m; i++) {
    memset(row, 0, n * sizeof *row);
    for (size_t p = 0; p < k; p++) {
      int64_t aip = (int64_t)_load(a, i, p);
      for (size_t j = 0; j < n; j++)
        row[j] += aip * bv[p * n + j];
    }
    for (size_t j = 0; ok && j < n; j++) {
      int64_t want = dtype == NUMC_DTYPE_INT8    ? (int8_t)row[j]
                     : dtype == NUMC_DTYPE_UINT8 ? (uint8_t)row[j]
                                                 : row[j];
      ok = _load(out, i, j) == (double)want;
    }
  }
  free(bv);
  free(row);
  ASSERT_MSG_CTX(ok, "wrong product", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* flags: 1 transposes a, 2 transposes b, 4 transposes out. */
static int _check_strided(MatmulFn fn, size_t m, size_t k, size_t n,
                          int flags) {
  for (int t = NUMC_DTYPE_INT8; t <= NUMC_DTYPE_FLOAT64; t++)
    if (_check_against_loop(fn, (NumcDType)t, m, k, n, 3, flags & 1, flags & 2,
                            flags & 4))
      return 1;
  return 0;
}

static int test_matmul_strided_small(void) {
  for (int flags = 0; flags < 8; flags++)
    if (_check_strided(numc_matmul, 9, 14, 21, flags))
      return 1;
  return 0;
}

/* 197 x 200 x 211 is above every small-matrix cutoff up to 192^3. */
static int test_matmul_strided_packed(void) {
  return _check_strided(numc_matmul, 197, 200, 211, 2) ||
         _check_strided(numc_matmul, 197, 200, 211, 7);
}

static int test_matmul_strided_naive(void) {
  for (int flags = 0; flags < 8; flags++)
    if (_check_strided(numc_matmul_naive, 9, 14, 21, flags))
      return 1;
  return 0;
}

/* 8-bit products wrap around like the other integer types at every size. 600 is
 * longer than one block of 512, so partial sums are stored and added to. */
static int test_matmul_8bit_wraps(void) {
  size_t inner[] = {9, 200, 600};
  for (size_t i = 0; i < 3; i++) {
    if (_check_against_loop(numc_matmul, NUMC_DTYPE_INT8, 197, inner[i], 211,
                            128, false, false, false) ||
        _check_against_loop(numc_matmul, NUMC_DTYPE_UINT8, 197, inner[i], 211,
                            256, false, false, false))
      return 1;
  }
  return 0;
}

/* Every integer type at short inner sizes. 13 x 37 has full 6-row tiles, a
 * leftover row, full-width tiles and leftover columns at 128-bit vectors. */
static int test_matmul_int_short_inner(void) {
  for (int t = NUMC_DTYPE_INT8; t <= NUMC_DTYPE_UINT64; t++)
    for (size_t k = 1; k <= 17; k++)
      if (_check_against_loop(numc_matmul, (NumcDType)t, 13, k, 37, 11, false,
                              false, false))
        return 1;
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== matmul/test_matmul (unified API) ===\n\n");

  printf("Float32:\n");
  RUN_TEST(test_matmul_f32_identity);
  RUN_TEST(test_matmul_f32_known_result);
  RUN_TEST(test_matmul_f32_rect);

  printf("\nFloat64:\n");
  RUN_TEST(test_matmul_f64_identity);
  RUN_TEST(test_matmul_f64_known_result);

  printf("\nPacked vs naive cross-validation:\n");
  RUN_TEST(test_matmul_gemm_vs_naive_f32);
  RUN_TEST(test_matmul_gemm_vs_naive_f64);

  printf("\nPacked GEMM 256x256 cross-validation:\n");
  RUN_TEST(test_matmul_packed_256_f32);
  RUN_TEST(test_matmul_packed_256_f64);

  printf("\nAll integer types:\n");
  RUN_TEST(test_matmul_int_short_inner);

  printf("\nInt32:\n");
  RUN_TEST(test_matmul_i32_identity);
  RUN_TEST(test_matmul_gemm_vs_naive_i32);

  printf("\nUInt32:\n");
  RUN_TEST(test_matmul_u32_identity);

  printf("\nInt16:\n");
  RUN_TEST(test_matmul_i16_identity);
  RUN_TEST(test_matmul_gemm_vs_naive_i16);

  printf("\nUInt16:\n");
  RUN_TEST(test_matmul_u16_identity);

  printf("\nInt64:\n");
  RUN_TEST(test_matmul_i64_identity);
  RUN_TEST(test_matmul_gemm_vs_naive_i64);

  printf("\nUInt64:\n");
  RUN_TEST(test_matmul_u64_identity);

  printf("\nInt8:\n");
  RUN_TEST(test_matmul_i8_identity);
  RUN_TEST(test_matmul_gemm_vs_naive_i8);

  printf("\nUInt8:\n");
  RUN_TEST(test_matmul_u8_identity);

  printf("\nTransposed input tests:\n");
  RUN_TEST(test_matmul_f32_transposed_b);
  RUN_TEST(test_matmul_i32_transposed_a);

  printf("\nPacked GEMM coverage (larger sizes):\n");
  RUN_TEST(test_matmul_packed_128_i32);
  RUN_TEST(test_matmul_packed_67_i16);

  printf("\nEdge cases (vector-matrix):\n");
  RUN_TEST(test_matmul_f32_1xN);
  RUN_TEST(test_matmul_f32_Nx1);
  RUN_TEST(test_matmul_f64_1xN);
  RUN_TEST(test_matmul_f64_Nx1);

  printf("\nEdge cases (MR remainder):\n");
  RUN_TEST(test_matmul_f32_mr_rem);
  RUN_TEST(test_matmul_f64_mr_rem);
  RUN_TEST(test_matmul_i32_mr_rem);
  RUN_TEST(test_matmul_u32_packed);
  RUN_TEST(test_matmul_i64_mr_rem);

  printf("\nEdge cases (NR remainder):\n");
  RUN_TEST(test_matmul_f32_nr_rem);
  RUN_TEST(test_matmul_f64_nr_rem);

  printf("\nEdge cases (MR + NR remainder):\n");
  RUN_TEST(test_matmul_f32_mr_nr_rem);
  RUN_TEST(test_matmul_f64_mr_nr_rem);

  printf("\nEdge cases (MC/KC boundaries):\n");
  RUN_TEST(test_matmul_f32_exact_mc);
  RUN_TEST(test_matmul_f32_mc_rem);
  RUN_TEST(test_matmul_f32_exact_kc);
  RUN_TEST(test_matmul_f32_kc_rem);

  printf("\nEdge cases (small and prime dims):\n");
  RUN_TEST(test_matmul_f32_7x7);
  RUN_TEST(test_matmul_i32_7x7);
  RUN_TEST(test_matmul_f32_prime);
  RUN_TEST(test_matmul_f64_prime);
  RUN_TEST(test_matmul_i32_prime);
  RUN_TEST(test_matmul_i16_prime);
  RUN_TEST(test_matmul_strided_small);
  RUN_TEST(test_matmul_strided_packed);
  RUN_TEST(test_matmul_strided_naive);
  RUN_TEST(test_matmul_8bit_wraps);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
