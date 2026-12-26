#include "../helpers.h"
#include <math.h>

/* -- numc_eq ----------------------------------------------------------- */

static int test_eq_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 2, 3, 4};
  int32_t db[] = {1, 5, 3, 0};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_eq(a, b, out);
  ASSERT_MSG(err == 0, "eq int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1 == 1 -> 1");
  ASSERT_MSG(r[1] == 0, "2 == 5 -> 0");
  ASSERT_MSG(r[2] == 1, "3 == 3 -> 1");
  ASSERT_MSG(r[3] == 0, "4 == 0 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

static int test_eq_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {1.0f, 2.5f, 3.0f, 4.0f};
  float db[] = {1.0f, 2.5f, 0.0f, 5.0f};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_eq(a, b, out);
  ASSERT_MSG(err == 0, "eq float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1.0 == 1.0 -> 1");
  ASSERT_MSG(r[1] == 1, "2.5 == 2.5 -> 1");
  ASSERT_MSG(r[2] == 0, "3.0 == 0.0 -> 0");
  ASSERT_MSG(r[3] == 0, "4.0 == 5.0 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

static int test_eq_scalar_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 2, 3, 2};
  numc_array_write(a, da);

  int err = numc_eq_scalar(a, 2.0, out);
  ASSERT_MSG(err == 0, "eq_scalar int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 0, "1 == 2 -> 0");
  ASSERT_MSG(r[1] == 1, "2 == 2 -> 1");
  ASSERT_MSG(r[2] == 0, "3 == 2 -> 0");
  ASSERT_MSG(r[3] == 1, "2 == 2 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- numc_gt ----------------------------------------------------------- */

static int test_gt_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {5, 2, 3, 4};
  int32_t db[] = {1, 2, 7, 0};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_gt(a, b, out);
  ASSERT_MSG(err == 0, "gt int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "5 > 1 -> 1");
  ASSERT_MSG(r[1] == 0, "2 > 2 -> 0");
  ASSERT_MSG(r[2] == 0, "3 > 7 -> 0");
  ASSERT_MSG(r[3] == 1, "4 > 0 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

static int test_gt_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {3.0f, 1.0f, 2.5f, 2.5f};
  float db[] = {1.0f, 5.0f, 2.5f, 2.0f};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_gt(a, b, out);
  ASSERT_MSG(err == 0, "gt float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "3.0 > 1.0 -> 1");
  ASSERT_MSG(r[1] == 0, "1.0 > 5.0 -> 0");
  ASSERT_MSG(r[2] == 0, "2.5 > 2.5 -> 0");
  ASSERT_MSG(r[3] == 1, "2.5 > 2.0 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

static int test_gt_scalar_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {1.0f, 3.0f, 2.0f, 5.0f};
  numc_array_write(a, da);

  int err = numc_gt_scalar(a, 2.0, out);
  ASSERT_MSG(err == 0, "gt_scalar float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 0, "1.0 > 2.0 -> 0");
  ASSERT_MSG(r[1] == 1, "3.0 > 2.0 -> 1");
  ASSERT_MSG(r[2] == 0, "2.0 > 2.0 -> 0");
  ASSERT_MSG(r[3] == 1, "5.0 > 2.0 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- numc_lt ----------------------------------------------------------- */

static int test_lt_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 2, 7, 0};
  int32_t db[] = {5, 2, 3, 4};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_lt(a, b, out);
  ASSERT_MSG(err == 0, "lt int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1 < 5 -> 1");
  ASSERT_MSG(r[1] == 0, "2 < 2 -> 0");
  ASSERT_MSG(r[2] == 0, "7 < 3 -> 0");
  ASSERT_MSG(r[3] == 1, "0 < 4 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

static int test_lt_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {1.0f, 5.0f, 2.5f, 2.0f};
  float db[] = {3.0f, 1.0f, 2.5f, 2.5f};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_lt(a, b, out);
  ASSERT_MSG(err == 0, "lt float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1.0 < 3.0 -> 1");
  ASSERT_MSG(r[1] == 0, "5.0 < 1.0 -> 0");
  ASSERT_MSG(r[2] == 0, "2.5 < 2.5 -> 0");
  ASSERT_MSG(r[3] == 1, "2.0 < 2.5 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

static int test_lt_scalar_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 3, 2, 5};
  numc_array_write(a, da);

  int err = numc_lt_scalar(a, 3.0, out);
  ASSERT_MSG(err == 0, "lt_scalar int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1 < 3 -> 1");
  ASSERT_MSG(r[1] == 0, "3 < 3 -> 0");
  ASSERT_MSG(r[2] == 1, "2 < 3 -> 1");
  ASSERT_MSG(r[3] == 0, "5 < 3 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

/* -- numc_ge ----------------------------------------------------------- */

static int test_ge_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {5, 2, 3, 0};
  int32_t db[] = {1, 2, 7, 4};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_ge(a, b, out);
  ASSERT_MSG(err == 0, "ge int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "5 >= 1 -> 1");
  ASSERT_MSG(r[1] == 1, "2 >= 2 -> 1");
  ASSERT_MSG(r[2] == 0, "3 >= 7 -> 0");
  ASSERT_MSG(r[3] == 0, "0 >= 4 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

static int test_ge_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {3.0f, 1.0f, 2.5f, 2.5f};
  float db[] = {1.0f, 5.0f, 2.5f, 3.0f};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_ge(a, b, out);
  ASSERT_MSG(err == 0, "ge float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "3.0 >= 1.0 -> 1");
  ASSERT_MSG(r[1] == 0, "1.0 >= 5.0 -> 0");
  ASSERT_MSG(r[2] == 1, "2.5 >= 2.5 -> 1");
  ASSERT_MSG(r[3] == 0, "2.5 >= 3.0 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

static int test_ge_scalar_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {1.0f, 3.0f, 2.0f, 5.0f};
  numc_array_write(a, da);

  int err = numc_ge_scalar(a, 3.0, out);
  ASSERT_MSG(err == 0, "ge_scalar float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 0, "1.0 >= 3.0 -> 0");
  ASSERT_MSG(r[1] == 1, "3.0 >= 3.0 -> 1");
  ASSERT_MSG(r[2] == 0, "2.0 >= 3.0 -> 0");
  ASSERT_MSG(r[3] == 1, "5.0 >= 3.0 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- numc_le ----------------------------------------------------------- */

static int test_le_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 2, 7, 4};
  int32_t db[] = {5, 2, 3, 0};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_le(a, b, out);
  ASSERT_MSG(err == 0, "le int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1 <= 5 -> 1");
  ASSERT_MSG(r[1] == 1, "2 <= 2 -> 1");
  ASSERT_MSG(r[2] == 0, "7 <= 3 -> 0");
  ASSERT_MSG(r[3] == 0, "4 <= 0 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

static int test_le_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  float da[] = {1.0f, 5.0f, 2.5f, 3.0f};
  float db[] = {3.0f, 1.0f, 2.5f, 2.5f};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_le(a, b, out);
  ASSERT_MSG(err == 0, "le float32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1.0 <= 3.0 -> 1");
  ASSERT_MSG(r[1] == 0, "5.0 <= 1.0 -> 0");
  ASSERT_MSG(r[2] == 1, "2.5 <= 2.5 -> 1");
  ASSERT_MSG(r[3] == 0, "3.0 <= 2.5 -> 0");

  numc_ctx_free(ctx);
  return 0;
}

static int test_le_scalar_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 3, 5, 2};
  numc_array_write(a, da);

  int err = numc_le_scalar(a, 3.0, out);
  ASSERT_MSG(err == 0, "le_scalar int32 should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1, "1 <= 3 -> 1");
  ASSERT_MSG(r[1] == 1, "3 <= 3 -> 1");
  ASSERT_MSG(r[2] == 0, "5 <= 3 -> 0");
  ASSERT_MSG(r[3] == 1, "2 <= 3 -> 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- 2D test ----------------------------------------------------------- */

static int test_comparison_2d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 2, NUMC_DTYPE_UINT8, nullptr);

  int32_t da[] = {1, 2, 3, 4, 5, 6};
  int32_t db[] = {1, 3, 2, 4, 6, 5};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_eq(a, b, out);
  ASSERT_MSG(err == 0, "2D eq should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 1 && r[1] == 0 && r[2] == 0, "2D eq row 0");
  ASSERT_MSG(r[3] == 1 && r[4] == 0 && r[5] == 0, "2D eq row 1");

  numc_ctx_free(ctx);
  return 0;
}

/* -- Strided (transposed) test ----------------------------------------- */

static int test_comparison_strided(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  int32_t da[] = {1, 2, 3, 4, 5, 6};
  int32_t db[] = {1, 5, 3, 4, 2, 6};
  numc_array_write(a, da);
  numc_array_write(b, db);

  size_t axes[] = {1, 0};
  ASSERT_MSG(numc_array_transpose(a, axes) == 0, "transpose should succeed");
  ASSERT_MSG(numc_array_transpose(b, axes) == 0, "transpose should succeed");

  // Transposed shapes: {3, 2}
  // a^T: [[1,4],[2,5],[3,6]], b^T: [[1,4],[5,2],[3,6]]
  size_t out_shape[] = {3, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_UINT8, nullptr);

  int err = numc_gt(a, b, out);
  ASSERT_MSG(err == 0, "strided gt should succeed");

  uint8_t *r = (uint8_t *)numc_array_data(out);
  // [1>1, 4>4, 2>5, 5>2, 3>3, 6>6] = [0, 0, 0, 1, 0, 0]
  ASSERT_MSG(r[0] == 0 && r[1] == 0, "strided gt row 0");
  ASSERT_MSG(r[2] == 0 && r[3] == 1, "strided gt row 1");
  ASSERT_MSG(r[4] == 0 && r[5] == 0, "strided gt row 2");

  numc_ctx_free(ctx);
  return 0;
}

/* -- Error cases ------------------------------------------------------- */

static int test_comparison_null(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  ASSERT_MSG(numc_eq(nullptr, a, out) != 0, "eq with NULL a should fail");
  ASSERT_MSG(numc_eq(a, nullptr, out) != 0, "eq with NULL b should fail");
  ASSERT_MSG(numc_eq(a, a, nullptr) != 0, "eq with NULL out should fail");
  ASSERT_MSG(numc_gt(nullptr, a, out) != 0, "gt with NULL should fail");
  ASSERT_MSG(numc_lt(nullptr, a, out) != 0, "lt with NULL should fail");
  ASSERT_MSG(numc_ge(nullptr, a, out) != 0, "ge with NULL should fail");
  ASSERT_MSG(numc_le(nullptr, a, out) != 0, "le with NULL should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_comparison_type_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  ASSERT_MSG(numc_eq(a, b, out) != 0, "eq with dtype mismatch should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_comparison_shape_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape_a[] = {4};
  size_t shape_b[] = {5};
  NumcArray *a = numc_array_create(ctx, shape_a, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape_b, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out =
      numc_array_create(ctx, shape_a, 1, NUMC_DTYPE_UINT8, nullptr);

  ASSERT_MSG(numc_eq(a, b, out) != 0, "eq with shape mismatch should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_comparison_scalar_null(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);

  ASSERT_MSG(numc_eq_scalar(nullptr, 1.0, out) != 0,
             "eq_scalar with NULL a should fail");
  ASSERT_MSG(numc_eq_scalar(a, 1.0, nullptr) != 0,
             "eq_scalar with NULL out should fail");
  ASSERT_MSG(numc_gt_scalar(nullptr, 1.0, out) != 0,
             "gt_scalar with NULL should fail");
  ASSERT_MSG(numc_lt_scalar(nullptr, 1.0, out) != 0,
             "lt_scalar with NULL should fail");
  ASSERT_MSG(numc_ge_scalar(nullptr, 1.0, out) != 0,
             "ge_scalar with NULL should fail");
  ASSERT_MSG(numc_le_scalar(nullptr, 1.0, out) != 0,
             "le_scalar with NULL should fail");

  numc_ctx_free(ctx);
  return 0;
}

/* -- Output type validation -------------------------------------------- */

static int test_comparison_wrong_output_type(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out_bad =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);

  ASSERT_MSG(numc_eq(a, b, out_bad) != 0,
             "eq with non-uint8 output should fail");

  numc_ctx_free(ctx);
  return 0;
}

/* -- Integer arrays against any double --------------------------------- */

/* Longer than one vector, with a tail, for every element size. */
#define CMP_N 331

static const struct {
  NumcDType dtype;
  int bits;
  bool is_signed;
} int_types[] = {
    {NUMC_DTYPE_INT8, 8, true},     {NUMC_DTYPE_INT16, 16, true},
    {NUMC_DTYPE_INT32, 32, true},   {NUMC_DTYPE_INT64, 64, true},
    {NUMC_DTYPE_UINT8, 8, false},   {NUMC_DTYPE_UINT16, 16, false},
    {NUMC_DTYPE_UINT32, 32, false}, {NUMC_DTYPE_UINT64, 64, false},
};

static int (*const scalar_ops[])(const NumcArray *, double, NumcArray *) = {
    numc_eq_scalar, numc_gt_scalar, numc_lt_scalar,
    numc_ge_scalar, numc_le_scalar,
};

/* -1, 0 or 1 as the integer is below, equal to or above s, which is not NaN.
 * The integer is never converted to floating point. */
static int order_signed(int64_t x, double s) {
  if (s >= 0x1p63)
    return -1;
  if (s < -0x1p63)
    return 1;
  int64_t f = (int64_t)floor(s);
  if (x != f)
    return x < f ? -1 : 1;
  return s > floor(s) ? -1 : 0;
}

static int order_unsigned(uint64_t x, double s) {
  if (s >= 0x1p64)
    return -1;
  if (s < 0)
    return 1;
  uint64_t f = (uint64_t)floor(s);
  if (x != f)
    return x < f ? -1 : 1;
  return s > floor(s) ? -1 : 0;
}

static uint8_t expected_cmp(int op, uint64_t x, bool is_signed, double s) {
  if (isnan(s))
    return 0;
  int o = is_signed ? order_signed((int64_t)x, s) : order_unsigned(x, s);
  const bool res[] = {o == 0, o > 0, o < 0, o >= 0, o <= 0};
  return res[op];
}

static void store_int(void *data, size_t i, int bits, uint64_t v) {
  if (bits == 8)
    ((uint8_t *)data)[i] = (uint8_t)v;
  else if (bits == 16)
    ((uint16_t *)data)[i] = (uint16_t)v;
  else if (bits == 32)
    ((uint32_t *)data)[i] = (uint32_t)v;
  else
    ((uint64_t *)data)[i] = v;
}

/* Layout 0: both contiguous. 1: strided input view. 2: output view. */
static int check_int_scalar_compare(int layout) {
  for (size_t t = 0; t < sizeof(int_types) / sizeof(int_types[0]); t++) {
    int bits = int_types[t].bits;
    bool is_signed = int_types[t].is_signed;
    uint64_t max = UINT64_MAX >> (64 - bits + (is_signed ? 1 : 0));
    uint64_t min = is_signed ? ~max : 0;
    /* Values are two's complement, sign-extended to 64 bits. The 64-bit types
     * also get neighbours of 2^53, which double cannot tell apart. */
    uint64_t big = bits == 64 ? UINT64_C(1) << 53 : 100;
    const uint64_t values[] = {
        min,     min + 1, max,
        max - 1, 0,       1,
        2,       100,     is_signed ? (uint64_t)-1 : max / 2,
        big,     big + 1, is_signed ? 0 - (big + 1) : big + 2,
    };
    size_t n_values = sizeof(values) / sizeof(values[0]);

    double end = ldexp(1.0, is_signed ? bits - 1 : bits);
    double low = is_signed ? -end : 0.0;
    const double scalars[] = {
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        -1.5,
        100.0,
        100.25,
        -100.25,
        0x1p53,
        0x1p53 + 2,
        -0x1p53,
        low,
        low - 1,
        low - 0.5,
        low + 0.5,
        low + 1,
        nextafter(low, -INFINITY),
        end,
        end - 1,
        end - 0.5,
        end + 1,
        nextafter(end, 0),
        nextafter(end, INFINITY),
        1e300,
        -1e300,
        INFINITY,
        -INFINITY,
        NAN,
    };

    NumcCtx *ctx = numc_ctx_create();
    size_t shape[] = {CMP_N};
    size_t wide[] = {2 * CMP_N};
    NumcArray *a = numc_array_create(ctx, layout == 1 ? wide : shape, 1,
                                     int_types[t].dtype, nullptr);
    NumcArray *out = numc_array_create(ctx, layout == 2 ? wide : shape, 1,
                                       NUMC_DTYPE_UINT8, nullptr);
    /* A view takes the odd elements of its base. */
    size_t step = layout == 1 ? 2 : 1;
    for (size_t i = 0; i < numc_array_size(a); i++) {
      size_t j = layout == 1 ? i / 2 : i;
      uint64_t v = values[j % n_values];
      store_int(numc_array_data(a), i, bits, i % step == step - 1 ? v : ~v);
    }
    uint8_t *raw = (uint8_t *)numc_array_data(out);
    NumcArray *in = a, *res = out;
    if (layout == 1)
      in = NUMC_SLICE(a, .axis = 0, .start = 1, .step = 2);
    if (layout == 2)
      res = NUMC_SLICE(out, .axis = 0, .start = 1, .step = 2);

    for (size_t k = 0; k < sizeof(scalars) / sizeof(scalars[0]); k++) {
      for (int op = 0; op < 5; op++) {
        memset(raw, 0x77, numc_array_capacity(out));
        ASSERT_MSG_CTX(scalar_ops[op](in, scalars[k], res) == 0,
                       "scalar comparison should succeed", ctx);
        for (size_t i = 0; i < CMP_N; i++) {
          uint8_t want =
              expected_cmp(op, values[i % n_values], is_signed, scalars[k]);
          uint8_t got = raw[layout == 2 ? 2 * i + 1 : i];
          if (got != want || (layout == 2 && raw[2 * i] != 0x77)) {
            fprintf(stderr, "dtype %d op %d scalar %a element %zu: got %d\n",
                    (int)int_types[t].dtype, op, scalars[k], i, got);
            ASSERT_MSG_CTX(false, "integer scalar comparison is wrong", ctx);
          }
        }
      }
    }
    numc_ctx_free(ctx);
  }
  return 0;
}

static int test_int_scalar_compare_contiguous(void) {
  return check_int_scalar_compare(0);
}

static int test_int_scalar_compare_input_view(void) {
  return check_int_scalar_compare(1);
}

static int test_int_scalar_compare_output_view(void) {
  return check_int_scalar_compare(2);
}

/* -- Result positions of the contiguous 32-bit kernels ----------------- */

static int test_contiguous_32bit_result_order(void) {
  int (*const ops[])(const NumcArray *, const NumcArray *, NumcArray *) = {
      numc_eq, numc_gt, numc_lt, numc_ge, numc_le};
  const NumcDType dtypes[] = {NUMC_DTYPE_INT32, NUMC_DTYPE_UINT32,
                              NUMC_DTYPE_FLOAT32};

  for (int t = 0; t < 3; t++) {
    NumcCtx *ctx = numc_ctx_create();
    size_t shape[] = {CMP_N};
    NumcArray *a = numc_array_create(ctx, shape, 1, dtypes[t], nullptr);
    NumcArray *b = numc_array_create(ctx, shape, 1, dtypes[t], nullptr);
    NumcArray *out =
        numc_array_create(ctx, shape, 1, NUMC_DTYPE_UINT8, nullptr);
    for (int i = 0; i < CMP_N; i++) {
      int x = i % 7 - 3, y = i % 5 - 2;
      if (dtypes[t] == NUMC_DTYPE_FLOAT32) {
        ((float *)numc_array_data(a))[i] = (float)x;
        ((float *)numc_array_data(b))[i] = (float)y;
      } else {
        /* The offset puts every uint32 value above INT32_MAX. */
        uint32_t off = dtypes[t] == NUMC_DTYPE_UINT32 ? 0x80000003u : 0;
        ((uint32_t *)numc_array_data(a))[i] = off + (uint32_t)x;
        ((uint32_t *)numc_array_data(b))[i] = off + (uint32_t)y;
      }
    }

    /* The float32 array is also compared with the scalar 0. */
    int n_forms = dtypes[t] == NUMC_DTYPE_FLOAT32 ? 2 : 1;
    for (int form = 0; form < n_forms; form++) {
      for (int op = 0; op < 5; op++) {
        int err = form ? scalar_ops[op](a, 0.0, out) : ops[op](a, b, out);
        ASSERT_MSG_CTX(err == 0, "comparison should succeed", ctx);
        for (int i = 0; i < CMP_N; i++) {
          int x = i % 7 - 3, y = form ? 0 : i % 5 - 2;
          const bool want[] = {x == y, x > y, x < y, x >= y, x <= y};
          ASSERT_MSG_CTX(((uint8_t *)numc_array_data(out))[i] == want[op],
                         "result is at the wrong position", ctx);
        }
      }
    }
    numc_ctx_free(ctx);
  }
  return 0;
}

/* -- main -------------------------------------------------------------- */

int main(void) {
  int passes = 0, fails = 0;
  printf("=== elemwise/test_comparison ===\n\n");

  printf("numc_eq:\n");
  RUN_TEST(test_eq_int32);
  RUN_TEST(test_eq_float32);
  RUN_TEST(test_eq_scalar_int32);

  printf("\nnumc_gt:\n");
  RUN_TEST(test_gt_int32);
  RUN_TEST(test_gt_float32);
  RUN_TEST(test_gt_scalar_float32);

  printf("\nnumc_lt:\n");
  RUN_TEST(test_lt_int32);
  RUN_TEST(test_lt_float32);
  RUN_TEST(test_lt_scalar_int32);

  printf("\nnumc_ge:\n");
  RUN_TEST(test_ge_int32);
  RUN_TEST(test_ge_float32);
  RUN_TEST(test_ge_scalar_float32);

  printf("\nnumc_le:\n");
  RUN_TEST(test_le_int32);
  RUN_TEST(test_le_float32);
  RUN_TEST(test_le_scalar_int32);

  printf("\nMulti-dimensional:\n");
  RUN_TEST(test_comparison_2d);
  RUN_TEST(test_comparison_strided);

  printf("\nInteger arrays against any double:\n");
  RUN_TEST(test_int_scalar_compare_contiguous);
  RUN_TEST(test_int_scalar_compare_input_view);
  RUN_TEST(test_int_scalar_compare_output_view);
  RUN_TEST(test_contiguous_32bit_result_order);

  printf("\nError cases:\n");
  RUN_TEST(test_comparison_null);
  RUN_TEST(test_comparison_type_mismatch);
  RUN_TEST(test_comparison_shape_mismatch);
  RUN_TEST(test_comparison_scalar_null);
  RUN_TEST(test_comparison_wrong_output_type);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
