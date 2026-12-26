#include "../helpers.h"

static int test_array_create_basic(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3, 4};
  NumcArray *arr =
      numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  ASSERT_MSG(arr != nullptr, "array should not be NULL");
  ASSERT_MSG(numc_array_size(arr) == 12, "size should be 12");
  ASSERT_MSG(numc_array_ndim(arr) == 2, "ndim should be 2");
  ASSERT_MSG(numc_array_elem_size(arr) == sizeof(float),
             "elem_size should be 4");
  ASSERT_MSG(numc_array_dtype(arr) == NUMC_DTYPE_FLOAT32,
             "dtype should be FLOAT32");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_1d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {10};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG(arr != nullptr, "array should not be NULL");
  ASSERT_MSG(numc_array_size(arr) == 10, "size should be 10");
  ASSERT_MSG(numc_array_ndim(arr) == 1, "ndim should be 1");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_high_dim(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2, 2, 2, 2, 2, 2, 2};
  NumcArray *arr =
      numc_array_create(ctx, shape, 8, NUMC_DTYPE_FLOAT64, nullptr);
  ASSERT_MSG(arr != nullptr, "8-dim array should not be NULL");
  ASSERT_MSG(numc_array_size(arr) == 256, "size should be 256");
  ASSERT_MSG(numc_array_ndim(arr) == 8, "ndim should be 8");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_null_ctx(void) {
  size_t shape[] = {3};
  NumcArray *arr =
      numc_array_create(nullptr, shape, 1, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG(arr == nullptr, "should return NULL with NULL ctx");
  return 0;
}

static int test_array_create_null_shape(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr =
      numc_array_create(ctx, nullptr, 1, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG(arr == nullptr, "should return NULL with NULL shape");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_zero_dim(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr =
      numc_array_create(ctx, nullptr, 0, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG(arr != nullptr, "should allow creating 0D scalar");
  ASSERT_MSG(numc_array_size(arr) == 1, "0D scalar should have size 1");
  ASSERT_MSG(numc_array_ndim(arr) == 0, "0D scalar should have dim 0");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_all_dtypes(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcDType dtypes[] = {
      NUMC_DTYPE_INT8,    NUMC_DTYPE_INT16,  NUMC_DTYPE_INT32,
      NUMC_DTYPE_INT64,   NUMC_DTYPE_UINT8,  NUMC_DTYPE_UINT16,
      NUMC_DTYPE_UINT32,  NUMC_DTYPE_UINT64, NUMC_DTYPE_FLOAT32,
      NUMC_DTYPE_FLOAT64,
  };
  for (int i = 0; i < 10; i++) {
    NumcArray *arr = numc_array_create(ctx, shape, 1, dtypes[i], nullptr);
    ASSERT_MSG(arr != nullptr, "should create array for all dtypes");
    ASSERT_MSG(numc_array_dtype(arr) == dtypes[i], "dtype should match");
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_shape_macro(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t n = 2;
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(n, 3, 4), NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG(arr != nullptr, "array should not be NULL");
  ASSERT_MSG(numc_array_ndim(arr) == 3, "rank should be counted");
  ASSERT_MSG(numc_array_size(arr) == 24, "size should be 24");
  ASSERT_MSG(numc_array_reshape(arr, NUMC_SHAPE(6, 4)) == 0,
             "reshape should accept NUMC_SHAPE");
  ASSERT_MSG(numc_array_ndim(arr) == 2, "rank should be 2 after reshape");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_overflow(void) {
  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG(numc_array_create(ctx, NUMC_SHAPE(SIZE_MAX / 2, 3),
                               NUMC_DTYPE_INT8, nullptr) == nullptr,
             "element count overflow should be rejected");
  ASSERT_MSG(numc_array_create(ctx, NUMC_SHAPE(SIZE_MAX / 2),
                               NUMC_DTYPE_FLOAT64, nullptr) == nullptr,
             "byte size overflow should be rejected");
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_FLOAT32, nullptr);
  ASSERT_MSG(numc_array_reshape(arr, NUMC_SHAPE(SIZE_MAX, 2)) != 0,
             "reshape overflow should be rejected");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_create_rank_limit(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[200];
  for (size_t d = 0; d < 200; d++)
    shape[d] = 1;

  size_t too_high[] = {65, 200};
  for (size_t i = 0; i < 2; i++) {
    ASSERT_MSG_CTX(numc_array_create(ctx, shape, too_high[i], NUMC_DTYPE_INT32,
                                     nullptr) == nullptr,
                   "create should reject the rank", ctx);
    ASSERT_MSG_CTX(numc_get_error().code == NUMC_ERR_SHAPE,
                   "create should set NUMC_ERR_SHAPE", ctx);
    ASSERT_MSG_CTX(
        numc_array_rand(ctx, shape, too_high[i], NUMC_DTYPE_FLOAT32) == nullptr,
        "rand should reject the rank", ctx);
    ASSERT_MSG_CTX(numc_get_error().code == NUMC_ERR_SHAPE,
                   "rand should set NUMC_ERR_SHAPE", ctx);
  }

  NumcArray *arr = numc_array_create(ctx, shape, 64, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG_CTX(arr != nullptr && numc_array_ndim(arr) == 64,
                 "create should accept rank 64", ctx);
  arr = numc_array_rand(ctx, shape, 64, NUMC_DTYPE_FLOAT32);
  ASSERT_MSG_CTX(arr != nullptr && numc_array_ndim(arr) == 64,
                 "rand should accept rank 64", ctx);

  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_create ===\n\n");

  printf("Array creation:\n");
  RUN_TEST(test_array_create_basic);
  RUN_TEST(test_array_create_1d);
  RUN_TEST(test_array_create_high_dim);
  RUN_TEST(test_array_create_null_ctx);
  RUN_TEST(test_array_create_null_shape);
  RUN_TEST(test_array_create_zero_dim);
  RUN_TEST(test_array_create_all_dtypes);
  RUN_TEST(test_array_create_shape_macro);
  RUN_TEST(test_array_create_overflow);
  RUN_TEST(test_array_create_rank_limit);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
