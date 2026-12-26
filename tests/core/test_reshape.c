#include "../helpers.h"

static int test_array_reshape_basic(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 6};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t new_shape[] = {3, 4};
  int ret = numc_array_reshape(arr, new_shape, 2);
  ASSERT_MSG(ret == 0, "reshape should succeed");
  ASSERT_MSG(numc_array_size(arr) == 12, "size should remain 12");
  ASSERT_MSG(numc_array_ndim(arr) == 2, "ndim should still be 2");

  size_t out_shape[2];
  numc_array_shape(arr, out_shape);
  ASSERT_MSG(out_shape[0] == 3 && out_shape[1] == 4, "shape should be {3, 4}");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_to_1d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3, 4};
  NumcArray *arr =
      numc_array_create(ctx, shape, 3, NUMC_DTYPE_FLOAT32, nullptr);

  size_t new_shape[] = {24};
  int ret = numc_array_reshape(arr, new_shape, 1);
  ASSERT_MSG(ret == 0, "reshape to 1D should succeed");
  ASSERT_MSG(numc_array_ndim(arr) == 1, "ndim should be 1");
  ASSERT_MSG(numc_array_size(arr) == 24, "size should be 24");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_bad_size(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3, 4};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t new_shape[] = {5, 5}; // 25 != 12
  int ret = numc_array_reshape(arr, new_shape, 2);
  ASSERT_MSG(ret == -1, "reshape with wrong size should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_null(void) {
  ASSERT_MSG(numc_array_reshape(nullptr, (size_t[]){4}, 1) == -1,
             "reshape NULL should return -1");
  return 0;
}

static int test_array_reshape_copy_basic(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 6};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  numc_array_write(arr, data);

  size_t new_shape[] = {3, 4};
  NumcArray *reshaped = numc_array_reshape_copy(arr, new_shape, 2);
  ASSERT_MSG(reshaped != nullptr, "reshape_copy should not return NULL");
  ASSERT_MSG(numc_array_size(reshaped) == 12, "copy size should be 12");

  // Original should be unchanged
  size_t orig_shape[2];
  numc_array_shape(arr, orig_shape);
  ASSERT_MSG(orig_shape[0] == 2 && orig_shape[1] == 6,
             "original shape should be unchanged");

  // Data should be preserved
  int32_t *rdata = (int32_t *)numc_array_data(reshaped);
  ASSERT_MSG(rdata[0] == 1 && rdata[11] == 12,
             "data should be preserved in copy");

  numc_ctx_free(ctx);
  return 0;
}

/* Views must be read through their strides, not in memory order. */
static int test_array_reshape_copy_transposed(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, (int32_t[]){1, 2, 3, 4, 5, 6});
  ASSERT_MSG_CTX(numc_array_transpose(arr, (size_t[]){1, 0}) == 0,
                 "transpose should succeed", ctx);

  NumcArray *flat = numc_array_reshape_copy(arr, (size_t[]){6}, 1);
  ASSERT_MSG_CTX(flat != nullptr, "reshape_copy should not return NULL", ctx);
  int32_t want[] = {1, 4, 2, 5, 3, 6};
  ASSERT_MSG_CTX(memcmp(numc_array_data(flat), want, sizeof(want)) == 0,
                 "copy should follow the transposed order", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_copy_slice(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, (int32_t[]){1, 2, 3, 4, 5, 6});
  NumcSlice last = {.axis = 1, .start = 2, .stop = 3, .step = 1};
  NumcArray *col = numc_array_slice(arr, &last);

  NumcArray *flat = numc_array_reshape_copy(col, (size_t[]){2}, 1);
  ASSERT_MSG_CTX(flat != nullptr, "reshape_copy should not return NULL", ctx);
  int32_t want[] = {3, 6};
  ASSERT_MSG_CTX(memcmp(numc_array_data(flat), want, sizeof(want)) == 0,
                 "copy should hold the sliced column", ctx);

  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_reshape ===\n\n");

  printf("Reshape:\n");
  RUN_TEST(test_array_reshape_basic);
  RUN_TEST(test_array_reshape_to_1d);
  RUN_TEST(test_array_reshape_bad_size);
  RUN_TEST(test_array_reshape_null);
  RUN_TEST(test_array_reshape_copy_basic);
  RUN_TEST(test_array_reshape_copy_transposed);
  RUN_TEST(test_array_reshape_copy_slice);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
