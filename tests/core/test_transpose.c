#include "../helpers.h"

static int test_array_transpose_2d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {1, 2, 3, 4, 5, 6};
  numc_array_write(arr, data);

  size_t axes[] = {1, 0};
  int ret = numc_array_transpose(arr, axes);
  ASSERT_MSG(ret == 0, "transpose should succeed");

  size_t out_shape[2];
  numc_array_shape(arr, out_shape);
  ASSERT_MSG(out_shape[0] == 3 && out_shape[1] == 2,
             "transposed shape should be {3, 2}");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_transpose_3d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3, 4};
  NumcArray *arr = numc_array_create(ctx, shape, 3, NUMC_DTYPE_INT32, nullptr);

  size_t axes[] = {2, 0, 1}; // (2,3,4) -> (4,2,3)
  int ret = numc_array_transpose(arr, axes);
  ASSERT_MSG(ret == 0, "3D transpose should succeed");

  size_t out_shape[3];
  numc_array_shape(arr, out_shape);
  ASSERT_MSG(out_shape[0] == 4 && out_shape[1] == 2 && out_shape[2] == 3,
             "transposed shape should be {4, 2, 3}");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_transpose_invalid_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t axes[] = {0, 5}; // 5 is out of bounds
  int ret = numc_array_transpose(arr, axes);
  ASSERT_MSG(ret == -1, "transpose with invalid axis should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_transpose_duplicate_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t axes[] = {0, 0}; // duplicate
  int ret = numc_array_transpose(arr, axes);
  ASSERT_MSG(ret == -1, "transpose with duplicate axis should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_transpose_copy_basic(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {1, 2, 3, 4, 5, 6};
  numc_array_write(arr, data);

  size_t axes[] = {1, 0};
  NumcArray *copy = numc_array_transpose_copy(arr, axes);
  ASSERT_MSG(copy != nullptr, "transpose_copy should not return NULL");

  // Original should be unchanged
  size_t orig_shape[2];
  numc_array_shape(arr, orig_shape);
  ASSERT_MSG(orig_shape[0] == 2 && orig_shape[1] == 3,
             "original shape should be unchanged");

  // Copy should be transposed
  size_t copy_shape[2];
  numc_array_shape(copy, copy_shape);
  ASSERT_MSG(copy_shape[0] == 3 && copy_shape[1] == 2,
             "copy shape should be transposed");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_transpose_copy_null(void) {
  NumcArray *copy = numc_array_transpose_copy(nullptr, (size_t[]){1, 0});
  ASSERT_MSG(copy == nullptr, "transpose_copy of NULL should return NULL");
  return 0;
}

/* Views must be read through their strides, not in memory order. */
static int test_array_transpose_copy_transposed(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {1, 2, 3, 4, 5, 6};
  numc_array_write(arr, data);
  size_t axes[] = {1, 0};
  ASSERT_MSG_CTX(numc_array_transpose(arr, axes) == 0,
                 "transpose should succeed", ctx);

  /* Transposing twice gives the original array back. */
  NumcArray *back = numc_array_transpose_copy(arr, axes);
  ASSERT_MSG_CTX(back != nullptr, "transpose_copy should not return NULL", ctx);
  NumcArray *packed = numc_array_copy(back);
  ASSERT_MSG_CTX(memcmp(numc_array_data(packed), data, sizeof(data)) == 0,
                 "two transposes should restore the values", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_transpose_copy_slice(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, (int32_t[]){1, 2, 3, 4, 5, 6});
  NumcSlice tail = {.axis = 1, .start = 1, .stop = 3, .step = 1};
  NumcArray *view = numc_array_slice(arr, &tail);

  NumcArray *copy = numc_array_transpose_copy(view, (size_t[]){1, 0});
  ASSERT_MSG_CTX(copy != nullptr, "transpose_copy should not return NULL", ctx);
  NumcArray *packed = numc_array_copy(copy);
  int32_t want[] = {2, 5, 3, 6};
  ASSERT_MSG_CTX(memcmp(numc_array_data(packed), want, sizeof(want)) == 0,
                 "copy should hold the transposed slice", ctx);

  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_transpose ===\n\n");

  printf("Transpose:\n");
  RUN_TEST(test_array_transpose_2d);
  RUN_TEST(test_array_transpose_3d);
  RUN_TEST(test_array_transpose_invalid_axis);
  RUN_TEST(test_array_transpose_duplicate_axis);
  RUN_TEST(test_array_transpose_copy_basic);
  RUN_TEST(test_array_transpose_copy_null);
  RUN_TEST(test_array_transpose_copy_transposed);
  RUN_TEST(test_array_transpose_copy_slice);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
