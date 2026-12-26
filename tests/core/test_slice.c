#include "../helpers.h"

static int test_array_slice_basic(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {10};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  numc_array_write(arr, data);

  NumcArray *view = NUMC_SLICE(arr, .axis = 0, .start = 2, .stop = 7);
  ASSERT_MSG(view != nullptr, "slice should not return NULL");
  ASSERT_MSG(numc_array_size(view) == 5, "slice size should be 5");

  // Verify it's a view — data pointer should be offset
  int32_t *vdata = (int32_t *)numc_array_data(view);
  ASSERT_MSG(vdata[0] == 2, "first element should be 2");
  ASSERT_MSG(vdata[4] == 6, "last element should be 6");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_slice_step(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {10};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  numc_array_write(arr, data);

  NumcArray *view =
      NUMC_SLICE(arr, .axis = 0, .start = 0, .stop = 10, .step = 2);
  ASSERT_MSG(view != nullptr, "slice with step should not return NULL");
  ASSERT_MSG(numc_array_size(view) == 5, "slice size with step 2 should be 5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_slice_full(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {5};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);

  // stop=0 means full extent
  NumcArray *view = NUMC_SLICE(arr, .axis = 0, .start = 0, .stop = 0);
  ASSERT_MSG(view != nullptr, "full slice should not return NULL");
  ASSERT_MSG(numc_array_size(view) == 5, "full slice size should be 5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_slice_2d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4, 6};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  // Slice axis 0: rows 1..3
  NumcArray *view = NUMC_SLICE(arr, .axis = 0, .start = 1, .stop = 3);
  ASSERT_MSG(view != nullptr, "2D slice should not return NULL");
  ASSERT_MSG(numc_array_size(view) == 12,
             "sliced shape should be {2, 6} = 12 elements");

  size_t out_shape[2];
  numc_array_shape(view, out_shape);
  ASSERT_MSG(out_shape[0] == 2, "sliced dim 0 should be 2");
  ASSERT_MSG(out_shape[1] == 6, "sliced dim 1 should be 6");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_slice_out_of_bounds(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {5};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);

  // axis >= ndim
  NumcArray *view = NUMC_SLICE(arr, .axis = 1, .start = 0, .stop = 3);
  ASSERT_MSG(view == nullptr, "slice with invalid axis should return NULL");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_slice_null(void) {
  NumcArray *view = NUMC_SLICE(nullptr, .axis = 0, .start = 0, .stop = 3);
  ASSERT_MSG(view == nullptr, "slice of NULL should return NULL");
  return 0;
}

static int test_array_slice_is_view(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {6};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  int32_t data[] = {10, 20, 30, 40, 50, 60};
  numc_array_write(arr, data);

  NumcArray *view = NUMC_SLICE(arr, .axis = 0, .start = 1, .stop = 4);

  // Modify original, view should reflect change
  int32_t *orig = (int32_t *)numc_array_data(arr);
  orig[2] = 999;

  int32_t *vdata = (int32_t *)numc_array_data(view);
  ASSERT_MSG(vdata[1] == 999,
             "view should reflect changes to original (shared data)");

  numc_ctx_free(ctx);
  return 0;
}

/* Writing into a column must leave the other columns alone. */
static int test_slice_write(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcSlice col = {.axis = 1, .start = 1, .stop = 2, .step = 1};
  NumcArray *view = numc_array_slice(arr, &col);
  ASSERT_MSG_CTX(view != nullptr, "slice should not return NULL", ctx);
  numc_array_write(view, (int32_t[]){7, 8, 9});

  int32_t want[] = {0, 7, 0, 0, 8, 0, 0, 9, 0};
  ASSERT_MSG_CTX(memcmp(numc_array_data(arr), want, sizeof(want)) == 0,
                 "write should only change the sliced column", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_transposed_write(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG_CTX(numc_array_transpose(arr, (size_t[]){1, 0}) == 0,
                 "transpose should succeed", ctx);
  int32_t data[] = {1, 2, 3, 4, 5, 6};
  numc_array_write(arr, data);

  NumcArray *packed = numc_array_copy(arr);
  ASSERT_MSG_CTX(memcmp(numc_array_data(packed), data, sizeof(data)) == 0,
                 "reading back should give the written order", ctx);

  numc_ctx_free(ctx);
  return 0;
}

/* Every dtype, on packed rows, columns and a packed uint8 output slice. */
static int test_slice_compare_scalar(void) {
  for (int dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    NumcCtx *ctx = numc_ctx_create();
    size_t shape[] = {3, 5};
    NumcArray *arr = numc_array_create(ctx, shape, 2, (NumcDType)dt, nullptr);
    for (size_t r = 0; r < 3; r++) {
      for (size_t c = 0; c < 5; c++) {
        NumcSlice row = {.axis = 0, .start = r, .stop = r + 1, .step = 1};
        NumcSlice col = {.axis = 1, .start = c, .stop = c + 1, .step = 1};
        NumcArray *cell = numc_array_slice(numc_array_slice(arr, &row), &col);
        ASSERT_MSG_CTX(numc_add_scalar_inplace(cell, (double)(r * 5 + c)) == 0,
                       "fill should succeed", ctx);
      }
    }

    NumcSlice rows = {.axis = 0, .start = 1, .stop = 3, .step = 1};
    NumcArray *a = numc_array_slice(arr, &rows);
    NumcArray *out =
        numc_array_create(ctx, (size_t[]){2, 5}, 2, NUMC_DTYPE_UINT8, nullptr);
    ASSERT_MSG_CTX(numc_gt_scalar(a, 8, out) == 0, "rows should work", ctx);
    uint8_t want_rows[] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    ASSERT_MSG_CTX(memcmp(numc_array_data(out), want_rows, 10) == 0, "rows > 8",
                   ctx);

    NumcSlice cols = {.axis = 1, .start = 0, .stop = 5, .step = 2};
    a = numc_array_slice(arr, &cols);
    out =
        numc_array_create(ctx, (size_t[]){3, 3}, 2, NUMC_DTYPE_UINT8, nullptr);
    uint8_t want[5][9] = {{0, 0, 0, 0, 1, 0, 0, 0, 0},
                          {0, 0, 0, 0, 0, 1, 1, 1, 1},
                          {1, 1, 1, 1, 0, 0, 0, 0, 0},
                          {0, 0, 0, 0, 1, 1, 1, 1, 1},
                          {1, 1, 1, 1, 1, 0, 0, 0, 0}};
    int (*ops[])(const NumcArray *, double,
                 NumcArray *) = {numc_eq_scalar, numc_gt_scalar, numc_lt_scalar,
                                 numc_ge_scalar, numc_le_scalar};
    for (size_t i = 0; i < 5; i++) {
      ASSERT_MSG_CTX(ops[i](a, 7, out) == 0, "columns should work", ctx);
      ASSERT_MSG_CTX(memcmp(numc_array_data(out), want[i], 9) == 0,
                     "columns compared with 7", ctx);
    }
    numc_ctx_free(ctx);
  }
  return 0;
}

/* A packed slice can start at any element, so kernels must not expect
 * aligned data. */
static int test_slice_dot_unaligned(void) {
  for (int dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    NumcCtx *ctx = numc_ctx_create();
    size_t n = 40;
    NumcArray *arr = numc_array_create(ctx, &n, 1, (NumcDType)dt, nullptr);
    ASSERT_MSG_CTX(numc_add_scalar_inplace(arr, 1) == 0, "fill", ctx);
    NumcSlice tail = {.axis = 0, .start = 1, .stop = 40, .step = 1};
    NumcArray *view = numc_array_slice(arr, &tail);
    size_t one = 1;
    NumcArray *out = numc_array_create(ctx, &one, 1, (NumcDType)dt, nullptr);
    ASSERT_MSG_CTX(numc_dot(view, view, out) == 0, "dot should succeed", ctx);
    ASSERT_MSG_CTX(numc_sub_scalar_inplace(out, 39) == 0, "subtract", ctx);
    char zero[8] = {};
    ASSERT_MSG_CTX(
        memcmp(numc_array_data(out), zero, numc_array_elem_size(out)) == 0,
        "dot of 39 ones should be 39", ctx);
    numc_ctx_free(ctx);
  }
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_slice ===\n\n");

  printf("Slice:\n");
  RUN_TEST(test_array_slice_basic);
  RUN_TEST(test_array_slice_step);
  RUN_TEST(test_array_slice_full);
  RUN_TEST(test_array_slice_2d);
  RUN_TEST(test_array_slice_out_of_bounds);
  RUN_TEST(test_array_slice_null);
  RUN_TEST(test_array_slice_is_view);
  RUN_TEST(test_slice_write);
  RUN_TEST(test_transposed_write);
  RUN_TEST(test_slice_compare_scalar);
  RUN_TEST(test_slice_dot_unaligned);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
