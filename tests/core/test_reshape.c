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

/* True if `arr` is a packed int32 array with this shape and these elements. */
static bool holds(NumcArray *arr, const size_t *shape, size_t dim,
                  const int32_t *want) {
  if (numc_array_ndim(arr) != dim)
    return false;
  size_t got_shape[64], got_strides[64], stride = sizeof(int32_t);
  numc_array_shape(arr, got_shape);
  numc_array_strides(arr, got_strides);
  for (size_t d = dim; d-- > 0;) {
    if (got_shape[d] != shape[d] || got_strides[d] != stride)
      return false;
    stride *= shape[d];
  }
  return memcmp(numc_array_data(arr), want, stride) == 0;
}

/* Shape of rank `dim` holding 6 elements. */
static void ones_shape(size_t *shape, size_t dim) {
  for (size_t d = 0; d < dim; d++)
    shape[d] = 1;
  shape[0] = 2;
  shape[dim - 1] = 3;
}

static int test_array_reshape_grow_high_rank(void) {
  NumcCtx *ctx = numc_ctx_create();
  int32_t data[] = {1, 2, 3, 4, 5, 6}, other[] = {7, 8, 9, 10};
  size_t shape[64];
  ones_shape(shape, 9);
  NumcArray *arr = numc_array_create(ctx, shape, 9, NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, data);
  /* Allocated right after `arr`, so an overflow of its buffers lands here. */
  NumcArray *next =
      numc_array_create(ctx, NUMC_SHAPE(2, 2), NUMC_DTYPE_INT32, nullptr);
  numc_array_write(next, other);

  size_t ranks[] = {40, 9, 64};
  for (size_t i = 0; i < 3; i++) {
    ones_shape(shape, ranks[i]);
    ASSERT_MSG_CTX(numc_array_reshape(arr, shape, ranks[i]) == 0,
                   "reshape should succeed", ctx);
    ASSERT_MSG_CTX(holds(next, (size_t[]){2, 2}, 2, other),
                   "neighbour should be unchanged", ctx);
    ASSERT_MSG_CTX(holds(arr, shape, ranks[i], data),
                   "reshaped array should have the new layout", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_transposed(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, (int32_t[]){1, 2, 3, 4, 5, 6});
  ASSERT_MSG_CTX(numc_array_transpose(arr, (size_t[]){1, 0}) == 0,
                 "transpose should succeed", ctx);

  ASSERT_MSG_CTX(numc_array_reshape(arr, NUMC_SHAPE(2, 3)) == 0,
                 "reshape should succeed", ctx);
  ASSERT_MSG_CTX(holds(arr, (size_t[]){2, 3}, 2, (int32_t[]){1, 4, 2, 5, 3, 6}),
                 "reshape should keep the transposed order", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_strided_slice(void) {
  NumcCtx *ctx = numc_ctx_create();
  int32_t data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(3, 4), NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, data);
  NumcArray *view = NUMC_SLICE(arr, .axis = 1, .start = 1, .step = 2);

  ASSERT_MSG_CTX(numc_array_reshape(view, NUMC_SHAPE(2, 3)) == 0,
                 "reshape should succeed", ctx);
  ASSERT_MSG_CTX(
      holds(view, (size_t[]){2, 3}, 2, (int32_t[]){1, 3, 5, 7, 9, 11}),
      "reshape should keep the sliced elements in order", ctx);
  ASSERT_MSG_CTX(holds(arr, (size_t[]){3, 4}, 2, data),
                 "parent should be unchanged", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_high_rank_transposed(void) {
  NumcCtx *ctx = numc_ctx_create();
  int32_t data[24], want[24];
  for (int32_t i = 0; i < 24; i++)
    data[i] = i;
  /* The transpose reverses the axes, so element (a, b, c) of the view is
   * element (c, b, a) of the original. */
  for (int32_t a = 0, i = 0; a < 4; a++)
    for (int32_t b = 0; b < 3; b++)
      for (int32_t c = 0; c < 2; c++)
        want[i++] = c * 12 + b * 4 + a;

  size_t new_ranks[] = {1, 9, 12};
  for (size_t i = 0; i < 3; i++) {
    NumcArray *arr = numc_array_create(
        ctx, NUMC_SHAPE(2, 1, 1, 1, 3, 1, 1, 1, 4), NUMC_DTYPE_INT32, nullptr);
    numc_array_write(arr, data);
    ASSERT_MSG_CTX(
        numc_array_transpose(arr, (size_t[]){8, 7, 6, 5, 4, 3, 2, 1, 0}) == 0,
        "transpose should succeed", ctx);

    size_t shape[] = {24, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_MSG_CTX(numc_array_reshape(arr, shape, new_ranks[i]) == 0,
                   "reshape should succeed", ctx);
    ASSERT_MSG_CTX(holds(arr, shape, new_ranks[i], want),
                   "reshape should keep the transposed order", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_contiguous_keeps_data(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(3, 4), NUMC_DTYPE_INT32, nullptr);
  NumcArray *rows = NUMC_SLICE(arr, .axis = 0, .start = 1);
  void *arr_data = numc_array_data(arr), *rows_data = numc_array_data(rows);

  ASSERT_MSG_CTX(numc_array_reshape(arr, NUMC_SHAPE(2, 6)) == 0,
                 "reshape of an array should succeed", ctx);
  ASSERT_MSG_CTX(numc_array_data(arr) == arr_data, "array should keep its data",
                 ctx);
  ASSERT_MSG_CTX(numc_array_reshape(rows, NUMC_SHAPE(2, 4)) == 0,
                 "reshape of a view should succeed", ctx);
  ASSERT_MSG_CTX(numc_array_data(rows) == rows_data,
                 "contiguous view should keep its data", ctx);

  numc_ctx_free(ctx);
  return 0;
}

/* A size-1 dimension keeps the stride of the parent, which does not make the
 * elements any less packed. */
static int test_array_reshape_packed_view_keeps_data(void) {
  NumcCtx *ctx = numc_ctx_create();
  int32_t data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  NumcArray *row =
      numc_array_create(ctx, NUMC_SHAPE(1, 8), NUMC_DTYPE_INT32, nullptr);
  numc_array_write(row, data);
  NumcArray *rows =
      numc_array_create(ctx, NUMC_SHAPE(3, 4), NUMC_DTYPE_INT32, nullptr);
  numc_array_write(rows, data);

  NumcArray *parents[] = {row, rows};
  NumcArray *views[] = {
      NUMC_SLICE(row, .axis = 1, .stop = 4),
      NUMC_SLICE(rows, .axis = 0, .start = 1, .stop = 2, .step = 2)};
  int32_t first[] = {0, 4};

  for (size_t i = 0; i < 2; i++) {
    int32_t *start = numc_array_data(views[i]);
    int32_t v = first[i];
    ASSERT_MSG_CTX(numc_array_reshape(views[i], NUMC_SHAPE(2, 2)) == 0,
                   "reshape should succeed", ctx);
    ASSERT_MSG_CTX(numc_array_data(views[i]) == start,
                   "packed view should keep its data", ctx);
    ASSERT_MSG_CTX(holds(views[i], (size_t[]){2, 2}, 2,
                         (int32_t[]){v, v + 1, v + 2, v + 3}),
                   "view should hold the sliced elements", ctx);
    ((int32_t *)numc_array_data(views[i]))[3] = 100;
    ASSERT_MSG_CTX(((int32_t *)numc_array_data(parents[i]))[v + 3] == 100,
                   "write should reach the parent", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_rank_limit(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[200];
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_INT32, nullptr);

  size_t too_high[] = {65, 200};
  for (size_t i = 0; i < 2; i++) {
    ones_shape(shape, too_high[i]);
    ASSERT_MSG_CTX(numc_array_reshape(arr, shape, too_high[i]) != 0,
                   "reshape should reject the rank", ctx);
    ASSERT_MSG_CTX(numc_get_error().code == NUMC_ERR_SHAPE,
                   "reshape should set NUMC_ERR_SHAPE", ctx);
    ASSERT_MSG_CTX(numc_array_reshape_copy(arr, shape, too_high[i]) == nullptr,
                   "reshape_copy should reject the rank", ctx);
    ASSERT_MSG_CTX(numc_get_error().code == NUMC_ERR_SHAPE,
                   "reshape_copy should set NUMC_ERR_SHAPE", ctx);
  }

  ones_shape(shape, 64);
  NumcArray *copy = numc_array_reshape_copy(arr, shape, 64);
  ASSERT_MSG_CTX(copy != nullptr && numc_array_ndim(copy) == 64,
                 "reshape_copy should accept rank 64", ctx);
  ASSERT_MSG_CTX(numc_array_reshape(arr, shape, 64) == 0,
                 "reshape should accept rank 64", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_reshape_failure_changes_nothing(void) {
  NumcCtx *ctx = numc_ctx_create();
  int32_t data[] = {1, 2, 3, 4, 5, 6};
  NumcArray *arr =
      numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_INT32, nullptr);
  numc_array_write(arr, data);
  NumcArray *view = NUMC_SLICE(arr, .axis = 1, .step = 2);
  void *view_data = numc_array_data(view);
  size_t too_high[65];
  ones_shape(too_high, 65);

  ASSERT_MSG_CTX(numc_array_reshape(arr, NUMC_SHAPE(4, 2)) != 0 &&
                     numc_array_reshape(view, NUMC_SHAPE(3)) != 0,
                 "a bad size should fail", ctx);
  ASSERT_MSG_CTX(numc_array_reshape(arr, too_high, 65) != 0 &&
                     numc_array_reshape(view, too_high, 65) != 0,
                 "a bad rank should fail", ctx);

  ASSERT_MSG_CTX(holds(arr, (size_t[]){2, 3}, 2, data),
                 "array should be unchanged", ctx);
  size_t shape[2], strides[2];
  ASSERT_MSG_CTX(numc_array_ndim(view) == 2, "view rank should be unchanged",
                 ctx);
  numc_array_shape(view, shape);
  numc_array_strides(view, strides);
  ASSERT_MSG_CTX(shape[0] == 2 && shape[1] == 2,
                 "view shape should be unchanged", ctx);
  ASSERT_MSG_CTX(strides[0] == 12 && strides[1] == 8,
                 "view strides should be unchanged", ctx);
  ASSERT_MSG_CTX(numc_array_data(view) == view_data,
                 "view data should be unchanged", ctx);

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
  RUN_TEST(test_array_reshape_grow_high_rank);
  RUN_TEST(test_array_reshape_transposed);
  RUN_TEST(test_array_reshape_strided_slice);
  RUN_TEST(test_array_reshape_high_rank_transposed);
  RUN_TEST(test_array_reshape_contiguous_keeps_data);
  RUN_TEST(test_array_reshape_packed_view_keeps_data);
  RUN_TEST(test_array_reshape_rank_limit);
  RUN_TEST(test_array_reshape_failure_changes_nothing);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
