#include "../helpers.h"
#include "numc/array.h"
#include "numc/dtype.h"

static int test_array_concat_err_null(void) {
  int err = numc_array_concat(nullptr, 0, 0, nullptr);
  ASSERT_MSG(err == -1, "concat should fail");
  return 0;
}

static int test_array_concat_err_dim_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  size_t dim = 2;
  NumcArray *a = numc_array_create(ctx, shape, dim, NUMC_DTYPE_INT32, nullptr);

  size_t shape2[] = {2, 2, 3};
  size_t dim2 = 3;
  NumcArray *b =
      numc_array_create(ctx, shape2, dim2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};

  int ret = numc_array_concat(arr, 2, 0, a);
  ASSERT_MSG(ret == -1, "dim mismatch should fail");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_err_shape_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  size_t dim = 2;
  NumcArray *a = numc_array_create(ctx, shape, dim, NUMC_DTYPE_INT32, nullptr);

  size_t shape2[] = {2, 2};
  size_t dim2 = 2;
  NumcArray *b =
      numc_array_create(ctx, shape2, dim2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {2, 5};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 0, out);
  ASSERT_MSG(ret == -1, "shape mismatch should fail");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_err_type_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  size_t dim = 2;
  NumcArray *a = numc_array_create(ctx, shape, dim, NUMC_DTYPE_INT32, nullptr);

  size_t shape2[] = {2, 2};
  size_t dim2 = 2;
  NumcArray *b =
      numc_array_create(ctx, shape2, dim2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {4, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT16, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 0, out);
  ASSERT_MSG(ret == -1, "type mismatch should fail");
  numc_ctx_free(ctx);
  return 0;
}


static int test_array_concat_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t shape2[] = {2, 2};
  NumcArray *b = numc_array_create(ctx, shape2, 2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {2, 5};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 1, out);
  ASSERT_MSG(ret == 0, "concat should succeed");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_bad_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 0, a);
  ASSERT_MSG(ret == -1, "concat should fail");
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_axis_0(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][2] = {{1, 2}, {3, 4}};
  numc_array_write(a, da);

  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][2] = {{5, 6}, {7, 8}};
  numc_array_write(b, db);

  size_t out_shape[] = {4, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 0, out);
  ASSERT_MSG(ret == 0, "concat should succeed");

  int *od = numc_array_data(out);
  int expected[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (int i = 0; i < 8; i++)
    ASSERT_MSG(od[i] == expected[i], "concat data mismatch");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_axis_1(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][2] = {{1, 2}, {3, 4}};
  numc_array_write(a, da);

  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][2] = {{5, 6}, {7, 8}};
  numc_array_write(b, db);

  size_t out_shape[] = {2, 4};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 1, out);
  ASSERT_MSG(ret == 0, "concat should succeed");

  int *od = numc_array_data(out);
  int expected[8] = {1, 2, 5, 6, 3, 4, 7, 8}; /* row0: a|b, row1: a|b */
  for (int i = 0; i < 8; i++)
    ASSERT_MSG(od[i] == expected[i], "axis-1 concat data mismatch");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_noncontig(void) {
  NumcCtx *ctx = numc_ctx_create();

  /* Two {2,4} parents; column-slice each to a NON-contiguous {2,2} view. */
  size_t shape[] = {2, 4};
  NumcArray *af = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][4] = {{10, 11, 12, 13}, {14, 15, 16, 17}};
  numc_array_write(af, da);

  NumcArray *bf = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][4] = {{20, 21, 22, 23}, {24, 25, 26, 27}};
  numc_array_write(bf, db);

  /* columns 1..3 -> {2,2}; row stride stays 4, so the view is strided. */
  NumcArray *a =
      NUMC_SLICE(af, .axis = 1, .start = 1, .stop = 3); /* 11,12 / 15,16 */
  NumcArray *b =
      NUMC_SLICE(bf, .axis = 1, .start = 1, .stop = 3); /* 21,22 / 25,26 */
  ASSERT_MSG(!numc_array_is_contiguous(a), "slice view must be non-contiguous");

  size_t out_shape[] = {4, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_concat(arr, 2, 0, out);
  ASSERT_MSG(ret == 0, "concat of sliced views should succeed");

  int *od = numc_array_data(out);
  int expected[8] = {11, 12, 15, 16, 21, 22, 25, 26};
  for (int i = 0; i < 8; i++)
    ASSERT_MSG(od[i] == expected[i], "non-contig concat data mismatch");

  numc_ctx_free(ctx);
  return 0;
}

static int concat_dtype_case(NumcCtx *ctx, NumcDType dt) {
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, dt, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, dt, nullptr);
  size_t nbytes = numc_array_capacity(a); /* size * elem_size */

  unsigned char abuf[64], bbuf[64];
  for (size_t i = 0; i < nbytes; i++) {
    abuf[i] = (unsigned char)(0x10 + i);
    bbuf[i] = (unsigned char)(0xA0 + i);
  }
  numc_array_write(a, abuf);
  numc_array_write(b, bbuf);

  size_t out_shape[] = {4, 2};
  NumcArray *out = numc_array_create(ctx, out_shape, 2, dt, nullptr);
  NumcArray *arr[2] = {a, b};
  ASSERT_MSG(numc_array_concat(arr, 2, 0, out) == 0, "concat should succeed");

  unsigned char *od = numc_array_data(out);
  ASSERT_MSG(memcmp(od, abuf, nbytes) == 0, "first half (a) byte mismatch");
  ASSERT_MSG(memcmp(od + nbytes, bbuf, nbytes) == 0,
             "second half (b) byte mismatch");
  return 0;
}

static int test_array_concat_dtype_sweep(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcDType dts[] = {NUMC_DTYPE_INT8,   NUMC_DTYPE_INT16,  NUMC_DTYPE_INT32,
                     NUMC_DTYPE_INT64,  NUMC_DTYPE_UINT8,  NUMC_DTYPE_UINT16,
                     NUMC_DTYPE_UINT32, NUMC_DTYPE_UINT64, NUMC_DTYPE_FLOAT32,
                     NUMC_DTYPE_FLOAT64};
  for (size_t i = 0; i < sizeof(dts) / sizeof(dts[0]); i++)
    if (concat_dtype_case(ctx, dts[i]) != 0) {
      numc_ctx_free(ctx);
      return 1;
    }
  numc_ctx_free(ctx);
  return 0;
}

/* ------------------------------------------------------------------ */
/* Views and bad arguments                                            */
/* ------------------------------------------------------------------ */

/* Read one int32 element through the array's strides. */
static int at(const NumcArray *a, const size_t *idx) {
  size_t strides[9];
  numc_array_strides(a, strides);
  const char *p = numc_array_data(a);
  for (size_t d = 0; d < numc_array_ndim(a); d++)
    p += idx[d] * strides[d];
  return *(const int *)p;
}

/* Coordinates of the element at row-major position `flat`. */
static void unravel(size_t flat, const size_t *shape, size_t dim, size_t *idx) {
  for (size_t d = dim; d-- > 0; flat /= shape[d])
    idx[d] = flat % shape[d];
}

/* A contiguous array holding base, base + 1, ... */
static NumcArray *iota(NumcCtx *ctx, const size_t *shape, size_t dim,
                       int base) {
  NumcArray *a = numc_array_create(ctx, shape, dim, NUMC_DTYPE_INT32, nullptr);
  int *p = numc_array_data(a);
  for (size_t i = 0; i < numc_array_size(a); i++)
    p[i] = base + (int)i;
  return a;
}

/* A {2,3,4} view that takes every second element of the last axis. */
static NumcArray *strided_234(NumcCtx *ctx, int base) {
  size_t shape[] = {2, 3, 8};
  return NUMC_SLICE(iota(ctx, shape, 3, base), .axis = 2, .step = 2);
}

/* A {2,3,4} view made by transposing a {4,3,2} array. */
static NumcArray *transposed_234(NumcCtx *ctx, int base) {
  size_t shape[] = {4, 3, 2};
  NumcArray *a = iota(ctx, shape, 3, base);
  size_t axes[] = {2, 1, 0};
  return numc_array_transpose(a, axes) == 0 ? a : nullptr;
}

/* A call that must fail with `code` and leave `out` filled with -1. */
static int rejected(int ret, int code, const NumcArray *out) {
  ASSERT_MSG(ret < 0, "call should fail");
  ASSERT_MSG(numc_get_error().code == code, "wrong error code");
  const int *p = numc_array_data(out);
  for (size_t i = 0; i < numc_array_size(out); i++)
    ASSERT_MSG(p[i] == -1, "out was written");
  return 0;
}

static NumcArray *filled(NumcCtx *ctx, const size_t *shape, size_t dim) {
  int fill = -1;
  return numc_array_create(ctx, shape, dim, NUMC_DTYPE_INT32, &fill);
}

static int test_array_concat_err_out_rank(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = iota(ctx, shape, 2, 0);
  NumcArray *arr[2] = {a, a};

  /* Leading dimensions match the {4,2} result, so only the rank is wrong. */
  size_t out_shape[] = {4, 2, 1};
  for (size_t dim = 1; dim <= 3; dim += 2) {
    NumcArray *out = filled(ctx, out_shape, dim);
    numc_set_error(0, "");
    int ret = numc_array_concat(arr, 2, 0, out);
    ASSERT_MSG_CTX(rejected(ret, NUMC_ERR_SHAPE, out) == 0, "bad out rank",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_err_null_entry(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = iota(ctx, shape, 2, 0);
  size_t out_shape[] = {6, 2};
  NumcArray *out = filled(ctx, out_shape, 2);

  for (size_t hole = 0; hole < 3; hole++) {
    NumcArray *arr[3] = {a, a, a};
    arr[hole] = nullptr;
    numc_set_error(0, "");
    int ret = numc_array_concat(arr, 3, 0, out);
    ASSERT_MSG_CTX(rejected(ret, NUMC_ERR_NULL, out) == 0, "NULL entry", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

/* Every element of `out` against a coordinate by coordinate reference. */
static int check_concat(NumcArray **arr, size_t n, size_t axis,
                        const NumcArray *out) {
  size_t dim = numc_array_ndim(out), shape[9], idx[9];
  numc_array_shape(out, shape);
  for (size_t i = 0; i < numc_array_size(out); i++) {
    unravel(i, shape, dim, idx);
    int got = at(out, idx);
    size_t k = 0, in_shape[9];
    for (;; k++) {
      ASSERT_MSG(k < n, "coordinate past the last input");
      numc_array_shape(arr[k], in_shape);
      if (idx[axis] < in_shape[axis])
        break;
      idx[axis] -= in_shape[axis];
    }
    ASSERT_MSG(got == at(arr[k], idx), "concat element mismatch");
  }
  return 0;
}

static int test_array_concat_views_every_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr[2] = {strided_234(ctx, 0), transposed_234(ctx, 1000)};

  for (size_t axis = 0; axis < 3; axis++) {
    size_t shape[] = {2, 3, 4};
    shape[axis] *= 2;
    NumcArray *out = filled(ctx, shape, 3);
    ASSERT_MSG_CTX(numc_array_concat(arr, 2, axis, out) == 0, "concat", ctx);
    ASSERT_MSG_CTX(check_concat(arr, 2, axis, out) == 0, "two views", ctx);

    shape[axis] /= 2;
    for (size_t k = 0; k < 2; k++) {
      /* A fresh view, so the call above cannot have altered it. */
      NumcArray *view =
          k == 0 ? strided_234(ctx, 0) : transposed_234(ctx, 1000);
      NumcArray *one = filled(ctx, shape, 3);
      ASSERT_MSG_CTX(numc_array_concat(&view, 1, axis, one) == 0, "n == 1",
                     ctx);
      ASSERT_MSG_CTX(check_concat(&view, 1, axis, one) == 0, "one view", ctx);
    }
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_keeps_input_view(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 4};
  NumcArray *parent = iota(ctx, shape, 2, 0);
  NumcArray *view = NUMC_SLICE(parent, .axis = 1, .step = 2);

  void *data = numc_array_data(view);
  size_t before[2], after[2];
  numc_array_strides(view, before);

  size_t out_shape[] = {4, 2};
  NumcArray *out = filled(ctx, out_shape, 2);
  NumcArray *arr[2] = {view, view};
  ASSERT_MSG_CTX(numc_array_concat(arr, 2, 0, out) == 0, "concat", ctx);

  numc_array_strides(view, after);
  ASSERT_MSG_CTX(numc_array_data(view) == data, "view data moved", ctx);
  ASSERT_MSG_CTX(memcmp(before, after, sizeof(before)) == 0, "strides changed",
                 ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_out_view(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3, 4};
  NumcArray *arr[2] = {iota(ctx, shape, 3, 0), iota(ctx, shape, 3, 1000)};

  for (size_t axis = 0; axis < 3; axis++) {
    /* `out` is the odd columns of a parent with twice as many. */
    size_t wide[] = {2, 3, 4};
    wide[axis] *= 2;
    wide[2] *= 2;
    NumcArray *parent = filled(ctx, wide, 3);
    NumcArray *out = NUMC_SLICE(parent, .axis = 2, .start = 1, .step = 2);
    ASSERT_MSG_CTX(numc_array_concat(arr, 2, axis, out) == 0, "concat", ctx);
    ASSERT_MSG_CTX(check_concat(arr, 2, axis, out) == 0, "out view", ctx);

    const int *p = numc_array_data(parent);
    for (size_t i = 0; i < numc_array_size(parent); i += 2)
      ASSERT_MSG_CTX(p[i] == -1, "parent changed outside the view", ctx);

    /* `out` transposed. */
    size_t rev[] = {4, 3, 2};
    rev[2 - axis] *= 2;
    NumcArray *t = filled(ctx, rev, 3);
    size_t axes[] = {2, 1, 0};
    ASSERT_MSG_CTX(numc_array_transpose(t, axes) == 0, "transpose", ctx);
    ASSERT_MSG_CTX(numc_array_concat(arr, 2, axis, t) == 0, "concat", ctx);
    ASSERT_MSG_CTX(check_concat(arr, 2, axis, t) == 0, "transposed out", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_out_shares_input(void) {
  NumcCtx *ctx = numc_ctx_create();

  /* Swap the two halves of an array through views of it, on both axes. */
  for (size_t axis = 0; axis < 2; axis++) {
    size_t shape[] = {4, 4};
    NumcArray *parent = iota(ctx, shape, 2, 0);
    NumcArray *arr[2] = {
        NUMC_SLICE(parent, .axis = axis, .start = 2, .stop = 4),
        NUMC_SLICE(parent, .axis = axis, .start = 0, .stop = 2)};

    NumcCheckpoint before = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(numc_array_concat(arr, 2, axis, parent) == 0, "concat", ctx);
    NumcCheckpoint after = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(before._block == after._block &&
                       before._index == after._index,
                   "temporary was not released", ctx);

    const int *p = numc_array_data(parent);
    for (int i = 0; i < 16; i++) {
      int want = axis == 0 ? (i + 8) % 16 : i / 4 * 4 + (i + 2) % 4;
      ASSERT_MSG_CTX(p[i] == want, "halves not swapped", ctx);
    }
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_rank_9(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 1, 1, 1, 1, 1, 1, 2, 3};
  size_t axes[] = {0, 1, 2, 3, 4, 5, 6, 8, 7};
  size_t swapped[] = {2, 1, 1, 1, 1, 1, 1, 3, 2};
  NumcArray *a = iota(ctx, swapped, 9, 0);
  ASSERT_MSG_CTX(numc_array_transpose(a, axes) == 0, "transpose", ctx);
  NumcArray *arr[2] = {a, iota(ctx, shape, 9, 100)};

  size_t out_shape[] = {2, 1, 1, 1, 1, 1, 1, 4, 3};
  NumcArray *out = filled(ctx, out_shape, 9);
  ASSERT_MSG_CTX(numc_array_concat(arr, 2, 7, out) == 0, "concat", ctx);
  ASSERT_MSG_CTX(check_concat(arr, 2, 7, out) == 0, "rank 9", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_concat_transposed_large(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {41, 35}, axes[] = {1, 0};
  NumcArray *arr[2] = {iota(ctx, shape, 2, 0), iota(ctx, shape, 2, 10000)};
  for (size_t k = 0; k < 2; k++)
    ASSERT_MSG_CTX(numc_array_transpose(arr[k], axes) == 0, "transpose", ctx);

  for (size_t axis = 0; axis < 2; axis++) {
    size_t out_shape[] = {35, 41};
    out_shape[axis] *= 2;
    NumcArray *out = filled(ctx, out_shape, 2);
    ASSERT_MSG_CTX(numc_array_concat(arr, 2, axis, out) == 0, "concat", ctx);
    ASSERT_MSG_CTX(check_concat(arr, 2, axis, out) == 0, "transposed", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_concat ===\n\n");

  printf("Concat:\n");
  RUN_TEST(test_array_concat_err_null);
  RUN_TEST(test_array_concat_err_dim_mismatch);
  RUN_TEST(test_array_concat_bad_axis);
  RUN_TEST(test_array_concat_axis);
  RUN_TEST(test_array_concat_err_shape_mismatch);
  RUN_TEST(test_array_concat_err_type_mismatch);
  RUN_TEST(test_array_concat_axis_0);
  RUN_TEST(test_array_concat_axis_1);
  RUN_TEST(test_array_concat_noncontig);
  RUN_TEST(test_array_concat_dtype_sweep);

  printf("\nConcat (views and bad arguments):\n");
  RUN_TEST(test_array_concat_err_out_rank);
  RUN_TEST(test_array_concat_err_null_entry);
  RUN_TEST(test_array_concat_views_every_axis);
  RUN_TEST(test_array_concat_keeps_input_view);
  RUN_TEST(test_array_concat_out_view);
  RUN_TEST(test_array_concat_out_shares_input);
  RUN_TEST(test_array_concat_rank_9);
  RUN_TEST(test_array_concat_transposed_large);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
