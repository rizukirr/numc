#include "../helpers.h"
#include "numc/array.h"
#include "numc/dtype.h"

/* ------------------------------------------------------------------ */
/* Negative cases                                                     */
/* ------------------------------------------------------------------ */

static int test_array_stack_err_null(void) {
  int err = numc_array_stack(nullptr, 0, 0, nullptr);
  ASSERT_MSG(err == -1, "stack(NULL) should fail");
  return 0;
}

static int test_array_stack_err_zero_n(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {1, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[1] = {a};
  int ret = numc_array_stack(arr, 0, 0, out);
  ASSERT_MSG_CTX(ret == -1, "n == 0 should fail", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_err_dim_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t shape2[] = {2, 2, 2};
  NumcArray *b = numc_array_create(ctx, shape2, 3, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {2, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 0, out);
  ASSERT_MSG_CTX(ret == -1, "dim mismatch should fail", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_err_shape_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t shape2[] = {2, 3};
  NumcArray *b = numc_array_create(ctx, shape2, 2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {2, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 0, out);
  ASSERT_MSG_CTX(ret == -1, "shape mismatch should fail", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_err_type_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {2, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT16, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 0, out);
  ASSERT_MSG_CTX(ret == -1, "dtype mismatch should fail", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_err_bad_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  size_t out_shape[] = {2, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  /* rank is 2, so the new axis is valid in [0, 2]; axis 3 is out of range */
  int ret = numc_array_stack(arr, 2, 3, out);
  ASSERT_MSG_CTX(ret == -1, "axis > ndim should fail", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_err_out_shape(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);

  /* correct stacked shape would be {2,2,2}; this one is wrong on purpose */
  size_t out_shape[] = {3, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 0, out);
  ASSERT_MSG_CTX(ret == -1, "wrong out shape should fail", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* ------------------------------------------------------------------ */
/* Positive cases                                                     */
/* ------------------------------------------------------------------ */

static int test_array_stack_axis_0(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][2] = {{1, 2}, {3, 4}};
  numc_array_write(a, da);

  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][2] = {{5, 6}, {7, 8}};
  numc_array_write(b, db);

  size_t out_shape[] = {2, 2, 2}; /* {n, 2, 2} */
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 0, out);
  ASSERT_MSG_CTX(ret == 0, "axis-0 stack should succeed", ctx);

  /* out[0] == a, out[1] == b */
  int *od = numc_array_data(out);
  int expected[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  for (int i = 0; i < 8; i++)
    ASSERT_MSG_CTX(od[i] == expected[i], "axis-0 stack data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_axis_1(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][2] = {{1, 2}, {3, 4}};
  numc_array_write(a, da);

  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][2] = {{5, 6}, {7, 8}};
  numc_array_write(b, db);

  size_t out_shape[] = {2, 2, 2}; /* {2, n, 2} */
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 1, out);
  ASSERT_MSG_CTX(ret == 0, "axis-1 stack should succeed", ctx);

  /* out[0] = {a row0, b row0}, out[1] = {a row1, b row1} */
  int *od = numc_array_data(out);
  int expected[8] = {1, 2, 5, 6, 3, 4, 7, 8};
  for (int i = 0; i < 8; i++)
    ASSERT_MSG_CTX(od[i] == expected[i], "axis-1 stack data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_axis_last(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][2] = {{1, 2}, {3, 4}};
  numc_array_write(a, da);

  NumcArray *b = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][2] = {{5, 6}, {7, 8}};
  numc_array_write(b, db);

  size_t out_shape[] = {2, 2, 2}; /* {2, 2, n}, new axis appended */
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 2, out);
  ASSERT_MSG_CTX(ret == 0, "axis-last stack should succeed", ctx);

  /* fully interleaved: out[i][j] = {a[i][j], b[i][j]} */
  int *od = numc_array_data(out);
  int expected[8] = {1, 5, 2, 6, 3, 7, 4, 8};
  for (int i = 0; i < 8; i++)
    ASSERT_MSG_CTX(od[i] == expected[i], "axis-last stack data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_1d(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  int da[3] = {1, 2, 3};
  numc_array_write(a, da);

  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  int db[3] = {4, 5, 6};
  numc_array_write(b, db);

  NumcArray *arr[2] = {a, b};

  /* axis=0 -> (2,3): rows are the whole arrays */
  size_t out0_shape[] = {2, 3};
  NumcArray *out0 =
      numc_array_create(ctx, out0_shape, 2, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG_CTX(numc_array_stack(arr, 2, 0, out0) == 0, "1d axis-0 stack",
                 ctx);
  int *o0 = numc_array_data(out0);
  int exp0[6] = {1, 2, 3, 4, 5, 6};
  for (int i = 0; i < 6; i++)
    ASSERT_MSG_CTX(o0[i] == exp0[i], "1d axis-0 data mismatch", ctx);

  /* axis=1 -> (3,2): elements paired -> {1,4},{2,5},{3,6} */
  size_t out1_shape[] = {3, 2};
  NumcArray *out1 =
      numc_array_create(ctx, out1_shape, 2, NUMC_DTYPE_INT32, nullptr);
  ASSERT_MSG_CTX(numc_array_stack(arr, 2, 1, out1) == 0, "1d axis-1 stack",
                 ctx);
  int *o1 = numc_array_data(out1);
  int exp1[6] = {1, 4, 2, 5, 3, 6};
  for (int i = 0; i < 6; i++)
    ASSERT_MSG_CTX(o1[i] == exp1[i], "1d axis-1 data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

/* ------------------------------------------------------------------ */
/* Edge cases                                                         */
/* ------------------------------------------------------------------ */

static int test_array_stack_single(void) {
  /* n == 1: result just gains a leading size-1 axis, data unchanged */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][2] = {{1, 2}, {3, 4}};
  numc_array_write(a, da);

  size_t out_shape[] = {1, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[1] = {a};
  int ret = numc_array_stack(arr, 1, 0, out);
  ASSERT_MSG_CTX(ret == 0, "single-array stack should succeed", ctx);

  int *od = numc_array_data(out);
  int expected[4] = {1, 2, 3, 4};
  for (int i = 0; i < 4; i++)
    ASSERT_MSG_CTX(od[i] == expected[i], "single stack data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_three(void) {
  /* n == 3 along last axis -> innermost groups of 3 */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *c = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  numc_array_write(a, (int[]){1, 2});
  numc_array_write(b, (int[]){3, 4});
  numc_array_write(c, (int[]){5, 6});

  size_t out_shape[] = {2, 3};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 2, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[3] = {a, b, c};
  int ret = numc_array_stack(arr, 3, 1, out);
  ASSERT_MSG_CTX(ret == 0, "three-array stack should succeed", ctx);

  int *od = numc_array_data(out);
  int expected[6] = {1, 3, 5, 2, 4, 6};
  for (int i = 0; i < 6; i++)
    ASSERT_MSG_CTX(od[i] == expected[i], "three stack data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_noncontig(void) {
  NumcCtx *ctx = numc_ctx_create();

  /* {2,4} parents; column-slice each to a NON-contiguous {2,2} view. */
  size_t shape[] = {2, 4};
  NumcArray *af = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int da[2][4] = {{10, 11, 12, 13}, {14, 15, 16, 17}};
  numc_array_write(af, da);

  NumcArray *bf = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  int db[2][4] = {{20, 21, 22, 23}, {24, 25, 26, 27}};
  numc_array_write(bf, db);

  NumcArray *a =
      NUMC_SLICE(af, .axis = 1, .start = 1, .stop = 3); /* 11,12 / 15,16 */
  NumcArray *b =
      NUMC_SLICE(bf, .axis = 1, .start = 1, .stop = 3); /* 21,22 / 25,26 */
  ASSERT_MSG_CTX(!numc_array_is_contiguous(a),
                 "slice view must be non-contiguous", ctx);

  size_t out_shape[] = {2, 2, 2};
  NumcArray *out =
      numc_array_create(ctx, out_shape, 3, NUMC_DTYPE_INT32, nullptr);

  NumcArray *arr[2] = {a, b};
  int ret = numc_array_stack(arr, 2, 0, out);
  ASSERT_MSG_CTX(ret == 0, "stack of sliced views should succeed", ctx);

  int *od = numc_array_data(out);
  int expected[8] = {11, 12, 15, 16, 21, 22, 25, 26};
  for (int i = 0; i < 8; i++)
    ASSERT_MSG_CTX(od[i] == expected[i], "non-contig stack data mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int stack_dtype_case(NumcCtx *ctx, NumcDType dt) {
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

  size_t out_shape[] = {2, 2, 2}; /* axis-0: a block then b block */
  NumcArray *out = numc_array_create(ctx, out_shape, 3, dt, nullptr);
  NumcArray *arr[2] = {a, b};
  ASSERT_MSG(numc_array_stack(arr, 2, 0, out) == 0, "stack should succeed");

  unsigned char *od = numc_array_data(out);
  ASSERT_MSG(memcmp(od, abuf, nbytes) == 0, "first slice (a) byte mismatch");
  ASSERT_MSG(memcmp(od + nbytes, bbuf, nbytes) == 0,
             "second slice (b) byte mismatch");
  return 0;
}

static int test_array_stack_dtype_sweep(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcDType dts[] = {NUMC_DTYPE_INT8,   NUMC_DTYPE_INT16,  NUMC_DTYPE_INT32,
                     NUMC_DTYPE_INT64,  NUMC_DTYPE_UINT8,  NUMC_DTYPE_UINT16,
                     NUMC_DTYPE_UINT32, NUMC_DTYPE_UINT64, NUMC_DTYPE_FLOAT32,
                     NUMC_DTYPE_FLOAT64};
  for (size_t i = 0; i < sizeof(dts) / sizeof(dts[0]); i++)
    if (stack_dtype_case(ctx, dts[i]) != 0) {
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
  size_t strides[10];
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

static int test_array_stack_err_out_rank(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = iota(ctx, shape, 2, 0);
  NumcArray *arr[2] = {a, a};

  /* Leading dimensions match the {2,2,2} result, so only the rank is wrong. */
  size_t out_shape[] = {2, 2, 2, 1};
  for (size_t dim = 2; dim <= 4; dim += 2) {
    NumcArray *out = filled(ctx, out_shape, dim);
    numc_set_error(0, "");
    int ret = numc_array_stack(arr, 2, 0, out);
    ASSERT_MSG_CTX(rejected(ret, NUMC_ERR_SHAPE, out) == 0, "bad out rank",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_err_null_entry(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2};
  NumcArray *a = iota(ctx, shape, 2, 0);
  size_t out_shape[] = {3, 2, 2};
  NumcArray *out = filled(ctx, out_shape, 3);

  for (size_t hole = 0; hole < 3; hole++) {
    NumcArray *arr[3] = {a, a, a};
    arr[hole] = nullptr;
    numc_set_error(0, "");
    int ret = numc_array_stack(arr, 3, 0, out);
    ASSERT_MSG_CTX(rejected(ret, NUMC_ERR_NULL, out) == 0, "NULL entry", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

/* Every element of `out` against a coordinate by coordinate reference. */
static int check_stack(NumcArray **arr, size_t axis, const NumcArray *out) {
  size_t dim = numc_array_ndim(out), shape[10], idx[10];
  numc_array_shape(out, shape);
  for (size_t i = 0; i < numc_array_size(out); i++) {
    unravel(i, shape, dim, idx);
    int got = at(out, idx);
    size_t k = idx[axis];
    for (size_t d = axis; d + 1 < dim; d++)
      idx[d] = idx[d + 1];
    ASSERT_MSG(got == at(arr[k], idx), "stack element mismatch");
  }
  return 0;
}

/* Shape of `n` {2,3,4} arrays stacked at `axis`. */
static void stacked_shape(size_t n, size_t axis, size_t *shape) {
  size_t in[] = {2, 3, 4};
  for (size_t d = 0; d < 4; d++)
    shape[d] = d == axis ? n : in[d - (d > axis)];
}

static int test_array_stack_views_every_axis(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr[2] = {strided_234(ctx, 0), transposed_234(ctx, 1000)};

  for (size_t axis = 0; axis < 4; axis++) {
    size_t shape[4];
    stacked_shape(2, axis, shape);
    NumcArray *out = filled(ctx, shape, 4);
    ASSERT_MSG_CTX(numc_array_stack(arr, 2, axis, out) == 0, "stack", ctx);
    ASSERT_MSG_CTX(check_stack(arr, axis, out) == 0, "two views", ctx);

    stacked_shape(1, axis, shape);
    for (size_t k = 0; k < 2; k++) {
      NumcArray *one = filled(ctx, shape, 4);
      ASSERT_MSG_CTX(numc_array_stack(&arr[k], 1, axis, one) == 0, "n == 1",
                     ctx);
      ASSERT_MSG_CTX(check_stack(&arr[k], axis, one) == 0, "one view", ctx);
    }
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_keeps_input_view(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 4};
  NumcArray *parent = iota(ctx, shape, 2, 0);
  NumcArray *view = NUMC_SLICE(parent, .axis = 1, .step = 2);

  void *data = numc_array_data(view);
  size_t before[2], after[2];
  numc_array_strides(view, before);

  size_t out_shape[] = {2, 2, 2};
  NumcArray *out = filled(ctx, out_shape, 3);
  NumcArray *arr[2] = {view, view};
  ASSERT_MSG_CTX(numc_array_stack(arr, 2, 0, out) == 0, "stack", ctx);

  numc_array_strides(view, after);
  ASSERT_MSG_CTX(numc_array_data(view) == data, "view data moved", ctx);
  ASSERT_MSG_CTX(memcmp(before, after, sizeof(before)) == 0, "strides changed",
                 ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_out_view(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3, 4};
  NumcArray *arr[2] = {iota(ctx, shape, 3, 0), iota(ctx, shape, 3, 1000)};

  for (size_t axis = 0; axis < 4; axis++) {
    /* `out` is the odd columns of a parent with twice as many. */
    size_t wide[4];
    stacked_shape(2, axis, wide);
    wide[3] *= 2;
    NumcArray *parent = filled(ctx, wide, 4);
    NumcArray *out = NUMC_SLICE(parent, .axis = 3, .start = 1, .step = 2);
    ASSERT_MSG_CTX(numc_array_stack(arr, 2, axis, out) == 0, "stack", ctx);
    ASSERT_MSG_CTX(check_stack(arr, axis, out) == 0, "out view", ctx);

    const int *p = numc_array_data(parent);
    for (size_t i = 0; i < numc_array_size(parent); i += 2)
      ASSERT_MSG_CTX(p[i] == -1, "parent changed outside the view", ctx);

    /* `out` transposed. */
    size_t fwd[4], rev[4], axes[] = {3, 2, 1, 0};
    stacked_shape(2, axis, fwd);
    for (size_t d = 0; d < 4; d++)
      rev[d] = fwd[3 - d];
    NumcArray *t = filled(ctx, rev, 4);
    ASSERT_MSG_CTX(numc_array_transpose(t, axes) == 0, "transpose", ctx);
    ASSERT_MSG_CTX(numc_array_stack(arr, 2, axis, t) == 0, "stack", ctx);
    ASSERT_MSG_CTX(check_stack(arr, axis, t) == 0, "transposed out", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_out_shares_input(void) {
  NumcCtx *ctx = numc_ctx_create();

  /* Stack the two planes of `parent` back into it in swapped order. */
  for (size_t axis = 0; axis < 3; axis++) {
    size_t shape[] = {2, 2, 2}, plane[] = {2, 2};
    NumcArray *parent = iota(ctx, shape, 3, 0);
    NumcArray *arr[2] = {NUMC_SLICE(parent, .axis = 0, .start = 1, .stop = 2),
                         NUMC_SLICE(parent, .axis = 0, .start = 0, .stop = 1)};
    for (size_t k = 0; k < 2; k++)
      ASSERT_MSG_CTX(numc_array_reshape(arr[k], plane, 2) == 0, "reshape", ctx);

    NumcCheckpoint before = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(numc_array_stack(arr, 2, axis, parent) == 0, "stack", ctx);
    NumcCheckpoint after = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(before._block == after._block &&
                       before._index == after._index,
                   "temporary was not released", ctx);

    /* Input k held (1 - k) * 4 + 2 * row + column. */
    size_t idx[3];
    for (size_t i = 0; i < 8; i++) {
      unravel(i, shape, 3, idx);
      size_t k = idx[axis];
      size_t row = idx[axis == 0 ? 1 : 0];
      size_t col = idx[axis == 2 ? 1 : 2];
      ASSERT_MSG_CTX(at(parent, idx) == (int)((1 - k) * 4 + 2 * row + col),
                     "planes not swapped", ctx);
    }
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_scalars(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr[2] = {iota(ctx, nullptr, 0, 7), iota(ctx, nullptr, 0, 9)};

  size_t shape[] = {4};
  NumcArray *parent = filled(ctx, shape, 1);
  NumcArray *out = NUMC_SLICE(parent, .axis = 0, .step = 2);
  ASSERT_MSG_CTX(numc_array_stack(arr, 2, 0, out) == 0, "stack", ctx);

  const int *p = numc_array_data(parent);
  ASSERT_MSG_CTX(p[0] == 7 && p[1] == -1 && p[2] == 9 && p[3] == -1,
                 "scalar stack mismatch", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_rank_9(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 1, 1, 1, 1, 1, 1, 2, 3};
  size_t axes[] = {0, 1, 2, 3, 4, 5, 6, 8, 7};
  size_t swapped[] = {2, 1, 1, 1, 1, 1, 1, 3, 2};
  NumcArray *a = iota(ctx, swapped, 9, 0);
  ASSERT_MSG_CTX(numc_array_transpose(a, axes) == 0, "transpose", ctx);
  NumcArray *arr[2] = {a, iota(ctx, shape, 9, 100)};

  size_t out_shape[] = {2, 1, 1, 1, 1, 1, 1, 2, 2, 3};
  NumcArray *out = filled(ctx, out_shape, 10);
  ASSERT_MSG_CTX(numc_array_stack(arr, 2, 7, out) == 0, "stack", ctx);

  ASSERT_MSG_CTX(check_stack(arr, 7, out) == 0, "rank 9", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_stack_transposed_large(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {41, 35}, axes[] = {1, 0};
  NumcArray *arr[2] = {iota(ctx, shape, 2, 0), iota(ctx, shape, 2, 10000)};
  for (size_t k = 0; k < 2; k++)
    ASSERT_MSG_CTX(numc_array_transpose(arr[k], axes) == 0, "transpose", ctx);

  for (size_t axis = 0; axis < 3; axis++) {
    size_t out_shape[3];
    for (size_t d = 0; d < 3; d++)
      out_shape[d] = d == axis ? 2 : (d - (d > axis) == 0 ? 35 : 41);
    NumcArray *out = filled(ctx, out_shape, 3);
    ASSERT_MSG_CTX(numc_array_stack(arr, 2, axis, out) == 0, "stack", ctx);
    ASSERT_MSG_CTX(check_stack(arr, axis, out) == 0, "transposed", ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_stack ===\n\n");

  printf("Stack (negative):\n");
  RUN_TEST(test_array_stack_err_null);
  RUN_TEST(test_array_stack_err_zero_n);
  RUN_TEST(test_array_stack_err_dim_mismatch);
  RUN_TEST(test_array_stack_err_shape_mismatch);
  RUN_TEST(test_array_stack_err_type_mismatch);
  RUN_TEST(test_array_stack_err_bad_axis);
  RUN_TEST(test_array_stack_err_out_shape);

  printf("\nStack (positive):\n");
  RUN_TEST(test_array_stack_axis_0);
  RUN_TEST(test_array_stack_axis_1);
  RUN_TEST(test_array_stack_axis_last);
  RUN_TEST(test_array_stack_1d);

  printf("\nStack (edge):\n");
  RUN_TEST(test_array_stack_single);
  RUN_TEST(test_array_stack_three);
  RUN_TEST(test_array_stack_noncontig);
  RUN_TEST(test_array_stack_dtype_sweep);

  printf("\nStack (views and bad arguments):\n");
  RUN_TEST(test_array_stack_err_out_rank);
  RUN_TEST(test_array_stack_err_null_entry);
  RUN_TEST(test_array_stack_views_every_axis);
  RUN_TEST(test_array_stack_keeps_input_view);
  RUN_TEST(test_array_stack_out_view);
  RUN_TEST(test_array_stack_out_shares_input);
  RUN_TEST(test_array_stack_scalars);
  RUN_TEST(test_array_stack_rank_9);
  RUN_TEST(test_array_stack_transposed_large);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
