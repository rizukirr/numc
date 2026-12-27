/*
 * numc_sum_axis and numc_mean_axis against an element by element reference, on
 * every axis of 3D and 4D arrays and views.
 *
 * Integer sums wrap in the element type and integer means are exact and
 * truncated. Floats are summed in order from zero. Over a middle axis with 16
 * or more packed columns their values are such that any other order shows in
 * the bits. Elsewhere they are small integers, whose sum is exact in every
 * order.
 */

#include "../helpers.h"
#include "internal.h"
#include <stdlib.h>

enum { MAXDIM = 4, SENTINEL = 0x5a };

/* How out lies in its parent: by itself, a range of the last axis, every second
 * element of the last axis, or every second element of the first. */
typedef enum {
  OUT_PLAIN,
  OUT_RANGE_LAST,
  OUT_STEP_LAST,
  OUT_STEP_FIRST,
  OUT_KINDS
} OutKind;

static uint64_t mix(uint64_t x) {
  x = (x + 1) * 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

/* Fills every element of a. Integers use their whole range, so that sums wrap.
 * 64-bit means are kept below 2^51, so that the reference can add them in 64
 * bits and a double cannot. */
static void fill(NumcArray *a, bool mean, bool rough) {
  char *data = numc_array_data(a);
  for (size_t i = 0; i < numc_array_size(a); i++) {
    uint64_t r = mix(i);
    int narrow = (int)(r % 41) - 20;
    int32_t wide = (int32_t)(uint32_t)(r >> 32);
    switch (numc_array_dtype(a)) {
    case NUMC_DTYPE_INT8:
    case NUMC_DTYPE_UINT8:
      ((uint8_t *)data)[i] = (uint8_t)r;
      break;
    case NUMC_DTYPE_INT16:
    case NUMC_DTYPE_UINT16:
      ((uint16_t *)data)[i] = (uint16_t)r;
      break;
    case NUMC_DTYPE_INT32:
    case NUMC_DTYPE_UINT32:
      ((uint32_t *)data)[i] = (uint32_t)r;
      break;
    case NUMC_DTYPE_INT64:
      ((int64_t *)data)[i] = mean ? (int64_t)r / 8192 : (int64_t)r;
      break;
    case NUMC_DTYPE_UINT64:
      ((uint64_t *)data)[i] = mean ? r >> 13 : r;
      break;
    case NUMC_DTYPE_FLOAT32:
      ((float *)data)[i] =
          rough ? (float)wide / (float)(1U << (r % 24)) : (float)narrow;
      break;
    case NUMC_DTYPE_FLOAT64:
      ((double *)data)[i] =
          rough ? (double)wide / (double)(1U << (r % 24)) : (double)narrow;
      break;
    }
  }
}

/* The sum or mean of n elements that are stride bytes apart. */
static void ref_reduce(NumcDType dt, const char *p, size_t stride, size_t n,
                       bool mean, char *dst) {
  switch (dt) {
#define INT_CASE(TE, CT, WIDE)              \
  case TE: {                                \
    uint64_t wrapped = 0;                   \
    WIDE exact = 0;                         \
    for (size_t i = 0; i < n; i++) {        \
      CT v = *(const CT *)(p + i * stride); \
      if (mean)                             \
        exact += (WIDE)v;                   \
      else                                  \
        wrapped += (uint64_t)v;             \
    }                                       \
    CT result = (CT)wrapped;                \
    if (mean)                               \
      result = (CT)(exact / (WIDE)n);       \
    memcpy(dst, &result, sizeof(result));   \
    break;                                  \
  }
    INT_CASE(NUMC_DTYPE_INT8, int8_t, int64_t)
    INT_CASE(NUMC_DTYPE_INT16, int16_t, int64_t)
    INT_CASE(NUMC_DTYPE_INT32, int32_t, int64_t)
    INT_CASE(NUMC_DTYPE_INT64, int64_t, int64_t)
    INT_CASE(NUMC_DTYPE_UINT8, uint8_t, uint64_t)
    INT_CASE(NUMC_DTYPE_UINT16, uint16_t, uint64_t)
    INT_CASE(NUMC_DTYPE_UINT32, uint32_t, uint64_t)
    INT_CASE(NUMC_DTYPE_UINT64, uint64_t, uint64_t)
#undef INT_CASE
#define FLOAT_CASE(TE, CT)                  \
  case TE: {                                \
    CT acc = 0;                             \
    for (size_t i = 0; i < n; i++)          \
      acc += *(const CT *)(p + i * stride); \
    if (mean)                               \
      acc /= (CT)n;                         \
    memcpy(dst, &acc, sizeof(acc));         \
    break;                                  \
  }
    FLOAT_CASE(NUMC_DTYPE_FLOAT32, float)
    FLOAT_CASE(NUMC_DTYPE_FLOAT64, double)
#undef FLOAT_CASE
  }
}

/* The shape of the result of a reduction over axis, returns its rank. */
static size_t out_shape(const size_t *shape, size_t dim, size_t axis,
                        int keepdim, size_t *result) {
  size_t n = 0;
  for (size_t d = 0; d < dim; d++) {
    if (d != axis)
      result[n++] = shape[d];
    else if (keepdim)
      result[n++] = 1;
  }
  return n;
}

/* An out of the given shape that lies in *parent as kind says. */
static NumcArray *make_out(NumcCtx *ctx, const size_t *shape, size_t dim,
                           NumcDType dt, OutKind kind, NumcArray **parent) {
  size_t big[MAXDIM];
  memcpy(big, shape, dim * sizeof(*big));
  size_t axis = kind == OUT_STEP_FIRST ? 0 : dim - 1;
  if (kind == OUT_RANGE_LAST)
    big[axis] += 3;
  else if (kind != OUT_PLAIN)
    big[axis] *= 2;

  *parent = numc_array_create(ctx, big, dim, dt, nullptr);
  if (!*parent)
    return nullptr;
  memset(numc_array_data(*parent), SENTINEL, numc_array_capacity(*parent));
  if (kind == OUT_PLAIN)
    return *parent;
  if (kind == OUT_RANGE_LAST)
    return NUMC_SLICE(*parent, .axis = axis, .start = 1,
                      .stop = shape[axis] + 1);
  return NUMC_SLICE(*parent, .axis = axis, .step = 2);
}

/* Columns that lie packed after axis. Dimensions of size 1 do not count. */
static size_t packed_cols(const NumcArray *a, size_t axis) {
  size_t cols = 1;
  for (size_t d = a->dim; d-- > 0;) {
    if (d == axis || a->shape[d] == 1)
      continue;
    if (a->strides[d] != cols * a->elem_size)
      break;
    cols *= a->shape[d];
  }
  return cols;
}

/* One reduction of a. The whole parent of out must hold the reference values
 * where out lies and be unchanged everywhere else. */
static int check_one(NumcCtx *ctx, const NumcArray *a, size_t axis, int keepdim,
                     bool mean, OutKind kind) {
  size_t shape[MAXDIM];
  size_t dim = out_shape(a->shape, a->dim, axis, keepdim, shape);
  NumcArray *parent;
  NumcArray *out = make_out(ctx, shape, dim, a->dtype, kind, &parent);
  ASSERT_MSG(out, "out");

  size_t bytes = numc_array_capacity(parent);
  char *want = malloc(bytes);
  ASSERT_MSG(want, "malloc");
  memset(want, SENTINEL, bytes);
  char *base = want + ((char *)out->data - (char *)parent->data);
  for (size_t k = 0; k < out->size; k++) {
    size_t rest = k, from = 0, to = 0;
    for (size_t d = a->dim, o = dim; d-- > 0;) {
      if (d == axis) {
        o -= keepdim ? 1 : 0;
        continue;
      }
      size_t c = rest % a->shape[d];
      rest /= a->shape[d];
      from += c * a->strides[d];
      to += c * out->strides[--o];
    }
    ref_reduce(a->dtype, (const char *)a->data + from, a->strides[axis],
               a->shape[axis], mean, base + to);
  }

  int err = mean ? numc_mean_axis(a, (int)axis, keepdim, out)
                 : numc_sum_axis(a, (int)axis, keepdim, out);
  bool same = memcmp(numc_array_data(parent), want, bytes) == 0;
  free(want);
  ASSERT_MSG(err == 0, "reduction failed");
  if (!same) {
    fprintf(stderr, "%s axis %zu keepdim %d out %d dtype %d shape",
            mean ? "mean" : "sum", axis, keepdim, (int)kind, (int)a->dtype);
    for (size_t d = 0; d < a->dim; d++)
      fprintf(stderr, " %zu", a->shape[d]);
    fprintf(stderr, "\n");
    return 1;
  }
  return 0;
}

/* Sum and mean of a over every axis, with and without keepdim. data is the
 * array that owns the elements of a. */
static int check_axes(NumcCtx *ctx, NumcArray *data, const NumcArray *a,
                      int kinds) {
  ASSERT_MSG(a, "array");
  for (size_t axis = 0; axis < a->dim; axis++) {
    bool middle = axis > 0 && axis + 1 < a->dim;
    bool rough = middle && packed_cols(a, axis) >= 16;
    for (int mean = 0; mean < 2; mean++) {
      fill(data, mean, rough);
      for (int keepdim = 0; keepdim < 2; keepdim++)
        for (int kind = 0; kind < kinds; kind++) {
          NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
          if (check_one(ctx, a, axis, keepdim, mean, (OutKind)kind))
            return 1;
          numc_ctx_restore(ctx, cp);
        }
    }
  }
  return 0;
}

static int check_shape(const size_t *shape, size_t dim, int kinds) {
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    NumcCtx *ctx = numc_ctx_create();
    ASSERT_MSG(ctx, "ctx");
    NumcArray *a = numc_array_create(ctx, shape, dim, dt, nullptr);
    int fail = check_axes(ctx, a, a, kinds);
    numc_ctx_free(ctx);
    if (fail)
      return 1;
  }
  return 0;
}

static const size_t row_counts[] = {1, 2, 3, 4, 5, 8, 257};
enum { NROWS = sizeof(row_counts) / sizeof(row_counts[0]) };

static int test_3d(void) {
  static const size_t cols[] = {1, 7, 15, 16, 17, 33, 48};
  for (size_t r = 0; r < NROWS; r++)
    for (size_t c = 0; c < sizeof(cols) / sizeof(cols[0]); c++)
      ASSERT_MSG(check_shape(NUMC_SHAPE(3, row_counts[r], cols[c]),
                             OUT_PLAIN + 1) == 0,
                 "3D");
  return 0;
}

static int test_4d(void) {
  for (size_t r = 0; r < NROWS; r++) {
    size_t rows = row_counts[r];
    /* 15, 16 and 21 columns packed over the last two axes */
    ASSERT_MSG(check_shape(NUMC_SHAPE(2, rows, 3, 5), OUT_PLAIN + 1) == 0,
               "15 columns");
    ASSERT_MSG(check_shape(NUMC_SHAPE(2, rows, 4, 4), OUT_PLAIN + 1) == 0,
               "16 columns");
    ASSERT_MSG(check_shape(NUMC_SHAPE(2, rows, 3, 7), OUT_PLAIN + 1) == 0,
               "21 columns");
    ASSERT_MSG(check_shape(NUMC_SHAPE(2, 3, rows, 19), OUT_PLAIN + 1) == 0,
               "axis 2");
  }
  return 0;
}

/* More columns than the integer mean kernels take at a time. */
static int test_many_columns(void) {
  return check_shape(NUMC_SHAPE(2, 3, 2051), OUT_PLAIN + 1);
}

static int test_size_1_dimensions(void) {
  static const size_t shapes[][MAXDIM] = {
      {1, 5, 3, 17}, {3, 1, 2, 17}, {3, 5, 1, 17},
      {3, 5, 17, 1}, {1, 5, 1, 17}, {2, 5, 1, 1},
  };
  for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++)
    ASSERT_MSG(check_shape(shapes[i], MAXDIM, OUT_KINDS) == 0, "size 1");
  return 0;
}

static int test_out_views(void) {
  ASSERT_MSG(check_shape(NUMC_SHAPE(3, 5, 20), OUT_KINDS) == 0, "3D");
  ASSERT_MSG(check_shape(NUMC_SHAPE(3, 5, 4, 19), OUT_KINDS) == 0, "4D");
  return 0;
}

/* Sum or mean over axis 1 of 3 blocks of 5 rows into row `row` of every block
 * of the parent. Rows 0 to 4 make out a view of a. Row 5 lies outside a, so the
 * two interleave without sharing an element. */
static int check_shared(NumcCtx *ctx, NumcDType dt, size_t cols, size_t row,
                        bool mean) {
  size_t prows = row < 5 ? 5 : 6;
  NumcArray *parent =
      numc_array_create(ctx, NUMC_SHAPE(3, prows, cols), dt, nullptr);
  ASSERT_MSG(parent, "parent");
  fill(parent, mean, cols >= 16);
  NumcArray *a = NUMC_SLICE(parent, .axis = 1, .start = 0, .stop = 5);
  NumcArray *out = NUMC_SLICE(parent, .axis = 1, .start = row, .stop = row + 1);
  ASSERT_MSG(a && out, "views");

  size_t es = parent->elem_size;
  size_t bytes = numc_array_capacity(parent);
  const char *data = numc_array_data(parent);
  char *want = malloc(bytes);
  ASSERT_MSG(want, "malloc");
  memcpy(want, data, bytes);
  for (size_t i = 0; i < 3; i++)
    for (size_t c = 0; c < cols; c++) {
      size_t block = (i * prows * cols + c) * es;
      ref_reduce(dt, data + block, cols * es, 5, mean,
                 want + block + row * cols * es);
    }

  int err = mean ? numc_mean_axis(a, 1, 1, out) : numc_sum_axis(a, 1, 1, out);
  bool same = memcmp(data, want, bytes) == 0;
  free(want);
  ASSERT_MSG(err == 0, "reduction failed");
  if (!same) {
    fprintf(stderr, "%s dtype %d cols %zu row %zu\n", mean ? "mean" : "sum",
            (int)dt, cols, row);
    return 1;
  }
  return 0;
}

static int test_out_shares_memory(void) {
  static const size_t cols[] = {8, 16, 40};
  static const size_t rows[] = {0, 2, 4, 5};
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    NumcCtx *ctx = numc_ctx_create();
    ASSERT_MSG(ctx, "ctx");
    for (size_t c = 0; c < sizeof(cols) / sizeof(cols[0]); c++)
      for (size_t r = 0; r < sizeof(rows) / sizeof(rows[0]); r++)
        for (int mean = 0; mean < 2; mean++)
          ASSERT_MSG_CTX(check_shared(ctx, dt, cols[c], rows[r], mean) == 0,
                         "shared", ctx);
    numc_ctx_free(ctx);
  }
  return 0;
}

/* Sum and mean over every axis of one slice. A shape that the slice does not
 * fit is skipped. */
static int check_slice(NumcDType dt, const size_t *shape, size_t dim,
                       NumcSlice slice) {
  if (slice.axis >= dim || slice.stop > shape[slice.axis])
    return 0;
  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG(ctx, "ctx");
  NumcArray *a = numc_array_create(ctx, shape, dim, dt, nullptr);
  int fail = !a || check_axes(ctx, a, numc_array_slice(a, &slice), OUT_KINDS);
  numc_ctx_free(ctx);
  return fail;
}

static int test_slices(void) {
  /* axis, start, stop, step */
  static const NumcSlice slices[] = {
      {0, 1, 4, 1},  {0, 0, 5, 2},  {1, 1, 6, 1},  {1, 1, 7, 2},  {1, 2, 3, 1},
      {2, 1, 3, 1},  {2, 0, 4, 2},  {2, 1, 2, 1},  {2, 3, 36, 1}, {2, 1, 40, 2},
      {3, 1, 18, 1}, {3, 3, 36, 1}, {3, 1, 40, 2},
  };
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++)
    for (size_t i = 0; i < sizeof(slices) / sizeof(slices[0]); i++) {
      ASSERT_MSG(check_slice(dt, NUMC_SHAPE(5, 7, 40), slices[i]) == 0, "3D");
      ASSERT_MSG(check_slice(dt, NUMC_SHAPE(5, 7, 4, 40), slices[i]) == 0,
                 "4D");
    }
  return 0;
}

static int test_transposed_4d(void) {
  static const size_t orders[][MAXDIM] = {
      {1, 0, 2, 3}, {0, 2, 1, 3}, {2, 0, 1, 3}, {0, 1, 3, 2}, {3, 2, 1, 0},
  };
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    for (size_t i = 0; i < sizeof(orders) / sizeof(orders[0]); i++) {
      NumcCtx *ctx = numc_ctx_create();
      ASSERT_MSG(ctx, "ctx");
      NumcArray *a =
          numc_array_create(ctx, NUMC_SHAPE(3, 5, 4, 18), dt, nullptr);
      int fail = !a || numc_array_transpose(a, orders[i]) ||
                 check_axes(ctx, a, a, OUT_KINDS);
      numc_ctx_free(ctx);
      ASSERT_MSG(!fail, "transposed");
    }
  }
  return 0;
}

/* The public API makes no array without elements: arena_alloc() refuses 0 bytes
 * and an empty slice is an error. So the header of an array is given a
 * dimension of length 0 here. */
static void empty_dim(NumcArray *a, size_t d) {
  a->shape[d] = a->size = a->capacity = 0;
}

/* True if the dimensions of a other than axis are packed. */
static bool others_packed(const NumcArray *a, size_t axis) {
  size_t expected = a->elem_size;
  for (size_t d = a->dim; d-- > 0;) {
    if (d == axis)
      continue;
    if (a->strides[d] != expected)
      return false;
    expected *= a->shape[d];
  }
  return true;
}

/* Over an empty axis the result is zero, except that a float mean is NaN when
 * the other dimensions are packed. An empty result is not written at all. */
static int check_empty(NumcCtx *ctx, NumcDType dt, const size_t *shape,
                       size_t zero, size_t axis, int keepdim, bool mean) {
  NumcArray *a = numc_array_create(ctx, shape, 3, dt, nullptr);
  ASSERT_MSG(a, "array");
  fill(a, mean, false);
  size_t result[3];
  size_t dim = out_shape(shape, 3, axis, keepdim, result);
  NumcArray *out = numc_array_create(ctx, result, dim, dt, nullptr);
  ASSERT_MSG(out, "out");
  size_t n = out->size, es = out->elem_size;
  char *data = out->data;
  memset(data, SENTINEL, n * es);

  empty_dim(a, zero);
  if (axis != zero)
    empty_dim(out, keepdim || zero < axis ? zero : zero - 1);

  int err = mean ? numc_mean_axis(a, (int)axis, keepdim, out)
                 : numc_sum_axis(a, (int)axis, keepdim, out);
  ASSERT_MSG(err == 0, "reduction failed");

  bool nan = mean && others_packed(a, axis);
  for (size_t i = 0; i < n; i++) {
    if (axis != zero) {
      for (size_t b = 0; b < es; b++)
        ASSERT_MSG(data[i * es + b] == SENTINEL, "empty result was written");
    } else if (nan && dt == NUMC_DTYPE_FLOAT32) {
      float v = ((float *)data)[i];
      ASSERT_MSG(v != v, "float32 mean of nothing is not NaN");
    } else if (nan && dt == NUMC_DTYPE_FLOAT64) {
      double v = ((double *)data)[i];
      ASSERT_MSG(v != v, "float64 mean of nothing is not NaN");
    } else {
      for (size_t b = 0; b < es; b++)
        ASSERT_MSG(data[i * es + b] == 0, "not zero");
    }
  }
  return 0;
}

static int test_empty(void) {
  /* With a dimension of length 1 before it is emptied, the others stay packed.
   * With a longer one they have a gap. */
  static const size_t shapes[][3] = {
      {2, 3, 32}, {2, 1, 32}, {1, 3, 32}, {2, 3, 1}};
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    NumcCtx *ctx = numc_ctx_create();
    ASSERT_MSG(ctx, "ctx");
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
      for (size_t zero = 0; zero < 3; zero++)
        for (size_t axis = 0; axis < 3; axis++)
          for (int keepdim = 0; keepdim < 2; keepdim++)
            for (int mean = 0; mean < 2; mean++)
              ASSERT_MSG_CTX(check_empty(ctx, dt, shapes[s], zero, axis,
                                         keepdim, mean) == 0,
                             "empty", ctx);
    numc_ctx_free(ctx);
  }
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== test_axis_middle ===\n");

  RUN_TEST(test_3d);
  RUN_TEST(test_4d);
  RUN_TEST(test_many_columns);
  RUN_TEST(test_size_1_dimensions);
  RUN_TEST(test_out_views);
  RUN_TEST(test_out_shares_memory);
  RUN_TEST(test_slices);
  RUN_TEST(test_transposed_4d);
  RUN_TEST(test_empty);

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails > 0;
}
