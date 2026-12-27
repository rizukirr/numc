/*
 * Full reductions of views give the result of a contiguous copy and allocate
 * nothing.
 *
 * The aligned_alloc defined here replaces the C library one, which is what
 * numc_malloc() calls, so the test can refuse allocations.
 */

#include "../helpers.h"
#include "internal.h"
#include <math.h>
#include <stdlib.h>

static bool refuse_alloc = false;
static int refused = 0;

void *aligned_alloc(size_t alignment, size_t size) {
  if (refuse_alloc) {
    refused++;
    return nullptr;
  }
  if (alignment < sizeof(void *))
    alignment = sizeof(void *);
  void *p = nullptr;
  return posix_memalign(&p, alignment, size) ? nullptr : p;
}

typedef int (*Reduce)(const NumcArray *, NumcArray *);

enum { SUM, MEAN, MAX, MIN, ARGMAX, ARGMIN, NOPS };
static const Reduce ops[NOPS] = {numc_sum, numc_mean,   numc_max,
                                 numc_min, numc_argmax, numc_argmin};
static const char *op_names[NOPS] = {"sum", "mean",   "max",
                                     "min", "argmax", "argmin"};

static NumcDType out_dtype(int op, NumcDType dt) {
  return op >= ARGMAX ? NUMC_DTYPE_INT64 : dt;
}

/* Runs op on a view with every allocation refused and checks that neither the
 * heap nor the arena was asked. The 8 bytes of the result go into value. */
static int reduce_view(NumcCtx *ctx, int op, const NumcArray *view,
                       uint64_t *value) {
  size_t one = 1;
  NumcDType dt = out_dtype(op, numc_array_dtype(view));
  NumcArray *out = numc_array_create(ctx, &one, 1, dt, nullptr);
  ASSERT_MSG(out, "out");
  memset(numc_array_data(out), 0x5a, numc_array_elem_size(out));

  NumcCheckpoint before = numc_ctx_checkpoint(ctx);
  refused = 0;
  refuse_alloc = true;
  int err = ops[op](view, out);
  refuse_alloc = false;
  NumcCheckpoint after = numc_ctx_checkpoint(ctx);

  ASSERT_MSG(err == 0, "reduction of a view failed");
  ASSERT_MSG(refused == 0, "reduction of a view allocated on the heap");
  ASSERT_MSG(before._block == after._block && before._index == after._index,
             "reduction of a view used the arena");
  *value = 0;
  memcpy(value, numc_array_data(out), numc_array_elem_size(out));
  return 0;
}

static bool same_value(int op, NumcDType dt, const uint64_t *got,
                       const uint64_t *want) {
  if (op >= ARGMAX || (dt != NUMC_DTYPE_FLOAT32 && dt != NUMC_DTYPE_FLOAT64))
    return *got == *want;
  double g, w;
  if (dt == NUMC_DTYPE_FLOAT32) {
    float fg, fw;
    memcpy(&fg, got, sizeof(fg));
    memcpy(&fw, want, sizeof(fw));
    g = fg, w = fw;
  } else {
    memcpy(&g, got, sizeof(g));
    memcpy(&w, want, sizeof(w));
  }
  if (g == w)
    return true;
  double tol = dt == NUMC_DTYPE_FLOAT32 ? 1e-6 : 1e-14;
  return (op == SUM || op == MEAN) && fabs(g - w) <= tol * fabs(w);
}

/* All 6 functions on the view against its contiguous copy. */
static int check_view(NumcCtx *ctx, NumcArray *view, const char *what,
                      int first_op) {
  ASSERT_MSG(view, "view");
  ASSERT_MSG(!numc_array_is_contiguous(view), "not a view");
  NumcArray *copy = numc_array_copy(view);
  ASSERT_MSG(copy && numc_array_is_contiguous(copy), "copy");
  NumcDType dt = numc_array_dtype(view);

  for (int op = first_op; op < NOPS; op++) {
    size_t one = 1;
    NumcArray *ref =
        numc_array_create(ctx, &one, 1, out_dtype(op, dt), nullptr);
    ASSERT_MSG(ref && ops[op](copy, ref) == 0, "reduction of the copy");
    uint64_t want = 0, got;
    memcpy(&want, numc_array_data(ref), numc_array_elem_size(ref));
    ASSERT_MSG(reduce_view(ctx, op, view, &got) == 0, what);
    if (!same_value(op, dt, &got, &want)) {
      fprintf(stderr, "%s %s dtype %d differs from the copy\n", what,
              op_names[op], (int)dt);
      return 1;
    }
  }
  return 0;
}

/* Positive values from 1 to 101 that vary with the position. */
static void fill(NumcArray *a) {
  char *data = numc_array_data(a);
  for (size_t i = 0; i < numc_array_size(a); i++) {
    uint32_t v = (uint32_t)(i * 2654435761U) >> 16;
    v = v % 101 + 1;
    switch (numc_array_dtype(a)) {
#define CASE(TE, CT)         \
  case TE:                   \
    ((CT *)data)[i] = (CT)v; \
    break;
      GENERATE_NUMC_TYPES(CASE)
#undef CASE
    }
  }
}

static NumcArray *filled(NumcCtx *ctx, const size_t *shape, size_t dim,
                         NumcDType dt) {
  NumcArray *a = numc_array_create(ctx, shape, dim, dt, nullptr);
  if (a)
    fill(a);
  return a;
}

static NumcArray *transposed(NumcArray *a, const size_t *axes) {
  return a && numc_array_transpose(a, axes) == 0 ? a : nullptr;
}

/* Each view kind builds its view of one dtype. */
typedef NumcArray *(*MakeView)(NumcCtx *, NumcDType);

#define SLICE_VIEW(NAME, ROWS, COLS, ...)                   \
  static NumcArray *NAME(NumcCtx *ctx, NumcDType dt) {      \
    NumcArray *a = filled(ctx, NUMC_SHAPE(ROWS, COLS), dt); \
    return a ? NUMC_SLICE(a, __VA_ARGS__) : nullptr;        \
  }

/* Short rows, packed into the block. */
SLICE_VIEW(columns, 137, 53, .axis = 1, .start = 3, .stop = 40)
/* One column, which leaves a single strided run. */
SLICE_VIEW(one_column, 3000, 5, .axis = 1, .start = 2, .stop = 3)
/* Rows longer than the 8 KB block for every dtype, used as they are. */
SLICE_VIEW(long_rows, 3, 10001, .axis = 1, .start = 0, .stop = 10000)
/* Rows longer than the block that have to be split across blocks. */
SLICE_VIEW(long_stepped_rows, 3, 40000, .axis = 1, .start = 1, .step = 2)
/* More than 1 MB in rows used as they are. */
SLICE_VIEW(large_rows, 600, 2001, .axis = 1, .start = 1, .stop = 2001)

static NumcArray *stepped_1d(NumcCtx *ctx, NumcDType dt) {
  NumcArray *a = filled(ctx, NUMC_SHAPE(20000), dt);
  return a ? NUMC_SLICE(a, .axis = 0, .start = 1, .step = 3) : nullptr;
}

/* Starts at element 1 and uses every second one. */
static NumcArray *odd_start(NumcCtx *ctx, NumcDType dt) {
  NumcArray *a = filled(ctx, NUMC_SHAPE(7001), dt);
  return a ? NUMC_SLICE(a, .axis = 0, .start = 1, .step = 2) : nullptr;
}

/* Starts at element 1 with long rows. */
static NumcArray *odd_start_rows(NumcCtx *ctx, NumcDType dt) {
  NumcArray *a = filled(ctx, NUMC_SHAPE(5, 2001), dt);
  return a ? NUMC_SLICE(a, .axis = 1, .start = 1, .stop = 2000) : nullptr;
}

static NumcArray *transposed_2d(NumcCtx *ctx, NumcDType dt) {
  size_t axes[] = {1, 0};
  return transposed(filled(ctx, NUMC_SHAPE(71, 113), dt), axes);
}

/* More than 1 MB, gathered. */
static NumcArray *large_transposed(NumcCtx *ctx, NumcDType dt) {
  size_t axes[] = {1, 0};
  return transposed(filled(ctx, NUMC_SHAPE(1100, 1001), dt), axes);
}

static NumcArray *permuted_3d(NumcCtx *ctx, NumcDType dt) {
  size_t axes[] = {2, 0, 1};
  return transposed(filled(ctx, NUMC_SHAPE(13, 17, 19), dt), axes);
}

/* The last axis stays last, so the rows are packed runs. */
static NumcArray *permuted_3d_rows(NumcCtx *ctx, NumcDType dt) {
  size_t axes[] = {1, 0, 2};
  return transposed(filled(ctx, NUMC_SHAPE(7, 5, 1500), dt), axes);
}

static NumcArray *rank_10(NumcCtx *ctx, NumcDType dt) {
  size_t axes[] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
  return transposed(filled(ctx, NUMC_SHAPE(2, 3, 2, 2, 3, 2, 2, 2, 2, 3), dt),
                    axes);
}

static const struct {
  const char *name;
  MakeView make;
} views[] = {
#define VIEW(NAME) {#NAME, NAME}
    VIEW(columns),           VIEW(one_column),     VIEW(long_rows),
    VIEW(long_stepped_rows), VIEW(large_rows),     VIEW(stepped_1d),
    VIEW(odd_start),         VIEW(odd_start_rows), VIEW(transposed_2d),
    VIEW(large_transposed),  VIEW(permuted_3d),    VIEW(permuted_3d_rows),
    VIEW(rank_10),
#undef VIEW
};

static int test_views_match_copies(void) {
  for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) {
    for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
      NumcCtx *ctx = numc_ctx_create();
      ASSERT_MSG(ctx, "ctx");
      int fail = check_view(ctx, views[i].make(ctx, dt), views[i].name, SUM);
      numc_ctx_free(ctx);
      if (fail)
        return 1;
    }
  }
  return 0;
}

/* A float view of rows x cols in logical order, over a (cols, rows) array
 * that is then transposed. at() is the element at a logical index. */
typedef struct {
  NumcArray *view;
  float *data;
  size_t rows, cols;
} Grid;

static Grid grid(NumcCtx *ctx, size_t rows, size_t cols) {
  size_t axes[] = {1, 0};
  NumcArray *a = filled(ctx, NUMC_SHAPE(cols, rows), NUMC_DTYPE_FLOAT32);
  Grid g = {transposed(a, axes), nullptr, rows, cols};
  if (g.view)
    g.data = numc_array_data(g.view);
  return g;
}

static float *at(Grid g, size_t i) {
  return &g.data[i % g.cols * g.rows + i / g.cols];
}

static int expect_index(NumcCtx *ctx, int op, const NumcArray *view,
                        size_t index) {
  uint64_t got;
  ASSERT_MSG(reduce_view(ctx, op, view, &got) == 0, "reduction");
  ASSERT_MSG(got == index, "not the first index of the extreme");
  return 0;
}

/* Blocks hold 2048 floats. */
static int test_first_of_equal_extremes(void) {
  /* In one block, in later blocks, and only in a later block. */
  static const size_t places[][3] = {
      {5, 6, 2000}, {100, 2048, 9000}, {2047, 2048, 4096}, {7000, 7001, 20000}};
  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG(ctx, "ctx");
  for (size_t k = 0; k < sizeof(places) / sizeof(places[0]); k++) {
    Grid g = grid(ctx, 150, 140);
    ASSERT_MSG(g.view, "view");
    for (int i = 0; i < 3; i++)
      *at(g, places[k][i]) = 1000.0F;
    ASSERT_MSG(expect_index(ctx, ARGMAX, g.view, places[k][0]) == 0, "argmax");
    for (int i = 0; i < 3; i++)
      *at(g, places[k][i]) = -1000.0F;
    ASSERT_MSG(expect_index(ctx, ARGMIN, g.view, places[k][0]) == 0, "argmin");
  }

  /* Rows of 8000 bytes, which are pieces by themselves. NaN leads the first. */
  NumcArray *a = filled(ctx, NUMC_SHAPE(9, 2001), NUMC_DTYPE_FLOAT32);
  ASSERT_MSG(a, "array");
  float *data = numc_array_data(a);
  data[0] = NAN;
  data[3 * 2001 + 17] = data[3 * 2001 + 900] = data[8 * 2001] = 1000.0F;
  data[5 * 2001 + 4] = data[7 * 2001 + 4] = -1000.0F;
  NumcArray *rows = NUMC_SLICE(a, .axis = 1, .start = 0, .stop = 2000);
  ASSERT_MSG(rows, "slice");
  ASSERT_MSG(expect_index(ctx, ARGMAX, rows, 3 * 2000 + 17) == 0, "argmax");
  ASSERT_MSG(expect_index(ctx, ARGMIN, rows, 5 * 2000 + 4) == 0, "argmin");
  numc_ctx_free(ctx);
  return 0;
}

/* max, min, argmax and argmin of NaN and infinity agree with the copy. sum and
 * mean are left out, NaN does not compare equal. */
static int test_nan_and_infinity(void) {
  enum { N = 150 * 140 };
  for (int kind = 0; kind < 8; kind++) {
    NumcCtx *ctx = numc_ctx_create();
    ASSERT_MSG(ctx, "ctx");
    Grid g = grid(ctx, 150, 140);
    ASSERT_MSG(g.view, "view");
    for (size_t i = 0; i < N; i++) {
      float *p = at(g, i);
      switch (kind) {
      case 0: /* NaN here and there */
        if (i % 97 == 0)
          *p = NAN;
        break;
      case 1: /* both infinities, several times */
        if (i % 3001 == 2999)
          *p = INFINITY;
        if (i % 2003 == 2001)
          *p = -INFINITY;
        break;
      case 2:
        *p = NAN;
        break;
      case 3:
        *p = -INFINITY;
        break;
      case 4:
        *p = INFINITY;
        break;
      case 5: /* NaN first, then only -infinity */
        *p = i < 5000 ? NAN : -INFINITY;
        break;
      case 6: /* NaN first, then only +infinity */
        *p = i < 5000 ? NAN : INFINITY;
        break;
      default: /* a whole first block of NaN */
        if (i < 4096)
          *p = NAN;
        break;
      }
    }
    int fail = check_view(ctx, g.view, "nan and infinity", MAX);
    numc_ctx_free(ctx);
    if (fail)
      return 1;
  }
  return 0;
}

/* Mean of a transposed (rows, cols) array that holds x at even positions and y
 * at odd ones. */
static int expect_mean(NumcCtx *ctx, NumcDType dt, const void *x, const void *y,
                       const void *mean, size_t rows, size_t cols) {
  size_t axes[] = {1, 0};
  NumcArray *a = numc_array_create(ctx, NUMC_SHAPE(rows, cols), dt, x);
  ASSERT_MSG(a, "array");
  size_t es = numc_array_elem_size(a);
  char *data = numc_array_data(a);
  for (size_t i = 1; i < numc_array_size(a); i += 2)
    memcpy(data + i * es, y, es);
  ASSERT_MSG(transposed(a, axes), "transpose");

  uint64_t got;
  ASSERT_MSG(reduce_view(ctx, MEAN, a, &got) == 0, "mean");
  if (memcmp(&got, mean, es) != 0) {
    fprintf(stderr, "mean of dtype %d is not exact\n", (int)dt);
    return 1;
  }
  return 0;
}

/* x and y are the largest or smallest values of the type. The sums of 64-bit
 * types pass 64 bits after two elements. */
#define STAMP_LIMITS(NAME, TE, CT, LO, HI)                                    \
  static int NAME(NumcCtx *ctx) {                                             \
    const CT lo = (LO), hi = (HI), below = (CT)((HI) - 1),                    \
             mid = (CT)(((CT)(LO) + (CT)(HI)) / 2);                           \
    ASSERT_MSG(expect_mean(ctx, TE, &hi, &hi, &hi, 700, 302) == 0, "max");    \
    ASSERT_MSG(expect_mean(ctx, TE, &lo, &lo, &lo, 700, 302) == 0, "min");    \
    /* half a step below the max, truncated toward zero */                    \
    ASSERT_MSG(expect_mean(ctx, TE, &hi, &below, &below, 700, 302) == 0,      \
               "truncation");                                                 \
    ASSERT_MSG(expect_mean(ctx, TE, &lo, &hi, &mid, 700, 302) == 0, "mixed"); \
    return 0;                                                                 \
  }
STAMP_LIMITS(limits_i8, NUMC_DTYPE_INT8, int8_t, INT8_MIN, INT8_MAX)
STAMP_LIMITS(limits_i16, NUMC_DTYPE_INT16, int16_t, INT16_MIN, INT16_MAX)
STAMP_LIMITS(limits_i32, NUMC_DTYPE_INT32, int32_t, INT32_MIN, INT32_MAX)
STAMP_LIMITS(limits_i64, NUMC_DTYPE_INT64, int64_t, INT64_MIN, INT64_MAX)
STAMP_LIMITS(limits_u8, NUMC_DTYPE_UINT8, uint8_t, 0, UINT8_MAX)
STAMP_LIMITS(limits_u16, NUMC_DTYPE_UINT16, uint16_t, 0, UINT16_MAX)
STAMP_LIMITS(limits_u32, NUMC_DTYPE_UINT32, uint32_t, 0, UINT32_MAX)
STAMP_LIMITS(limits_u64, NUMC_DTYPE_UINT64, uint64_t, 0, UINT64_MAX)

static int test_integer_means_are_exact(void) {
  int (*const checks[])(NumcCtx *) = {limits_i8,  limits_i16, limits_i32,
                                      limits_i64, limits_u8,  limits_u16,
                                      limits_u32, limits_u64};
  for (size_t i = 0; i < sizeof(checks) / sizeof(checks[0]); i++) {
    NumcCtx *ctx = numc_ctx_create();
    ASSERT_MSG(ctx, "ctx");
    int fail = checks[i](ctx);
    numc_ctx_free(ctx);
    if (fail)
      return 1;
  }
  return 0;
}

/* The public API makes no array without elements, arena_alloc() refuses 0
 * bytes, so the shape of a (1, 3) array is set to (0, 3) here. */
static NumcArray *no_elements(NumcCtx *ctx, NumcDType dt) {
  NumcArray *a = numc_array_create(ctx, NUMC_SHAPE(1, 3), dt, nullptr);
  if (a)
    a->shape[0] = a->size = a->capacity = 0;
  return a;
}

static int test_empty_view(void) {
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    NumcCtx *ctx = numc_ctx_create();
    ASSERT_MSG(ctx, "ctx");
    size_t axes[] = {1, 0};
    NumcArray *empty = no_elements(ctx, dt);
    NumcArray *view = no_elements(ctx, dt);
    ASSERT_MSG(empty && view && transposed(view, axes), "arrays");
    ASSERT_MSG(numc_array_is_contiguous(empty), "not contiguous");
    ASSERT_MSG(!numc_array_is_contiguous(view), "not a view");
    for (int op = 0; op < NOPS; op++) {
      size_t one = 1;
      NumcArray *ref =
          numc_array_create(ctx, &one, 1, out_dtype(op, dt), nullptr);
      ASSERT_MSG(ref && ops[op](empty, ref) == 0, "empty array");
      uint64_t want = 0, got;
      memcpy(&want, numc_array_data(ref), numc_array_elem_size(ref));
      ASSERT_MSG(reduce_view(ctx, op, view, &got) == 0, "empty view");
      ASSERT_MSG(got == want, "empty view differs from empty array");
    }
    numc_ctx_free(ctx);
  }
  return 0;
}

static int test_replacement_is_in_use(void) {
  refused = 0;
  refuse_alloc = true;
  NumcCtx *ctx = numc_ctx_create();
  refuse_alloc = false;
  numc_ctx_free(ctx);
  ASSERT_MSG(!ctx && refused, "aligned_alloc is not replaced");
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== test_reduce_views ===\n");

  RUN_TEST(test_replacement_is_in_use);
  if (fails)
    return 1;
  RUN_TEST(test_views_match_copies);
  RUN_TEST(test_first_of_equal_extremes);
  RUN_TEST(test_nan_and_infinity);
  RUN_TEST(test_integer_means_are_exact);
  RUN_TEST(test_empty_view);

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails > 0;
}
