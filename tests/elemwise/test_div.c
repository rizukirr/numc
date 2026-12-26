#include "../helpers.h"

static int test_div_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {20.0f, 30.0f, 40.0f, 50.0f};
  float db[] = {10.0f, 10.0f, 10.0f, 10.0f};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_div(a, b, out);
  ASSERT_MSG(err == 0, "div float32 should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.0f && r[1] == 3.0f && r[2] == 4.0f && r[3] == 5.0f,
             "div float32 results should match");

  numc_ctx_free(ctx);
  return 0;
}

static int test_div_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);

  int32_t da[] = {100, 200, 300, 400};
  int32_t db[] = {10, 20, 30, 40};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_div(a, b, out);
  ASSERT_MSG(err == 0, "div int32 should succeed");

  int32_t *r = (int32_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 10 && r[1] == 10 && r[2] == 10 && r[3] == 10,
             "div int32 results should match");

  numc_ctx_free(ctx);
  return 0;
}

static int test_div_float64(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *out =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT64, nullptr);

  double da[] = {3.0, 6.0, 9.0};
  double db[] = {1.5, 1.5, 1.5};
  numc_array_write(a, da);
  numc_array_write(b, db);

  int err = numc_div(a, b, out);
  ASSERT_MSG(err == 0, "div float64 should succeed");

  double *r = (double *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.0 && r[1] == 4.0 && r[2] == 6.0,
             "div float64 results should match");

  numc_ctx_free(ctx);
  return 0;
}

static int test_div_scalar_inplace(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {10.0f, 20.0f, 30.0f, 40.0f};
  numc_array_write(a, da);

  int err = numc_div_scalar_inplace(a, 10.0);
  ASSERT_MSG(err == 0, "div_scalar_inplace should succeed");

  float *r = (float *)numc_array_data(a);
  ASSERT_MSG(r[0] == 1.0f && r[1] == 2.0f && r[2] == 3.0f && r[3] == 4.0f,
             "div_scalar_inplace results should match");

  numc_ctx_free(ctx);
  return 0;
}

static int test_div_null(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  ASSERT_MSG_CTX(numc_div(nullptr, a, out) != 0, "div NULL a should fail", ctx);
  ASSERT_MSG_CTX(numc_div(a, nullptr, out) != 0, "div NULL b should fail", ctx);
  ASSERT_MSG_CTX(numc_div(a, a, nullptr) != 0, "div NULL out should fail", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_div_dtype_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *b = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT64, nullptr);
  NumcArray *out =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  ASSERT_MSG_CTX(numc_div(a, b, out) != 0,
                 "div with dtype mismatch should fail", ctx);

  numc_ctx_free(ctx);
  return 0;
}

/* -- Exact integer division ---------------------------------------- */

/* Longest array of one case. It is past the 64-element threshold of the
 * 64-bit types and is not a multiple of a vector width. */
#define DIV_N 256

typedef struct {
  NumcDType dtype;
  size_t es;
  bool is_signed;
} IntType;

static const IntType I8 = {NUMC_DTYPE_INT8, 1, true};
static const IntType I16 = {NUMC_DTYPE_INT16, 2, true};
static const IntType I32 = {NUMC_DTYPE_INT32, 4, true};
static const IntType I64 = {NUMC_DTYPE_INT64, 8, true};
static const IntType U8 = {NUMC_DTYPE_UINT8, 1, false};
static const IntType U16 = {NUMC_DTYPE_UINT16, 2, false};
static const IntType U32 = {NUMC_DTYPE_UINT32, 4, false};
static const IntType U64 = {NUMC_DTYPE_UINT64, 8, false};

/* Values are held as 64 bits, truncated or extended to the type. */
static uint64_t wrap(IntType t, uint64_t v) {
  int drop = 64 - 8 * (int)t.es;
  return t.is_signed ? (uint64_t)((int64_t)(v << drop) >> drop)
                     : v << drop >> drop;
}

static uint64_t type_max(IntType t) {
  return UINT64_MAX >> (64 - 8 * t.es + t.is_signed);
}

static uint64_t type_min(IntType t) {
  return t.is_signed ? ~type_max(t) : 0;
}

static uint64_t ref_div(IntType t, uint64_t x, uint64_t d) {
  if (d == 0)
    return 0;
  if (!t.is_signed)
    return x / d;
  if ((int64_t)d == -1 && x == type_min(t))
    return x;
  return (uint64_t)((int64_t)x / (int64_t)d);
}

/* Little-endian, as are all supported targets. */
static void pack(IntType t, void *buf, const uint64_t *v, size_t n) {
  for (size_t i = 0; i < n; i++)
    memcpy((char *)buf + i * t.es, &v[i], t.es);
}

/* True if the scalar API, which takes a double, can carry d. */
static bool fits_double(IntType t, uint64_t d) {
  double v = t.is_signed ? (double)(int64_t)d : (double)d;
  if (t.is_signed)
    return v < 0x1p63 && (int64_t)v == (int64_t)d;
  return v < 0x1p64 && (uint64_t)v == d;
}

typedef enum {
  PLAIN,      /* contiguous */
  WINDOW,     /* column slice: contiguous rows in a strided array */
  STEP,       /* every second column */
  TRANSPOSED, /* transposed view */
  LAYOUTS
} Layout;

static NumcArray *make(NumcCtx *ctx, IntType t, size_t rows, size_t cols,
                       Layout layout, const uint64_t *v) {
  size_t shape[] = {rows, cols};
  if (layout == WINDOW)
    shape[1] = cols + 2;
  if (layout == STEP)
    shape[1] = cols * 2;
  if (layout == TRANSPOSED) {
    shape[0] = cols;
    shape[1] = rows;
  }
  NumcArray *arr = numc_array_create(ctx, shape, 2, t.dtype, nullptr);
  if (layout == WINDOW)
    arr = NUMC_SLICE(arr, .axis = 1, .start = 1, .stop = cols + 1, .step = 1);
  if (layout == STEP)
    arr = NUMC_SLICE(arr, .axis = 1, .start = 0, .stop = cols * 2, .step = 2);
  if (layout == TRANSPOSED) {
    size_t axes[] = {1, 0};
    if (numc_array_transpose(arr, axes) != 0)
      return nullptr;
  }
  uint64_t raw[DIV_N];
  pack(t, raw, v, rows * cols);
  numc_array_write(arr, raw);
  return arr;
}

/* Compare a 2-D array with x[i * xs] / d[i * ds]. */
static int check(IntType t, NumcArray *arr, const uint64_t *x, size_t xs,
                 const uint64_t *d, size_t ds, const char *what) {
  size_t shape[2], strides[2];
  numc_array_shape(arr, shape);
  numc_array_strides(arr, strides);
  for (size_t i = 0; i < shape[0] * shape[1]; i++) {
    const char *p = (const char *)numc_array_data(arr) +
                    (i / shape[1]) * strides[0] + (i % shape[1]) * strides[1];
    uint64_t got = 0;
    memcpy(&got, p, t.es);
    got = wrap(t, got);
    uint64_t want = wrap(t, ref_div(t, x[i * xs], d[i * ds]));
    if (got != want) {
      fprintf(stderr,
              "FAIL: %s: dtype %d, %zux%zu, element %zu: x=%llx d=%llx "
              "got %llx want %llx\n",
              what, (int)t.dtype, shape[0], shape[1], i,
              (unsigned long long)x[i * xs], (unsigned long long)d[i * ds],
              (unsigned long long)got, (unsigned long long)want);
      return 1;
    }
  }
  return 0;
}

/* a / d with d as a scalar, as an array and broadcast. */
static int run_paths(IntType t, size_t rows, size_t cols, Layout layout,
                     const uint64_t *x, uint64_t d) {
  size_t n = rows * cols, one[] = {1};
  uint64_t dv[DIV_N], raw = 0;
  for (size_t i = 0; i < n; i++)
    dv[i] = d;
  pack(t, &raw, &d, 1);

  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = make(ctx, t, rows, cols, layout, x);
  NumcArray *b = make(ctx, t, rows, cols, layout, dv);
  NumcArray *out = make(ctx, t, rows, cols, layout, x);
  NumcArray *s = numc_array_create(ctx, one, 1, t.dtype, &raw);
  int bad = !a || !b || !out;

  if (!bad && fits_double(t, d)) {
    double sd = t.is_signed ? (double)(int64_t)d : (double)d;
    bad |= numc_div_scalar(a, sd, out) != 0 ||
           check(t, out, x, 1, dv, 1, "scalar");
    NumcArray *c = make(ctx, t, rows, cols, layout, x);
    bad |= numc_div_scalar_inplace(c, sd) != 0 ||
           check(t, c, x, 1, dv, 1, "scalar inplace");
  }
  if (!bad) {
    bad |= numc_div(a, b, out) != 0 || check(t, out, x, 1, dv, 1, "array");
    bad |=
        numc_div(a, s, out) != 0 || check(t, out, x, 1, dv, 1, "broadcast b");
    NumcArray *c = make(ctx, t, rows, cols, layout, x);
    bad |= numc_div(c, b, c) != 0 || check(t, c, x, 1, dv, 1, "array inplace");
  }
  numc_ctx_free(ctx);
  return bad;
}

/* One value divided by an array of divisors. */
static int run_broadcast_a(IntType t, size_t rows, size_t cols, Layout layout,
                           uint64_t x, const uint64_t *d) {
  size_t one[] = {1};
  uint64_t raw = 0;
  pack(t, &raw, &x, 1);

  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = numc_array_create(ctx, one, 1, t.dtype, &raw);
  NumcArray *b = make(ctx, t, rows, cols, layout, d);
  NumcArray *out = make(ctx, t, rows, cols, layout, d);
  int bad = !a || !b || !out || numc_div(a, b, out) != 0 ||
            check(t, out, &x, 0, d, 1, "broadcast a");
  numc_ctx_free(ctx);
  return bad;
}

/* Long and short rows, on both sides of the 64-element threshold. */
static const size_t SHAPES[][2] = {{1, 203}, {3, 71}, {5, 7}};

/* Divisors, truncated to the type under test. Negative ones wrap to large
 * values for the unsigned types. */
static size_t divisors(IntType t, uint64_t *d) {
  int bits = 8 * (int)t.es;
  const uint64_t list[] = {
      0,
      1,
      (uint64_t)-1,
      2,
      (uint64_t)-2,
      3,
      (uint64_t)-3,
      7,
      (uint64_t)-7,
      10,
      (uint64_t)-10,
      25,
      641,
      (uint64_t)-641,
      1000003,
      1ULL << (bits - 2),
      0 - (1ULL << (bits - 2)),
      1ULL << (bits - 1),
      type_min(t),
      type_min(t) + 1,
      type_max(t),
      type_max(t) - 1,
      type_max(t) - 1023,
      (1ULL << 32) + 1,
      3ULL << 40,
      0 - (5ULL << 33),
      0x8000000000000800ULL,
      0xfffffffffffff800ULL,
  };
  size_t n = sizeof(list) / sizeof(list[0]);
  for (size_t i = 0; i < n; i++)
    d[i] = wrap(t, list[i]);
  return n;
}

/* Values next to multiples of d and next to the limits, then random ones. */
static void values(IntType t, uint64_t d, uint64_t *x) {
  uint64_t qmax = ref_div(t, type_max(t), d);
  uint64_t qmin = ref_div(t, type_min(t), d);
  const uint64_t k[] = {
      0,    1,        2,    3,        100,          (uint64_t)-1,
      qmax, qmax - 1, qmin, qmin + 1, (uint64_t)-2, (uint64_t)-100};
  const uint64_t edges[] = {0,
                            1,
                            (uint64_t)-1,
                            type_min(t),
                            type_min(t) + 1,
                            type_max(t),
                            type_max(t) - 1};
  size_t n = 0;
  for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++)
    x[n++] = wrap(t, edges[i]);
  for (size_t i = 0; i < sizeof(k) / sizeof(k[0]); i++)
    for (int off = -1; off <= 1; off++)
      x[n++] = wrap(t, k[i] * d + (uint64_t)off);
  uint64_t r = d * 2 + 0x9e3779b97f4a7c15ULL;
  while (n < DIV_N) {
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    x[n] = wrap(t, r >> (n % (8 * t.es)));
    n++;
  }
}

/* MIN / -1 of int32 and int64 has its own tests. */
static bool traps(IntType t, uint64_t x, uint64_t d) {
  return t.is_signed && t.es >= 4 && (int64_t)d == -1 && x == type_min(t);
}

static int test_int_type(IntType t) {
  uint64_t d[32], x[DIV_N], mixed[DIV_N];
  size_t nd = divisors(t, d);

  for (size_t j = 0; j < nd; j++) {
    values(t, d[j], x);
    for (size_t i = 0; i < DIV_N; i++)
      if (traps(t, x[i], d[j]))
        x[i]++;
    for (size_t s = 0; s < sizeof(SHAPES) / sizeof(SHAPES[0]); s++)
      for (Layout l = PLAIN; l < LAYOUTS; l++)
        if (run_paths(t, SHAPES[s][0], SHAPES[s][1], l, x, d[j]))
          return 1;
  }

  for (size_t i = 0; i < DIV_N; i++)
    mixed[i] = d[i % nd];
  const uint64_t xs[] = {type_min(t) + (t.is_signed && t.es >= 4), type_max(t),
                         wrap(t, 1000), wrap(t, (uint64_t)-1000)};
  for (size_t j = 0; j < sizeof(xs) / sizeof(xs[0]); j++)
    for (size_t s = 0; s < sizeof(SHAPES) / sizeof(SHAPES[0]); s++)
      for (Layout l = PLAIN; l < LAYOUTS; l++)
        if (run_broadcast_a(t, SHAPES[s][0], SHAPES[s][1], l, xs[j], mixed))
          return 1;
  return 0;
}

/* Every value by every divisor. */
static int test_all_pairs(IntType t) {
  uint64_t x[DIV_N];
  for (size_t i = 0; i < DIV_N; i++)
    x[i] = wrap(t, i);
  for (size_t d = 0; d < 256; d++)
    if (run_paths(t, 1, DIV_N, PLAIN, x, wrap(t, d)))
      return 1;
  return 0;
}

static int test_min_by_neg1(IntType t) {
  uint64_t x[DIV_N], neg1[DIV_N];
  for (size_t i = 0; i < DIV_N; i++) {
    x[i] = i % 3 ? type_min(t) : wrap(t, i);
    neg1[i] = i % 5 ? (uint64_t)-1 : 0;
  }
  for (size_t s = 0; s < sizeof(SHAPES) / sizeof(SHAPES[0]); s++)
    for (Layout l = PLAIN; l < LAYOUTS; l++)
      if (run_paths(t, SHAPES[s][0], SHAPES[s][1], l, x, (uint64_t)-1) ||
          run_broadcast_a(t, SHAPES[s][0], SHAPES[s][1], l, type_min(t), neg1))
        return 1;
  return 0;
}

static int test_exact_int8(void) {
  return test_int_type(I8) || test_all_pairs(I8);
}
static int test_exact_uint8(void) {
  return test_int_type(U8) || test_all_pairs(U8);
}
static int test_exact_int16(void) {
  return test_int_type(I16);
}
static int test_exact_uint16(void) {
  return test_int_type(U16);
}
static int test_exact_int32(void) {
  return test_int_type(I32);
}
static int test_exact_uint32(void) {
  return test_int_type(U32);
}
static int test_exact_int64(void) {
  return test_int_type(I64);
}
static int test_exact_uint64(void) {
  return test_int_type(U64);
}
static int test_min_by_neg1_int32(void) {
  return test_min_by_neg1(I32);
}
static int test_min_by_neg1_int64(void) {
  return test_min_by_neg1(I64);
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== elemwise/test_div ===\n\n");

  printf("numc_div correctness:\n");
  RUN_TEST(test_div_float32);
  RUN_TEST(test_div_int32);
  RUN_TEST(test_div_float64);

  printf("\nnumc_div_scalar_inplace:\n");
  RUN_TEST(test_div_scalar_inplace);

  printf("\nnumc_div error cases:\n");
  RUN_TEST(test_div_null);
  RUN_TEST(test_div_dtype_mismatch);

  printf("\nexact integer division:\n");
  RUN_TEST(test_exact_int8);
  RUN_TEST(test_exact_uint8);
  RUN_TEST(test_exact_int16);
  RUN_TEST(test_exact_uint16);
  RUN_TEST(test_exact_int32);
  RUN_TEST(test_exact_uint32);
  RUN_TEST(test_exact_int64);
  RUN_TEST(test_exact_uint64);

  printf("\nsmallest value by -1:\n");
  RUN_TEST(test_min_by_neg1_int32);
  RUN_TEST(test_min_by_neg1_int64);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
