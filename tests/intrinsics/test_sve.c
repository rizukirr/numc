/* SVE kernels. Built with numc's own compile options, so it stops compiling if
 * those turn SVE off. Run under several vector lengths. */
#include "../helpers.h"
#include "arch_dispatch.h"

#if !NUMC_HAVE_SVE
#error "SVE was asked for, but the options of the numc target turn it off"
#endif

#include "intrinsics/dot_sve.h"

/* More than four vectors of bytes at 2048 bits, the longest SVE allows. */
#define MAX_LEN (4 * 256 + 3)

/* -- dot_sve.h --------------------------------------------------------------
 */

/* The values are large, so that the integer sums wrap. They are computed modulo
 * 2^64 and cut to the type. */
#define STAMP_DOT_INT(SFX, CT, FN)                                  \
  static int test_dot_##SFX(void) {                                 \
    static CT a[MAX_LEN], b[MAX_LEN];                               \
    for (size_t i = 0; i < MAX_LEN; i++) {                          \
      a[i] = (CT)(i * 2654435761u + 0x7f7b);                        \
      b[i] = (CT)(i * 40503u + 0x80f1);                             \
    }                                                               \
    size_t max = 4 * svcntb() + 3;                                  \
    uint64_t sum = 0;                                               \
    for (size_t n = 1; n <= max; n++) {                             \
      sum += (uint64_t)a[n - 1] * (uint64_t)b[n - 1];               \
      CT got = 0;                                                   \
      FN(a, b, n, &got);                                            \
      ASSERT_MSG(got == (CT)sum, #FN " differs from a plain loop"); \
    }                                                               \
    return 0;                                                       \
  }

/* Small whole numbers, so that every sum is exact. */
#define STAMP_DOT_FLOAT(SFX, CT, FN)                            \
  static int test_dot_##SFX(void) {                             \
    static CT a[MAX_LEN], b[MAX_LEN];                           \
    for (size_t i = 0; i < MAX_LEN; i++) {                      \
      a[i] = (CT)(i % 7 + 1);                                   \
      b[i] = (CT)((int)(i % 5) - 2);                            \
    }                                                           \
    size_t max = 4 * svcntb() + 3;                              \
    CT sum = 0;                                                 \
    for (size_t n = 1; n <= max; n++) {                         \
      sum += a[n - 1] * b[n - 1];                               \
      CT got = 0;                                               \
      FN(a, b, n, &got);                                        \
      ASSERT_MSG(got == sum, #FN " differs from a plain loop"); \
    }                                                           \
    return 0;                                                   \
  }

STAMP_DOT_INT(i8, int8_t, dot_i8_sve)
STAMP_DOT_INT(u8, uint8_t, dot_u8_sve)
STAMP_DOT_INT(i16, int16_t, dot_i16_sve)
STAMP_DOT_INT(u16, uint16_t, dot_u16_sve)
STAMP_DOT_INT(i32, int32_t, dot_i32_sve)
STAMP_DOT_INT(u32, uint32_t, dot_u32_sve)
STAMP_DOT_INT(i64, int64_t, dot_i64_sve)
STAMP_DOT_INT(u64, uint64_t, dot_u64_sve)
STAMP_DOT_FLOAT(f32, float, dot_f32u_sve)
STAMP_DOT_FLOAT(f64, double, dot_f64u_sve)

/* -- min and max ------------------------------------------------------------
 */

/* No element is 0, so a 0 that leaks in from an unused lane is seen. SIGN -1
 * makes every element negative. */
#define STAMP_MINMAX(SFX, CT, DT, SIGN)                                        \
  static int test_minmax_##SFX(void) {                                         \
    const size_t one = 1;                                                      \
    size_t max_len = 4 * svcntb() + 3;                                         \
    for (size_t n = 1; n <= max_len; n += n < 40 ? 1 : 37) {                   \
      NumcCtx *ctx = numc_ctx_create();                                        \
      NumcArray *a = numc_array_create(ctx, &n, 1, DT, nullptr);               \
      NumcArray *lo = numc_array_create(ctx, &one, 1, DT, nullptr);            \
      NumcArray *hi = numc_array_create(ctx, &one, 1, DT, nullptr);            \
      CT *d = (CT *)numc_array_data(a);                                        \
      for (size_t i = 0; i < n; i++)                                           \
        d[i] = (CT)((SIGN) * (int)(10 + i % 90));                              \
      d[n / 2] = (CT)((SIGN) * 5);                                             \
      d[n - 1] = (CT)((SIGN) * 110);                                           \
      CT want_lo = d[0], want_hi = d[0];                                       \
      for (size_t i = 1; i < n; i++) {                                         \
        want_lo = d[i] < want_lo ? d[i] : want_lo;                             \
        want_hi = d[i] > want_hi ? d[i] : want_hi;                             \
      }                                                                        \
      ASSERT_MSG_CTX(numc_min(a, lo) == 0 && numc_max(a, hi) == 0,             \
                     "min and max should succeed", ctx);                       \
      ASSERT_MSG_CTX(*(CT *)numc_array_data(lo) == want_lo, "wrong min", ctx); \
      ASSERT_MSG_CTX(*(CT *)numc_array_data(hi) == want_hi, "wrong max", ctx); \
      numc_ctx_free(ctx);                                                      \
    }                                                                          \
    return 0;                                                                  \
  }

STAMP_MINMAX(i8, int8_t, NUMC_DTYPE_INT8, 1)
STAMP_MINMAX(i16, int16_t, NUMC_DTYPE_INT16, 1)
STAMP_MINMAX(i32, int32_t, NUMC_DTYPE_INT32, 1)
STAMP_MINMAX(i64, int64_t, NUMC_DTYPE_INT64, 1)
STAMP_MINMAX(u8, uint8_t, NUMC_DTYPE_UINT8, 1)
STAMP_MINMAX(u16, uint16_t, NUMC_DTYPE_UINT16, 1)
STAMP_MINMAX(u32, uint32_t, NUMC_DTYPE_UINT32, 1)
STAMP_MINMAX(u64, uint64_t, NUMC_DTYPE_UINT64, 1)
STAMP_MINMAX(neg_i8, int8_t, NUMC_DTYPE_INT8, -1)
STAMP_MINMAX(neg_i16, int16_t, NUMC_DTYPE_INT16, -1)
STAMP_MINMAX(neg_i32, int32_t, NUMC_DTYPE_INT32, -1)
STAMP_MINMAX(neg_i64, int64_t, NUMC_DTYPE_INT64, -1)

/* -- comparisons ------------------------------------------------------------
 */

/* The result has a guard byte on each side of it. */
#define STAMP_COMPARE(SFX, CT, DT)                                             \
  static int test_compare_##SFX(void) {                                        \
    int (*ops[])(const NumcArray *, const NumcArray *,                         \
                 NumcArray *) = {numc_eq, numc_gt, numc_lt, numc_ge, numc_le}; \
    int (*sc_ops[])(const NumcArray *, double, NumcArray *) = {                \
        numc_eq_scalar, numc_gt_scalar, numc_lt_scalar, numc_ge_scalar,        \
        numc_le_scalar};                                                       \
    size_t max_len = 4 * svcntb() / sizeof(CT) + 3;                            \
    for (size_t n = 1; n <= max_len; n++) {                                    \
      NumcCtx *ctx = numc_ctx_create();                                        \
      size_t padded = n + 2;                                                   \
      NumcArray *a = numc_array_create(ctx, &n, 1, DT, nullptr);               \
      NumcArray *b = numc_array_create(ctx, &n, 1, DT, nullptr);               \
      NumcArray *whole =                                                       \
          numc_array_create(ctx, &padded, 1, NUMC_DTYPE_UINT8, nullptr);       \
      NumcArray *out =                                                         \
          NUMC_SLICE(whole, .axis = 0, .start = 1, .stop = n + 1, .step = 1);  \
      CT *x = (CT *)numc_array_data(a), *y = (CT *)numc_array_data(b);         \
      for (size_t i = 0; i < n; i++) {                                         \
        x[i] = (CT)(i % 7 + 1);                                                \
        y[i] = (CT)(i % 5 + 2);                                                \
      }                                                                        \
      uint8_t *r = (uint8_t *)numc_array_data(whole);                          \
      for (int op = 0; op < 5; op++) {                                         \
        for (int scalar = 0; scalar < 2; scalar++) {                           \
          memset(r, 0xAA, padded);                                             \
          int err = scalar ? sc_ops[op](a, 4, out) : ops[op](a, b, out);       \
          ASSERT_MSG_CTX(err == 0, "comparison should succeed", ctx);          \
          for (size_t i = 0; i < n; i++) {                                     \
            CT u = x[i], v = scalar ? (CT)4 : y[i];                            \
            bool want[] = {u == v, u > v, u < v, u >= v, u <= v};              \
            ASSERT_MSG_CTX(r[i + 1] == want[op], "wrong comparison", ctx);     \
          }                                                                    \
          ASSERT_MSG_CTX(r[0] == 0xAA && r[n + 1] == 0xAA,                     \
                         "comparison wrote outside the result", ctx);          \
        }                                                                      \
      }                                                                        \
      numc_ctx_free(ctx);                                                      \
    }                                                                          \
    return 0;                                                                  \
  }

STAMP_COMPARE(i16, int16_t, NUMC_DTYPE_INT16)
STAMP_COMPARE(i32, int32_t, NUMC_DTYPE_INT32)
STAMP_COMPARE(i64, int64_t, NUMC_DTYPE_INT64)
STAMP_COMPARE(u16, uint16_t, NUMC_DTYPE_UINT16)
STAMP_COMPARE(u32, uint32_t, NUMC_DTYPE_UINT32)
STAMP_COMPARE(u64, uint64_t, NUMC_DTYPE_UINT64)
STAMP_COMPARE(f32, float, NUMC_DTYPE_FLOAT32)
STAMP_COMPARE(f64, double, NUMC_DTYPE_FLOAT64)

/* -- matmul -----------------------------------------------------------------
 */

/* Set element i to v, a small whole number that fits every type. */
static void store(void *data, NumcDType dt, size_t i, int v) {
  if (dt == NUMC_DTYPE_FLOAT32)
    ((float *)data)[i] = (float)v;
  else if (dt == NUMC_DTYPE_FLOAT64)
    ((double *)data)[i] = v;
  else /* little endian: the low byte holds v, the others stay 0 */
    ((uint8_t *)data)[i * numc_dtype_size(dt)] = (uint8_t)v;
}

/* Multiply M x K by K x N into a view with a guard row and column on each side,
 * and compare with numc_matmul_naive. All values are small whole numbers, so
 * float results are exact. */
static int matmul_case(NumcDType dt, size_t m, size_t k, size_t n) {
  NumcCtx *ctx = numc_ctx_create();
  size_t sa[] = {m, k}, sb[] = {k, n}, so[] = {m, n}, sw[] = {m + 2, n + 2};
  NumcArray *a = numc_array_create(ctx, sa, 2, dt, nullptr);
  NumcArray *b = numc_array_create(ctx, sb, 2, dt, nullptr);
  for (size_t i = 0; i < m * k; i++)
    store(numc_array_data(a), dt, i, (int)(i % 5));
  for (size_t i = 0; i < k * n; i++)
    store(numc_array_data(b), dt, i, (int)(i % 3 + 1));

  NumcArray *want = numc_array_create(ctx, so, 2, dt, nullptr);
  NumcArray *whole = numc_array_create(ctx, sw, 2, dt, nullptr);
  size_t elem = numc_dtype_size(dt), bytes = (m + 2) * (n + 2) * elem;
  unsigned char *w = numc_array_data(whole);
  memset(w, 0x5A, bytes);
  NumcArray *rows =
      NUMC_SLICE(whole, .axis = 0, .start = 1, .stop = m + 1, .step = 1);
  NumcArray *out =
      NUMC_SLICE(rows, .axis = 1, .start = 1, .stop = n + 1, .step = 1);
  ASSERT_MSG_CTX(numc_matmul_naive(a, b, want) == 0, "naive should succeed",
                 ctx);
  ASSERT_MSG_CTX(numc_matmul(a, b, out) == 0, "matmul should succeed", ctx);

  const unsigned char *ref = numc_array_data(want);
  for (size_t i = 0; i < m + 2; i++) {
    for (size_t j = 0; j < n + 2; j++) {
      const unsigned char *p = w + (i * (n + 2) + j) * elem;
      if (i >= 1 && i <= m && j >= 1 && j <= n) {
        ASSERT_MSG_CTX(!memcmp(p, ref + ((i - 1) * n + j - 1) * elem, elem),
                       "wrong matmul result", ctx);
      } else {
        for (size_t byte = 0; byte < elem; byte++)
          ASSERT_MSG_CTX(p[byte] == 0x5A, "matmul wrote outside the result",
                         ctx);
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

/* Row ends shorter than a vector, between one and two, and longer. */
static int test_matmul_small(void) {
  for (int dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++) {
    size_t vl = svcntb() / numc_dtype_size((NumcDType)dt);
    const size_t ns[] = {1, 3, vl - 1, vl, vl + 1, 2 * vl, 3 * vl + 1};
    const size_t ms[] = {1, 6, 13};
    for (size_t i = 0; i < sizeof ns / sizeof *ns; i++)
      for (size_t j = 0; j < sizeof ms / sizeof *ms; j++)
        if (ns[i] && matmul_case((NumcDType)dt, ms[j], 9, ns[i]))
          return 1;
  }
  return 0;
}

/* Large enough for the packed float kernels. The last panel of B is wider than
 * one vector. */
static int test_matmul_packed(void) {
  const NumcDType dts[] = {NUMC_DTYPE_FLOAT32, NUMC_DTYPE_FLOAT64};
  for (size_t i = 0; i < 2; i++) {
    size_t vl = svcntb() / numc_dtype_size(dts[i]);
    size_t nr = 2 * vl;
    size_t n = (100 / nr + 1) * nr + vl + 1;
    if (matmul_case(dts[i], 97, 101, n) || matmul_case(dts[i], 31, 300, n))
      return 1;
  }
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== intrinsics/test_sve (%zu-bit vectors) ===\n\n",
         (size_t)svcntb() * 8);

  printf("dot_sve.h:\n");
  RUN_TEST(test_dot_i8);
  RUN_TEST(test_dot_u8);
  RUN_TEST(test_dot_i16);
  RUN_TEST(test_dot_u16);
  RUN_TEST(test_dot_i32);
  RUN_TEST(test_dot_u32);
  RUN_TEST(test_dot_i64);
  RUN_TEST(test_dot_u64);
  RUN_TEST(test_dot_f32);
  RUN_TEST(test_dot_f64);

  printf("\nmin and max:\n");
  RUN_TEST(test_minmax_i8);
  RUN_TEST(test_minmax_i16);
  RUN_TEST(test_minmax_i32);
  RUN_TEST(test_minmax_i64);
  RUN_TEST(test_minmax_u8);
  RUN_TEST(test_minmax_u16);
  RUN_TEST(test_minmax_u32);
  RUN_TEST(test_minmax_u64);
  RUN_TEST(test_minmax_neg_i8);
  RUN_TEST(test_minmax_neg_i16);
  RUN_TEST(test_minmax_neg_i32);
  RUN_TEST(test_minmax_neg_i64);

  printf("\ncomparisons:\n");
  RUN_TEST(test_compare_i16);
  RUN_TEST(test_compare_i32);
  RUN_TEST(test_compare_i64);
  RUN_TEST(test_compare_u16);
  RUN_TEST(test_compare_u32);
  RUN_TEST(test_compare_u64);
  RUN_TEST(test_compare_f32);
  RUN_TEST(test_compare_f64);

  printf("\nmatmul:\n");
  RUN_TEST(test_matmul_small);
  RUN_TEST(test_matmul_packed);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
