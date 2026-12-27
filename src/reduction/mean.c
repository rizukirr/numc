#include "dispatch.h"
#include "fused.h"
#include "helpers.h"
#include "numc/dtype.h"
#include <numc/math.h>
#include <string.h>

/* -- Integer means: exact sums from split lanes ---------------------
 *
 * A sum in the element type wraps, and widening every element costs most of the
 * vector width. So rows are added in unsigned lanes of L bits, twice: w adds
 * the whole lane and is left to wrap, h adds its upper half. Modulo 2^L,
 * w == (upper sum << L/2) + lower sum, so w - (h << L/2) is the lower sum. It
 * is exact while the lower sum is below 2^L, and h is exact while the upper sum
 * fits L bits. Both hold for 2^(L/2) rows, so longer inputs are flushed into
 * wider totals in blocks.
 *
 * int8 and uint8 put two elements in a 16-bit lane, one in each half. int16 and
 * int32 take the upper half with an arithmetic shift. int8 and int64 flip sign
 * bits to make the halves unsigned and subtract that bias from the sum: int8
 * needs an unsigned low byte, and AVX2 has no 64-bit arithmetic shift.
 */

/* Shifts and flips below act on lanes that C promotes to int, and the
 * arithmetic shift of a signed half is intended. */
// NOLINTBEGIN(bugprone-signed-bitwise)

/* Full means of fewer elements use a plain loop, which is faster there. */
static constexpr size_t NUMC_MEAN_SPLIT_MIN = 256;

/* Full means add contiguous data as rows of this many bytes. */
static constexpr size_t NUMC_MEAN_ROW = 64;
/* Twice that for 64-bit types: clang leaves a loop over 8 lanes scalar. */
static constexpr size_t NUMC_MEAN_ROW64 = 128;

/* Axis means handle this many column lanes at a time, on the stack. */
static constexpr size_t NUMC_MEAN_CHUNK = 1024;

/* Rows per block. 16-bit lanes hold at most 2^8. 32-bit lanes could hold 2^16,
 * but 2^15 also keeps both halves inside int32, which converts to double in
 * vector registers. 64-bit lanes hold 2^32. */
static constexpr size_t NUMC_MEAN_BLOCK16 = 256;
static constexpr size_t NUMC_MEAN_BLOCK32 = 32768;
static constexpr size_t NUMC_MEAN_BLOCK64 = (size_t)1 << 31;

/* Adds nlanes lanes of nrows rows into w and h. Lanes are read with memcpy
 * because a view can start at an odd byte. */
#define STAMP_ROWS(TE, L, SL, FLIP)                                    \
  static inline L _lane_##TE(const char *p, size_t j) {                \
    L v;                                                               \
    memcpy(&v, p + j * sizeof(L), sizeof(L));                          \
    return (L)(v ^ (L)(FLIP));                                         \
  }                                                                    \
  static inline __attribute__((always_inline)) void _rows_##TE(        \
      const char *a, intptr_t row_stride, size_t nrows, L *restrict w, \
      L *restrict h, size_t nlanes) {                                  \
    constexpr int half = sizeof(L) * 4;                                \
    size_t r = 0;                                                      \
    for (; r + 4 <= nrows; r += 4) {                                   \
      const char *p = a + (intptr_t)r * row_stride;                    \
      NUMC_LOOP_SIMD                                                   \
      for (size_t j = 0; j < nlanes; j++) {                            \
        L x0 = _lane_##TE(p, j);                                       \
        L x1 = _lane_##TE(p + row_stride, j);                          \
        L x2 = _lane_##TE(p + 2 * row_stride, j);                      \
        L x3 = _lane_##TE(p + 3 * row_stride, j);                      \
        w[j] = (L)(w[j] + x0 + x1 + x2 + x3);                          \
        h[j] = (L)(h[j] + ((SL)x0 >> half) + ((SL)x1 >> half) +        \
                   ((SL)x2 >> half) + ((SL)x3 >> half));               \
      }                                                                \
    }                                                                  \
    for (; r < nrows; r++) {                                           \
      const char *p = a + (intptr_t)r * row_stride;                    \
      NUMC_LOOP_SIMD                                                   \
      for (size_t j = 0; j < nlanes; j++) {                            \
        L x = _lane_##TE(p, j);                                        \
        w[j] = (L)(w[j] + x);                                          \
        h[j] = (L)(h[j] + ((SL)x >> half));                            \
      }                                                                \
    }                                                                  \
  }

STAMP_ROWS(NUMC_DTYPE_INT8, uint16_t, uint16_t, 0x8080)
STAMP_ROWS(NUMC_DTYPE_UINT8, uint16_t, uint16_t, 0)
STAMP_ROWS(NUMC_DTYPE_INT16, uint16_t, int16_t, 0)
STAMP_ROWS(NUMC_DTYPE_UINT16, uint16_t, uint16_t, 0)
STAMP_ROWS(NUMC_DTYPE_INT32, uint32_t, int32_t, 0)
STAMP_ROWS(NUMC_DTYPE_UINT32, uint32_t, uint32_t, 0)
STAMP_ROWS(NUMC_DTYPE_INT64, uint64_t, uint64_t, 1ULL << 63)
STAMP_ROWS(NUMC_DTYPE_UINT64, uint64_t, uint64_t, 0)
#undef STAMP_ROWS

/* -- 8, 16 and 32-bit types: the sum fits 64 bits ------------------- */

/* L, SL    lane type, and the type whose shift gives the upper half
 * BIAS     added to each element by the flip
 * TOTAL    64-bit type of the whole sum, with the sign of CT
 * BLOCK    rows per flush
 * COL, FT  column sum of one block, and the type that divides it. A sum that is
 *          exact in FT and not a multiple of the count is too far from the next
 *          integer to round up to it, so truncating the quotient is exact.
 * TAIL     signed type for short sums: a short input, the elements after the
 *          last row, and the lanes of one block */
#define STAMP_MEAN_NARROW(TE, CT, L, SL, BIAS, TOTAL, BLOCK, COL, FT, TAIL)    \
  static inline __attribute__((always_inline)) uint64_t _split_sum_##TE(       \
      const char *a, size_t nrows) {                                           \
    constexpr size_t nlanes = NUMC_MEAN_ROW / sizeof(L);                       \
    constexpr int half = sizeof(L) * 4;                                        \
    /* Two elements per lane weigh the same, two halves of one do not. */      \
    constexpr TAIL weight = sizeof(L) > sizeof(CT) ? 1 : (TAIL)(1U << half);   \
    uint64_t sum = 0;                                                          \
    for (size_t r = 0; r < nrows; r += (BLOCK)) {                              \
      size_t m = nrows - r < (BLOCK) ? nrows - r : (BLOCK);                    \
      L w[NUMC_MEAN_ROW / sizeof(L)] = {};                                     \
      L h[NUMC_MEAN_ROW / sizeof(L)] = {};                                     \
      _rows_##TE(a + r * NUMC_MEAN_ROW, NUMC_MEAN_ROW, m, w, h, nlanes);       \
      TAIL lo = 0, hi = 0;                                                     \
      for (size_t j = 0; j < nlanes; j++) {                                    \
        lo += (TAIL)(L)(w[j] - (L)(h[j] << half));                             \
        hi += (TAIL)(SL)h[j];                                                  \
      }                                                                        \
      sum += (uint64_t)(lo + hi * weight) -                                    \
             m * (NUMC_MEAN_ROW / sizeof(CT)) * (BIAS);                        \
    }                                                                          \
    return sum;                                                                \
  }                                                                            \
                                                                               \
  /* The exact sum, in two's complement for signed types. */                   \
  static inline __attribute__((always_inline)) uint64_t _total_##TE(           \
      const char *a, size_t n, intptr_t sa) {                                  \
    uint64_t sum = 0;                                                          \
    if (sa == (intptr_t)sizeof(CT)) {                                          \
      const CT *pa = (const CT *)a;                                            \
      size_t bytes = n * sizeof(CT), i = 0;                                    \
      if (n >= NUMC_MEAN_SPLIT_MIN) {                                          \
        size_t nrows = bytes / NUMC_MEAN_ROW;                                  \
        int nt = (int)(bytes / NUMC_OMP_REDUCE_BYTES_PER_THREAD);              \
        NUMC_OMP_CAP_THREADS(nt);                                              \
        if (nt >= 2) {                                                         \
          NUMC_PRAGMA(omp parallel for reduction(+ : sum)                      \
                          schedule(static) num_threads(nt))                    \
          for (int t = 0; t < nt; t++) {                                       \
            size_t start = (size_t)t * (nrows / (size_t)nt);                   \
            size_t end = t == nt - 1 ? nrows : start + nrows / (size_t)nt;     \
            sum += _split_sum_##TE(a + start * NUMC_MEAN_ROW, end - start);    \
          }                                                                    \
        } else {                                                               \
          sum = _split_sum_##TE(a, nrows);                                     \
        }                                                                      \
        i = nrows * (NUMC_MEAN_ROW / sizeof(CT));                              \
      }                                                                        \
      TAIL tail = 0;                                                           \
      for (; i < n; i++)                                                       \
        tail += pa[i];                                                         \
      sum += (uint64_t)tail;                                                   \
    } else {                                                                   \
      for (size_t i = 0; i < n; i++)                                           \
        sum += (uint64_t)*(const CT *)(a + (intptr_t)i * sa);                  \
    }                                                                          \
    return sum;                                                                \
  }                                                                            \
                                                                               \
  static void _kern_mean_##TE(const char *a, char *out, size_t n,              \
                              intptr_t sa) {                                   \
    if (n == 0) {                                                              \
      *(CT *)out = 0;                                                          \
      return;                                                                  \
    }                                                                          \
    *(CT *)out = (CT)((TOTAL)_total_##TE(a, n, sa) / (TOTAL)n);                \
  }                                                                            \
                                                                               \
  static void _mean_view_##TE(const struct NumcArray *a, char *out) {          \
    NumcViewIter it;                                                           \
    _view_init(&it, a);                                                        \
    uint64_t sum = 0;                                                          \
    size_t n;                                                                  \
    for (const char *p; (p = _view_next(&it, &n));)                            \
      sum += _total_##TE(p, n, (intptr_t)sizeof(CT));                          \
    *(CT *)out = (CT)((TOTAL)sum / (TOTAL)a->size);                            \
  }                                                                            \
                                                                               \
  /* One sum per column of at most one block of rows. */                       \
  static void _block_sums_##TE(const char *a, intptr_t row_stride,             \
                               size_t nrows, COL *restrict s, size_t nlanes) { \
    constexpr int half = sizeof(L) * 4;                                        \
    constexpr size_t per_lane = sizeof(L) > sizeof(CT) ? 2 : 1;                \
    L w[NUMC_MEAN_CHUNK], h[NUMC_MEAN_CHUNK];                                  \
    memset(w, 0, nlanes * sizeof(L));                                          \
    memset(h, 0, nlanes * sizeof(L));                                          \
    _rows_##TE(a, row_stride, nrows, w, h, nlanes);                            \
    int32_t bias = (int32_t)nrows * (BIAS);                                    \
    NUMC_LOOP_SIMD                                                             \
    for (size_t j = 0; j < nlanes; j++) {                                      \
      int32_t lo = (int32_t)(L)(w[j] - (L)(h[j] << half));                     \
      int32_t hi = (int32_t)(SL)h[j];                                          \
      /* int8 and uint8 give two columns per lane, the low byte first. */      \
      if (per_lane == 2) {                                                     \
        s[per_lane * j] = (COL)(lo - bias);                                    \
        s[per_lane * j + per_lane - 1] = (COL)(hi - bias);                     \
      } else {                                                                 \
        s[j] = (COL)lo + (COL)hi * (COL)(1U << half);                          \
      }                                                                        \
    }                                                                          \
  }                                                                            \
                                                                               \
  static void _mean_cols_##TE(const char *restrict a, intptr_t row_stride,     \
                              size_t nrows, char *restrict dst,                \
                              size_t ncols) {                                  \
    constexpr size_t per_lane = sizeof(L) > sizeof(CT) ? 2 : 1;                \
    CT *restrict d = (CT *)dst;                                                \
    for (size_t c = 0; c < ncols / per_lane; c += NUMC_MEAN_CHUNK) {           \
      size_t left = ncols / per_lane - c;                                      \
      size_t m = left < NUMC_MEAN_CHUNK ? left : NUMC_MEAN_CHUNK;              \
      const char *src = a + c * sizeof(L);                                     \
      CT *o = d + c * per_lane;                                                \
      COL s[NUMC_MEAN_CHUNK * per_lane];                                       \
      if (nrows <= (BLOCK)) {                                                  \
        _block_sums_##TE(src, row_stride, nrows, s, m);                        \
        FT count = (FT)nrows;                                                  \
        NUMC_LOOP_SIMD                                                         \
        for (size_t j = 0; j < m * per_lane; j++)                              \
          o[j] = (CT)((FT)s[j] / count);                                       \
        continue;                                                              \
      }                                                                        \
      TOTAL total[NUMC_MEAN_CHUNK * per_lane] = {};                            \
      for (size_t r = 0; r < nrows; r += (BLOCK)) {                            \
        size_t k = nrows - r < (BLOCK) ? nrows - r : (BLOCK);                  \
        _block_sums_##TE(src + (intptr_t)r * row_stride, row_stride, k, s, m); \
        for (size_t j = 0; j < m * per_lane; j++)                              \
          total[j] += (TOTAL)s[j];                                             \
      }                                                                        \
      for (size_t j = 0; j < m * per_lane; j++)                                \
        o[j] = (CT)(total[j] / (TOTAL)nrows);                                  \
    }                                                                          \
    /* An odd last column does not fill a lane. */                             \
    if (ncols % per_lane)                                                      \
      _kern_mean_##TE(a + (ncols - 1) * sizeof(CT), (char *)(d + ncols - 1),   \
                      nrows, row_stride);                                      \
  }

STAMP_MEAN_NARROW(NUMC_DTYPE_INT8, int8_t, uint16_t, uint16_t, 128, int64_t,
                  NUMC_MEAN_BLOCK16, int32_t, float, int32_t)
STAMP_MEAN_NARROW(NUMC_DTYPE_UINT8, uint8_t, uint16_t, uint16_t, 0, uint64_t,
                  NUMC_MEAN_BLOCK16, int32_t, float, int32_t)
STAMP_MEAN_NARROW(NUMC_DTYPE_INT16, int16_t, uint16_t, int16_t, 0, int64_t,
                  NUMC_MEAN_BLOCK16, int32_t, float, int32_t)
STAMP_MEAN_NARROW(NUMC_DTYPE_UINT16, uint16_t, uint16_t, uint16_t, 0, uint64_t,
                  NUMC_MEAN_BLOCK16, int32_t, float, int32_t)
STAMP_MEAN_NARROW(NUMC_DTYPE_INT32, int32_t, uint32_t, int32_t, 0, int64_t,
                  NUMC_MEAN_BLOCK32, double, double, int64_t)
STAMP_MEAN_NARROW(NUMC_DTYPE_UINT32, uint32_t, uint32_t, uint32_t, 0, uint64_t,
                  NUMC_MEAN_BLOCK32, double, double, int64_t)
#undef STAMP_MEAN_NARROW

/* -- 64-bit types: the sum can pass 64 bits ------------------------- */

/* The value is hi * 2^32 + lo. For int64, hi holds a signed number. */
typedef struct {
  uint64_t hi, lo;
} MeanSum64;

/* sum / n, truncated toward zero, for n below 2^48. */
static inline uint64_t _mean_div64(MeanSum64 sum, size_t n, bool is_signed) {
  uint64_t hi = sum.hi + (sum.lo >> 32), lo = (uint32_t)sum.lo;
  /* A small sum is exact as a double, and so is the truncated quotient, by the
   * argument at STAMP_MEAN_NARROW with 2^53 as the limit. */
  if (hi + (is_signed ? 1U << 20 : 0) < (1U << 21)) {
    int64_t exact = (int64_t)(hi << 32 | lo);
    return (uint64_t)(int64_t)((double)exact / (double)n);
  }
  /* Divide the magnitude, so that truncation goes toward zero. */
  bool neg = is_signed && (int64_t)hi < 0;
  if (neg) {
    hi = ~hi + (lo == 0);
    lo = (uint32_t)(0 - lo);
  }
  /* Long division, 16 bits at a time: the remainder is below n. */
  uint64_t q = hi / n, rem = hi % n;
  for (int shift = 16; shift >= 0; shift -= 16) {
    uint64_t cur = rem << 16 | (lo >> shift & 0xffff);
    q = q << 16 | cur / n;
    rem = cur % n;
  }
  return neg ? 0 - q : q;
}

/* BIAS is what the flip adds to the upper half of each element. */
#define STAMP_MEAN_64(TE, CT, BIAS)                                          \
  static MeanSum64 _split_sum_##TE(const char *a, size_t nrows) {            \
    constexpr size_t nlanes = NUMC_MEAN_ROW64 / sizeof(CT);                  \
    MeanSum64 sum = {0, 0};                                                  \
    for (size_t r = 0; r < nrows; r += NUMC_MEAN_BLOCK64) {                  \
      size_t left = nrows - r;                                               \
      size_t m = left < NUMC_MEAN_BLOCK64 ? left : NUMC_MEAN_BLOCK64;        \
      uint64_t w[NUMC_MEAN_ROW64 / sizeof(CT)] = {};                         \
      uint64_t h[NUMC_MEAN_ROW64 / sizeof(CT)] = {};                         \
      _rows_##TE(a + r * NUMC_MEAN_ROW64, NUMC_MEAN_ROW64, m, w, h, nlanes); \
      for (size_t j = 0; j < nlanes; j++) {                                  \
        uint64_t lo = w[j] - (h[j] << 32);                                   \
        sum.hi += h[j] + (lo >> 32);                                         \
        sum.lo += (uint32_t)lo;                                              \
      }                                                                      \
      sum.hi -= m * nlanes * (uint64_t)(BIAS);                               \
    }                                                                        \
    return sum;                                                              \
  }                                                                          \
                                                                             \
  /* The exact sum. */                                                       \
  static inline __attribute__((always_inline)) MeanSum64 _total_##TE(        \
      const char *a, size_t n, intptr_t sa) {                                \
    uint64_t hi = 0, lo = 0;                                                 \
    size_t i = 0;                                                            \
    if (sa == (intptr_t)sizeof(CT) && n >= NUMC_MEAN_SPLIT_MIN) {            \
      size_t nrows = n / (NUMC_MEAN_ROW64 / sizeof(CT));                     \
      int nt = (int)(n * sizeof(CT) / NUMC_OMP_REDUCE_BYTES_PER_THREAD);     \
      NUMC_OMP_CAP_THREADS(nt);                                              \
      if (nt >= 2) {                                                         \
        NUMC_PRAGMA(omp parallel for reduction(+ : hi, lo)                     \
                        schedule(static) num_threads(nt))                    \
        for (int t = 0; t < nt; t++) {                                       \
          size_t start = (size_t)t * (nrows / (size_t)nt);                   \
          size_t end = t == nt - 1 ? nrows : start + nrows / (size_t)nt;     \
          MeanSum64 part =                                                   \
              _split_sum_##TE(a + start * NUMC_MEAN_ROW64, end - start);     \
          hi += part.hi;                                                     \
          lo += part.lo;                                                     \
        }                                                                    \
      } else {                                                               \
        MeanSum64 part = _split_sum_##TE(a, nrows);                          \
        hi = part.hi;                                                        \
        lo = part.lo;                                                        \
      }                                                                      \
      i = nrows * (NUMC_MEAN_ROW64 / sizeof(CT));                            \
    }                                                                        \
    if (sa == (intptr_t)sizeof(CT)) {                                        \
      const CT *pa = (const CT *)a;                                          \
      for (; i < n; i++) {                                                   \
        hi += (uint64_t)(pa[i] >> 32);                                       \
        lo += (uint32_t)pa[i];                                               \
      }                                                                      \
    } else {                                                                 \
      for (; i < n; i++) {                                                   \
        CT v = *(const CT *)(a + (intptr_t)i * sa);                          \
        hi += (uint64_t)(v >> 32);                                           \
        lo += (uint32_t)v;                                                   \
      }                                                                      \
    }                                                                        \
    return (MeanSum64){hi, lo};                                              \
  }                                                                          \
                                                                             \
  static void _kern_mean_##TE(const char *a, char *out, size_t n,            \
                              intptr_t sa) {                                 \
    if (n == 0) {                                                            \
      *(CT *)out = 0;                                                        \
      return;                                                                \
    }                                                                        \
    *(CT *)out = (CT)_mean_div64(_total_##TE(a, n, sa), n, (BIAS) != 0);     \
  }                                                                          \
                                                                             \
  static void _mean_view_##TE(const struct NumcArray *a, char *out) {        \
    NumcViewIter it;                                                         \
    _view_init(&it, a);                                                      \
    MeanSum64 sum = {0, 0};                                                  \
    size_t n;                                                                \
    for (const char *p; (p = _view_next(&it, &n));) {                        \
      MeanSum64 part = _total_##TE(p, n, (intptr_t)sizeof(CT));              \
      sum.hi += part.hi;                                                     \
      sum.lo += part.lo;                                                     \
    }                                                                        \
    *(CT *)out = (CT)_mean_div64(sum, a->size, (BIAS) != 0);                 \
  }                                                                          \
                                                                             \
  static void _mean_cols_##TE(const char *restrict a, intptr_t row_stride,   \
                              size_t nrows, char *restrict dst,              \
                              size_t ncols) {                                \
    CT *restrict d = (CT *)dst;                                              \
    if (nrows > NUMC_MEAN_BLOCK64) {                                         \
      for (size_t j = 0; j < ncols; j++)                                     \
        _kern_mean_##TE(a + j * sizeof(CT), (char *)(d + j), nrows,          \
                        row_stride);                                         \
      return;                                                                \
    }                                                                        \
    for (size_t c = 0; c < ncols; c += NUMC_MEAN_CHUNK) {                    \
      size_t m = ncols - c < NUMC_MEAN_CHUNK ? ncols - c : NUMC_MEAN_CHUNK;  \
      uint64_t w[NUMC_MEAN_CHUNK], h[NUMC_MEAN_CHUNK];                       \
      memset(w, 0, m * sizeof(*w));                                          \
      memset(h, 0, m * sizeof(*h));                                          \
      _rows_##TE(a + c * sizeof(CT), row_stride, nrows, w, h, m);            \
      for (size_t j = 0; j < m; j++) {                                       \
        MeanSum64 sum = {h[j] - nrows * (uint64_t)(BIAS),                    \
                         w[j] - (h[j] << 32)};                               \
        d[c + j] = (CT)_mean_div64(sum, nrows, (BIAS) != 0);                 \
      }                                                                      \
    }                                                                        \
  }

STAMP_MEAN_64(NUMC_DTYPE_INT64, int64_t, 1ULL << 31)
STAMP_MEAN_64(NUMC_DTYPE_UINT64, uint64_t, 0)
#undef STAMP_MEAN_64

// NOLINTEND(bugprone-signed-bitwise)

/* -- Float means: pairwise sum, then divide by n -------------------- */

DEFINE_FLOAT_REDUCTION_KERNEL(sum, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32, 0,
                              _pairwise_sum_f32, +, global += local, acc + val)
DEFINE_FLOAT_REDUCTION_KERNEL(sum, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64, 0,
                              _pairwise_sum_f64, +, global += local, acc + val)

/* float32/float64: native division */
#define STAMP_MEAN_FLOAT(TE, CT)                                  \
  static void _kern_mean_##TE(const char *a, char *out, size_t n, \
                              intptr_t sa) {                      \
    _kern_sum_##TE(a, out, n, sa);                                \
    if (n > 0)                                                    \
      *(CT *)out /= (CT)n;                                        \
  }
STAMP_MEAN_FLOAT(NUMC_DTYPE_FLOAT32, NUMC_FLOAT32)
STAMP_MEAN_FLOAT(NUMC_DTYPE_FLOAT64, NUMC_FLOAT64)
#undef STAMP_MEAN_FLOAT

/* -- Dispatch table ------------------------------------------------ */

#define R(OP, TE) [TE] = _kern_##OP##_##TE

static const NumcReductionKernel mean_table[] = {
    R(mean, NUMC_DTYPE_INT8),    R(mean, NUMC_DTYPE_INT16),
    R(mean, NUMC_DTYPE_INT32),   R(mean, NUMC_DTYPE_INT64),
    R(mean, NUMC_DTYPE_UINT8),   R(mean, NUMC_DTYPE_UINT16),
    R(mean, NUMC_DTYPE_UINT32),  R(mean, NUMC_DTYPE_UINT64),
    R(mean, NUMC_DTYPE_FLOAT32), R(mean, NUMC_DTYPE_FLOAT64),
};

#undef R

/* -- Means of views ------------------------------------------------- */

/* Float views are summed by the sum kernels and then divided. */
static const NumcReductionKernel float_sum_table[] = {
    [NUMC_DTYPE_FLOAT32] = _kern_sum_NUMC_DTYPE_FLOAT32,
    [NUMC_DTYPE_FLOAT64] = _kern_sum_NUMC_DTYPE_FLOAT64,
};

#define V(TE) [TE] = _mean_view_##TE
static void (*const view_table[])(const struct NumcArray *, char *) = {
    V(NUMC_DTYPE_INT8),   V(NUMC_DTYPE_INT16),  V(NUMC_DTYPE_INT32),
    V(NUMC_DTYPE_INT64),  V(NUMC_DTYPE_UINT8),  V(NUMC_DTYPE_UINT16),
    V(NUMC_DTYPE_UINT32), V(NUMC_DTYPE_UINT64),
};
#undef V

/* -- Divide a row of float sums by the count ----------------------- */

/* float32/float64: native division */
static void _div_count_NUMC_DTYPE_FLOAT32(char *data, size_t n, size_t count) {
  NUMC_FLOAT32 *d = (NUMC_FLOAT32 *)data;
  NUMC_FLOAT32 cc = (NUMC_FLOAT32)count;
  for (size_t i = 0; i < n; i++)
    d[i] /= cc;
}

static void _div_count_NUMC_DTYPE_FLOAT64(char *data, size_t n, size_t count) {
  NUMC_FLOAT64 *d = (NUMC_FLOAT64 *)data;
  NUMC_FLOAT64 dc = (NUMC_FLOAT64)count;
  for (size_t i = 0; i < n; i++)
    d[i] /= dc;
}

static const NumcDivCountKernel div_count_table[] = {
    [NUMC_DTYPE_FLOAT32] = _div_count_NUMC_DTYPE_FLOAT32,
    [NUMC_DTYPE_FLOAT64] = _div_count_NUMC_DTYPE_FLOAT64,
};

/* -- Axis means of packed columns ------------------------------------ */

#define STAMP_MEAN_COLS_FLOAT(TE, CT)                                      \
  static void _mean_cols_##TE(const char *restrict a, intptr_t row_stride, \
                              size_t nrows, char *restrict dst,            \
                              size_t ncols) {                              \
    sum_rows_table[TE](a, row_stride, nrows, dst, ncols);                  \
    _div_count_##TE(dst, ncols, nrows);                                    \
  }
STAMP_MEAN_COLS_FLOAT(NUMC_DTYPE_FLOAT32, NUMC_FLOAT32)
STAMP_MEAN_COLS_FLOAT(NUMC_DTYPE_FLOAT64, NUMC_FLOAT64)
#undef STAMP_MEAN_COLS_FLOAT

#define C(TE) [TE] = _mean_cols_##TE
static const NumcRowReduceKernel cols_table[] = {
    C(NUMC_DTYPE_INT8),    C(NUMC_DTYPE_INT16),  C(NUMC_DTYPE_INT32),
    C(NUMC_DTYPE_INT64),   C(NUMC_DTYPE_UINT8),  C(NUMC_DTYPE_UINT16),
    C(NUMC_DTYPE_UINT32),  C(NUMC_DTYPE_UINT64), C(NUMC_DTYPE_FLOAT32),
    C(NUMC_DTYPE_FLOAT64),
};
#undef C

/* -- Public API ---------------------------------------------------- */

int numc_mean(const NumcArray *a, NumcArray *out) {
  int err = _check_reduce_full(a, out);
  if (err)
    return err;
  if (a->is_contiguous || a->size == 0) {
    _reduce_full_op(a, out, mean_table);
  } else if (numc_dtype_is_float(a->dtype)) {
    _reduce_full_op(a, out, float_sum_table);
    div_count_table[a->dtype]((char *)out->data, 1, a->size);
  } else {
    view_table[a->dtype](a, (char *)out->data);
  }
  return 0;
}

int numc_mean_axis(const NumcArray *a, int axis, int keepdim, NumcArray *out) {
  int err = _check_reduce_axis(a, axis, keepdim, out);
  if (err)
    return err;

  size_t ax = (size_t)axis;

  /* Fast path: one call reduces all rows, without a call per slice. */
  if (out->is_contiguous && _iter_contiguous(a, ax)) {
    size_t reduce_len = a->shape[ax];
    intptr_t reduce_stride = (intptr_t)a->strides[ax];
    size_t slice_elems = out->size;

    bool is_float = numc_dtype_is_float(a->dtype);
    if (!is_float && reduce_len > 0) {
      cols_table[a->dtype]((const char *)a->data, reduce_stride, reduce_len,
                           (char *)out->data, slice_elems);
      return 0;
    }

    /* Float sums, or the zeros of an empty integer mean */
    memset(out->data, 0, slice_elems * a->elem_size);
    if (is_float) {
      sum_fused_table[a->dtype]((const char *)a->data, reduce_stride,
                                reduce_len, (char *)out->data, slice_elems);
      div_count_table[a->dtype]((char *)out->data, slice_elems, reduce_len);
    }
    return 0;
  }

  _reduce_axis_general(a, ax, keepdim, out, mean_table, cols_table[a->dtype]);
  return 0;
}
