/* Kernel types, and the macros that generate one kernel per dtype. */
#ifndef NUMC_MATH_KERNEL_H
#define NUMC_MATH_KERNEL_H

#include "internal.h"
#include <numc/dtype.h>
#include <math.h>

/* -- Kernel function pointer typedefs -------------------------------- */

typedef void (*NumcBinaryKernel)(const char *a, const char *b, char *out,
                                 size_t n, intptr_t sa, intptr_t sb,
                                 intptr_t so);

/* SIMD fast kernel: contiguous data only, no strides, unaligned-safe. */
typedef void (*NumcFastBinKern)(const void *restrict, const void *restrict,
                                void *restrict, size_t);

typedef void (*NumcUnaryKernel)(const char *a, char *out, size_t n, intptr_t sa,
                                intptr_t so);

typedef void (*NumcClipKernel)(const char *a, char *out, size_t n, intptr_t sa,
                               intptr_t so, double min, double max);

typedef void (*NumcTernaryKernel)(const char *cond, const char *a,
                                  const char *b, char *out, size_t n,
                                  intptr_t sc, intptr_t sa, intptr_t sb,
                                  intptr_t so);

typedef void (*NumcQuaternaryKernel)(const char *a, const char *b,
                                     const char *c, char *out, size_t n,
                                     intptr_t sa, intptr_t sb, intptr_t sc,
                                     intptr_t so);

/* -- Stride-aware binary kernel macro ------------------------------ */

/* Strided data is copied into small buffers so the math loop can vectorize.
 * 256 elements: four buffers of 8-byte values take 8 KB and stay in L1. */
constexpr int NUMC_TILE_SIZE = 256;

#define DEFINE_BINARY_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)                \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, const char *b,     \
                                            char *out, size_t n, intptr_t sa, \
                                            intptr_t sb, intptr_t so) {       \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                             \
    if (sa == es && sb == es && so == es) {                                   \
      if (a != out) {                                                         \
        const C_TYPE *restrict pa = (const C_TYPE *)a;                        \
        const C_TYPE *restrict pb = (const C_TYPE *)b;                        \
        C_TYPE *restrict po = (C_TYPE *)out;                                  \
        NUMC_OMP_FOR(                                                         \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = pa[i];                                             \
              C_TYPE in2 = pb[i];                                             \
              po[i] = (EXPR);                                                 \
            });                                                               \
      } else {                                                                \
        C_TYPE *restrict p = (C_TYPE *)out;                                   \
        const C_TYPE *restrict pb = (const C_TYPE *)b;                        \
        NUMC_OMP_FOR(                                                         \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = p[i];                                              \
              C_TYPE in2 = pb[i];                                             \
              p[i] = (EXPR);                                                  \
            });                                                               \
      }                                                                       \
    } else if (sb == 0 && sa == es && so == es) {                             \
      const C_TYPE in2 = *(const C_TYPE *)b;                                  \
      if (a == out) {                                                         \
        C_TYPE *restrict p = (C_TYPE *)out;                                   \
        NUMC_OMP_FOR(                                                         \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = p[i];                                              \
              p[i] = (EXPR);                                                  \
            });                                                               \
      } else {                                                                \
        const C_TYPE *restrict pa = (const C_TYPE *)a;                        \
        C_TYPE *restrict po = (C_TYPE *)out;                                  \
        NUMC_OMP_FOR(                                                         \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = pa[i];                                             \
              po[i] = (EXPR);                                                 \
            });                                                               \
      }                                                                       \
    } else if (sa == 0 && sb == es && so == es) {                             \
      const C_TYPE in1 = *(const C_TYPE *)a;                                  \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in2 = pb[i];                                               \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else if (sa == es && so == es) {                                        \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            __builtin_prefetch(b + (i + 16) * sb, 0, 3);                      \
            C_TYPE in1 = pa[i];                                               \
            C_TYPE in2 = *(const C_TYPE *)(b + i * sb);                       \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else if (sb == es && so == es) {                                        \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            __builtin_prefetch(a + (i + 16) * sa, 0, 3);                      \
            C_TYPE in1 = *(const C_TYPE *)(a + i * sa);                       \
            C_TYPE in2 = pb[i];                                               \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else if (sa == es && sb == es) {                                        \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                          \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            __builtin_prefetch(out + (i + 16) * so, 1, 3);                    \
            C_TYPE in1 = pa[i];                                               \
            C_TYPE in2 = pb[i];                                               \
            *(C_TYPE *)(out + i * so) = (EXPR);                               \
          });                                                                 \
    } else {                                                                  \
      for (size_t base = 0; base < n; base += NUMC_TILE_SIZE) {               \
        size_t chunk = n - base < NUMC_TILE_SIZE ? n - base : NUMC_TILE_SIZE; \
        C_TYPE abuf[NUMC_TILE_SIZE], bbuf[NUMC_TILE_SIZE],                    \
            obuf[NUMC_TILE_SIZE];                                             \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(a + (base + i + 16) * sa, 0, 3);                 \
          abuf[i] = *(const C_TYPE *)(a + (base + i) * sa);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(b + (base + i + 16) * sb, 0, 3);                 \
          bbuf[i] = *(const C_TYPE *)(b + (base + i) * sb);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          C_TYPE in1 = abuf[i];                                               \
          C_TYPE in2 = bbuf[i];                                               \
          obuf[i] = (EXPR);                                                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(out + (base + i + 16) * so, 1, 3);               \
          *(C_TYPE *)(out + (base + i) * so) = obuf[i];                       \
        }                                                                     \
      }                                                                       \
    }                                                                         \
  }

#define DEFINE_BINARY_KERNEL_NOSIMD(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)         \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, const char *b,     \
                                            char *out, size_t n, intptr_t sa, \
                                            intptr_t sb, intptr_t so) {       \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                             \
    if (sa == es && sb == es && so == es) {                                   \
      if (a != out) {                                                         \
        const C_TYPE *pa = (const C_TYPE *)a;                                 \
        const C_TYPE *pb = (const C_TYPE *)b;                                 \
        C_TYPE *po = (C_TYPE *)out;                                           \
        NUMC_OMP_FOR_NOSIMD(                                                  \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = pa[i];                                             \
              C_TYPE in2 = pb[i];                                             \
              po[i] = (EXPR);                                                 \
            });                                                               \
      } else {                                                                \
        C_TYPE *p = (C_TYPE *)out;                                            \
        const C_TYPE *pb = (const C_TYPE *)b;                                 \
        NUMC_OMP_FOR_NOSIMD(                                                  \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = p[i];                                              \
              C_TYPE in2 = pb[i];                                             \
              p[i] = (EXPR);                                                  \
            });                                                               \
      }                                                                       \
    } else if (sb == 0 && sa == es && so == es) {                             \
      const C_TYPE in2 = *(const C_TYPE *)b;                                  \
      if (a == out) {                                                         \
        C_TYPE *p = (C_TYPE *)out;                                            \
        NUMC_OMP_FOR_NOSIMD(                                                  \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = p[i];                                              \
              p[i] = (EXPR);                                                  \
            });                                                               \
      } else {                                                                \
        const C_TYPE *pa = (const C_TYPE *)a;                                 \
        C_TYPE *po = (C_TYPE *)out;                                           \
        NUMC_OMP_FOR_NOSIMD(                                                  \
            n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {               \
              C_TYPE in1 = pa[i];                                             \
              po[i] = (EXPR);                                                 \
            });                                                               \
      }                                                                       \
    } else {                                                                  \
      for (size_t i = 0; i < n; i++) {                                        \
        C_TYPE in1 = *(const C_TYPE *)(a + i * sa);                           \
        C_TYPE in2 = *(const C_TYPE *)(b + i * sb);                           \
        *(C_TYPE *)(out + i * so) = (EXPR);                                   \
      }                                                                       \
    }                                                                         \
  }

/* -- Optimized division common logic ---------------------------------- */

static inline bool _is_pow2(uint64_t n) {
  return n > 0 && (n & (n - 1)) == 0;
}
static inline int _log2_u64(uint64_t n) {
  return 63 - __builtin_clzll(n);
}

/* -- Integer division helpers ---------------------------------------- */

/* A scalar divisor becomes a multiply and a shift. The multiplier is rounded
 * away from zero, by less than the gap that would change a quotient. */

#ifdef __SIZEOF_INT128__
__extension__ typedef unsigned __int128 NumcU128;
/* The 64-bit multiplier costs about 100 ns to compute, once per kernel call.
 * Shorter rows divide directly. */
constexpr size_t NUMC_DIV_MAGIC_MIN_ROW = 64;
static inline uint64_t _mulhi_u64(uint64_t a, uint64_t b) {
  return (uint64_t)((NumcU128)a * b >> 64);
}
#else
/* No row is long enough, so _mulhi_u64 never runs. */
constexpr size_t NUMC_DIV_MAGIC_MIN_ROW = SIZE_MAX;
static inline uint64_t _mulhi_u64(uint64_t a, uint64_t b) {
  (void)a;
  (void)b;
  __builtin_unreachable();
}
#endif

/* A function, because x < 0 on an unsigned type warns. */
static inline bool _is_neg(int64_t x) {
  return x < 0;
}

/* floor(r * 2^64 / d) for r < d, without a 128-bit division. */
static inline uint64_t _frac_u64(uint64_t r, uint64_t d) {
  uint64_t q = 0;
  for (int i = 0; i < 64; i++) {
    bool carry = r >> 63;
    r <<= 1;
    q <<= 1;
    if (carry || r >= d) {
      r -= d;
      q |= 1;
    }
  }
  return q;
}

/* The three below take a divisor that is not a power of two, and
 * sh = floor(log2(|d|)). */
static inline uint32_t _div_magic_u32(uint32_t x, uint32_t m, int sh) {
  uint32_t h = (uint32_t)(((uint64_t)x * m) >> 32);
  return (h + ((x - h) >> 1)) >> sh;
}

static inline uint64_t _div_magic_u64(uint64_t x, uint64_t m, int sh) {
  uint64_t h = _mulhi_u64(x, m);
  return (h + ((x - h) >> 1)) >> sh;
}

/* Divides the magnitude, then applies the sign. neg is all ones for d < 0. */
static inline uint64_t _div_magic_i64(int64_t x, uint64_t m, int sh,
                                      uint64_t neg) {
  uint64_t sign = x < 0 ? UINT64_MAX : 0;
  uint64_t q = _mulhi_u64(((uint64_t)x ^ sign) - sign, m) >> sh;
  sign ^= neg;
  return (q ^ sign) - sign;
}

/* MIN / -1 does not fit and is undefined in C. Dividing by 1 gives MIN, so 2
 * is added to the divisor. An addition vectorizes better than a select. */
#define NUMC_DIV_SAFE(C_TYPE, IS_SIGNED, x, d)                                 \
  ((C_TYPE)((d) + (C_TYPE)(2 * ((IS_SIGNED) & ((d) == (C_TYPE) - 1) &          \
                                ((x) == (C_TYPE)(1ULL << (8 * sizeof(C_TYPE) - \
                                                          1)))))))

/* out[i] = EXPR of x = a[i]. out and a are the same array in-place.
 * Each loop declares its own copies of what it reads. NUMC_OMP_FOR captures
 * them by reference, and clang then assumes a 1-byte store can change a shared
 * one and does not vectorize. */
#define NUMC_DIV_SCALAR_LOOP(C_TYPE, EXPR)                  \
  do {                                                      \
    const C_TYPE *src = (const C_TYPE *)a;                  \
    C_TYPE *dst = (C_TYPE *)out;                            \
    NUMC_OMP_FOR(                                           \
        n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) { \
          C_TYPE x = src[i];                                \
          dst[i] = (C_TYPE)(EXPR);                          \
        });                                                 \
  } while (0)

/* The power of two loops, picked by IS_SIGNED so that unsigned types never
 * compare x < 0. A negative divisor negates as unsigned, so MIN / -1 wraps to
 * MIN. */
#define NUMC_DIV_POW2_true(C_TYPE)                          \
  if (neg) {                                                \
    const C_TYPE *src = (const C_TYPE *)a;                  \
    C_TYPE *dst = (C_TYPE *)out;                            \
    const int s = sh;                                       \
    const C_TYPE low = (C_TYPE)(abs_d - 1);                 \
    NUMC_OMP_FOR(                                           \
        n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) { \
          C_TYPE x = src[i];                                \
          C_TYPE bias = (x < 0) ? low : 0;                  \
          C_TYPE q = (C_TYPE)((x + bias) >> s);             \
          dst[i] = (C_TYPE)(0 - (uint64_t)q);               \
        });                                                 \
  } else {                                                  \
    const C_TYPE *src = (const C_TYPE *)a;                  \
    C_TYPE *dst = (C_TYPE *)out;                            \
    const int s = sh;                                       \
    const C_TYPE low = (C_TYPE)(abs_d - 1);                 \
    NUMC_OMP_FOR(                                           \
        n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) { \
          C_TYPE x = src[i];                                \
          C_TYPE bias = (x < 0) ? low : 0;                  \
          dst[i] = (C_TYPE)((x + bias) >> s);               \
        });                                                 \
  }
#define NUMC_DIV_POW2_false(C_TYPE) \
  NUMC_DIV_SCALAR_LOOP(C_TYPE, (uint64_t)x >> sh)

/* -- Integer division macro ------------------------------------------- */

#define DEFINE_INT_DIV_KERNEL(TYPE_ENUM, C_TYPE, IS_SIGNED)                    \
  static void _kern_div_##TYPE_ENUM(const char *a, const char *b, char *out,   \
                                    size_t n, intptr_t sa, intptr_t sb,        \
                                    intptr_t so) {                             \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                              \
    if (sa == es && sb == es && so == es) {                                    \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                           \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                           \
      C_TYPE *restrict po = (C_TYPE *)out;                                     \
      if (sizeof(C_TYPE) <= 2) {                                               \
        /* int32_t holds -MIN, which the narrow cast wraps to MIN. */          \
        NUMC_OMP_FOR(                                                          \
            n, 3 * sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {            \
              C_TYPE divisor = pb[i];                                          \
              po[i] = (divisor == 0)                                           \
                          ? 0                                                  \
                          : (C_TYPE)(int32_t)((float)pa[i] / (float)divisor);  \
            });                                                                \
      } else if (sizeof(C_TYPE) == 4) {                                        \
        NUMC_OMP_FOR(                                                          \
            n, 3 * sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {            \
              C_TYPE x = pa[i];                                                \
              C_TYPE divisor = NUMC_DIV_SAFE(C_TYPE, IS_SIGNED, x, pb[i]);     \
              po[i] =                                                          \
                  (divisor == 0) ? 0 : (C_TYPE)((double)x / (double)divisor);  \
            });                                                                \
      } else {                                                                 \
        NUMC_OMP_FOR(                                                          \
            n, 3 * sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {            \
              C_TYPE x = pa[i];                                                \
              C_TYPE divisor = NUMC_DIV_SAFE(C_TYPE, IS_SIGNED, x, pb[i]);     \
              po[i] = (divisor == 0) ? 0 : x / divisor;                        \
            });                                                                \
      }                                                                        \
    } else if (sb == 0 && sa == es && so == es) {                              \
      const C_TYPE d = *(const C_TYPE *)b;                                     \
      if (d == 0) {                                                            \
        C_TYPE *po = (C_TYPE *)out;                                            \
        for (size_t i = 0; i < n; i++)                                         \
          po[i] = 0;                                                           \
        return;                                                                \
      }                                                                        \
      const bool neg = (IS_SIGNED) && _is_neg((int64_t)d);                     \
      const uint64_t abs_d = neg ? 0 - (uint64_t)d : (uint64_t)d;              \
      const int sh = _log2_u64(abs_d);                                         \
      if (_is_pow2(abs_d)) {                                                   \
        NUMC_DIV_POW2_##IS_SIGNED(C_TYPE);                                     \
      } else if (!(IS_SIGNED) && sizeof(C_TYPE) == 1) {                        \
        const uint16_t m = (uint16_t)(UINT16_MAX / abs_d + 1);                 \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, ((uint32_t)x * m) >> 16);                 \
      } else if (sizeof(C_TYPE) <= 2) {                                        \
        const float inv = nextafterf(1.0f / (float)d, neg ? -2.0f : 2.0f);     \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, (float)x * inv);                          \
      } else if (!(IS_SIGNED) && sizeof(C_TYPE) == 4) {                        \
        const uint32_t m =                                                     \
            (uint32_t)((((2ULL << sh) - abs_d) << 32) / abs_d + 1);            \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, _div_magic_u32((uint32_t)x, m, sh));      \
      } else if (sizeof(C_TYPE) == 4) {                                        \
        const double inv = nextafter(1.0 / (double)d, neg ? -2.0 : 2.0);       \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, (double)x * inv);                         \
      } else if (n < NUMC_DIV_MAGIC_MIN_ROW) {                                 \
        /* d is not -1 here, so no quotient overflows. */                      \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, x / d);                                   \
      } else if (IS_SIGNED) {                                                  \
        const uint64_t m = _frac_u64(1ULL << sh, abs_d) + 1;                   \
        const uint64_t sign = neg ? UINT64_MAX : 0;                            \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, _div_magic_i64((int64_t)x, m, sh, sign)); \
      } else {                                                                 \
        /* (2 << sh) wraps to 0 for sh = 63, which is correct mod 2^64. */     \
        const uint64_t m = _frac_u64((2ULL << sh) - abs_d, abs_d) + 1;         \
        NUMC_DIV_SCALAR_LOOP(C_TYPE, _div_magic_u64((uint64_t)x, m, sh));      \
      }                                                                        \
    } else {                                                                   \
      for (size_t i = 0; i < n; i++) {                                         \
        __builtin_prefetch(a + (i + 16) * sa, 0, 3);                           \
        C_TYPE in1 = *(const C_TYPE *)(a + i * sa);                            \
        C_TYPE in2 = *(const C_TYPE *)(b + i * sb);                            \
        in2 = NUMC_DIV_SAFE(C_TYPE, IS_SIGNED, in1, in2);                      \
        *(C_TYPE *)(out + i * so) = (in2 == 0) ? 0 : in1 / in2;                \
      }                                                                        \
    }                                                                          \
  }

/* -- Float division macro (with reciprocal optimization) ------------- */

#define DEFINE_FLOAT_DIV_KERNEL(TYPE_ENUM, C_TYPE)                           \
  static void _kern_div_##TYPE_ENUM(const char *a, const char *b, char *out, \
                                    size_t n, intptr_t sa, intptr_t sb,      \
                                    intptr_t so) {                           \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                            \
    if (sa == es && sb == es && so == es) {                                  \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                         \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                         \
      C_TYPE *restrict po = (C_TYPE *)out;                                   \
      NUMC_OMP_FOR(                                                          \
          n, sizeof(C_TYPE),                                                 \
          for (size_t i = 0; i < n; i++) { po[i] = pa[i] / pb[i]; });        \
    } else if (sb == 0 && sa == es && so == es) {                            \
      const C_TYPE in2 = *(const C_TYPE *)b;                                 \
      C_TYPE inv = (C_TYPE)1.0 / in2;                                        \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                         \
      C_TYPE *restrict po = (C_TYPE *)out;                                   \
      NUMC_OMP_FOR(                                                          \
          n, sizeof(C_TYPE),                                                 \
          for (size_t i = 0; i < n; i++) { po[i] = pa[i] * inv; });          \
    } else {                                                                 \
      for (size_t i = 0; i < n; i++) {                                       \
        C_TYPE in1 = *(const C_TYPE *)(a + i * sa);                          \
        C_TYPE in2 = *(const C_TYPE *)(b + i * sb);                          \
        *(C_TYPE *)(out + i * so) = in1 / in2;                               \
      }                                                                      \
    }                                                                        \
  }

/* -- Stride-aware ternary kernel macro ----------------------------- */

#define DEFINE_TERNARY_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)               \
  static void _kern_##OP_NAME##_##TYPE_ENUM(                                  \
      const char *cond, const char *a, const char *b, char *out, size_t n,    \
      intptr_t sc, intptr_t sa, intptr_t sb, intptr_t so) {                   \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                             \
    if (sc == es && sa == es && sb == es && so == es) {                       \
      const C_TYPE *restrict pc = (const C_TYPE *)cond;                       \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in_cond = pc[i];                                           \
            C_TYPE in_a = pa[i];                                              \
            C_TYPE in_b = pb[i];                                              \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else if (sc == 0 && sa == es && sb == es && so == es) {                 \
      const C_TYPE in_cond = *(const C_TYPE *)cond;                           \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in_a = pa[i];                                              \
            C_TYPE in_b = pb[i];                                              \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else {                                                                  \
      for (size_t base = 0; base < n; base += NUMC_TILE_SIZE) {               \
        size_t chunk = n - base < NUMC_TILE_SIZE ? n - base : NUMC_TILE_SIZE; \
        C_TYPE cbuf[NUMC_TILE_SIZE], abuf[NUMC_TILE_SIZE],                    \
            bbuf[NUMC_TILE_SIZE], obuf[NUMC_TILE_SIZE];                       \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(cond + (base + i + 16) * sc, 0, 3);              \
          cbuf[i] = *(const C_TYPE *)(cond + (base + i) * sc);                \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(a + (base + i + 16) * sa, 0, 3);                 \
          abuf[i] = *(const C_TYPE *)(a + (base + i) * sa);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(b + (base + i + 16) * sb, 0, 3);                 \
          bbuf[i] = *(const C_TYPE *)(b + (base + i) * sb);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          C_TYPE in_cond = cbuf[i];                                           \
          C_TYPE in_a = abuf[i];                                              \
          C_TYPE in_b = bbuf[i];                                              \
          obuf[i] = (EXPR);                                                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(out + (base + i + 16) * so, 1, 3);               \
          *(C_TYPE *)(out + (base + i) * so) = obuf[i];                       \
        }                                                                     \
      }                                                                       \
    }                                                                         \
  }

/* DEFINE_TERNARY_KERNEL with a uint8 cond, as comparisons produce. cond has its
 * own 1-byte stride. */
#define DEFINE_TERNARY_U8COND_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)     \
  static void _kern_##OP_NAME##_u8c_##TYPE_ENUM(                           \
      const char *cond, const char *a, const char *b, char *out, size_t n, \
      intptr_t sc, intptr_t sa, intptr_t sb, intptr_t so) {                \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                          \
    if (sc == 1 && sa == es && sb == es && so == es) {                     \
      const uint8_t *restrict pc = (const uint8_t *)cond;                  \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                       \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                       \
      C_TYPE *restrict po = (C_TYPE *)out;                                 \
      NUMC_OMP_FOR(                                                        \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {              \
            uint8_t in_cond = pc[i];                                       \
            C_TYPE in_a = pa[i];                                           \
            C_TYPE in_b = pb[i];                                           \
            po[i] = (EXPR);                                                \
          });                                                              \
    } else {                                                               \
      for (size_t i = 0; i < n; i++) {                                     \
        uint8_t in_cond = *(const uint8_t *)(cond + i * sc);               \
        C_TYPE in_a = *(const C_TYPE *)(a + i * sa);                       \
        C_TYPE in_b = *(const C_TYPE *)(b + i * sb);                       \
        *(C_TYPE *)(out + i * so) = (EXPR);                                \
      }                                                                    \
    }                                                                      \
  }

/* -- Stride-aware unary kernel macro ------------------------------- */

#define DEFINE_UNARY_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)                 \
  static void _kern_##OP_NAME##_##TYPE_ENUM(                                  \
      const char *a, char *out, size_t n, intptr_t sa, intptr_t so) {         \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                             \
    if (sa == es && so == es && a != out) {                                   \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in1 = pa[i];                                               \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else if (sa == es && so == es) {                                        \
      C_TYPE *restrict p = (C_TYPE *)a;                                       \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in1 = p[i];                                                \
            p[i] = (EXPR);                                                    \
          });                                                                 \
    } else if (sa == es) {                                                    \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in1 = pa[i];                                               \
            *(C_TYPE *)(out + i * so) = (EXPR);                               \
          });                                                                 \
    } else if (so == es) {                                                    \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            __builtin_prefetch(a + (i + 16) * sa, 0, 3);                      \
            C_TYPE in1 = *(const C_TYPE *)(a + i * sa);                       \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else {                                                                  \
      for (size_t base = 0; base < n; base += NUMC_TILE_SIZE) {               \
        size_t chunk = n - base < NUMC_TILE_SIZE ? n - base : NUMC_TILE_SIZE; \
        C_TYPE abuf[NUMC_TILE_SIZE], obuf[NUMC_TILE_SIZE];                    \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(a + (base + i + 16) * sa, 0, 3);                 \
          abuf[i] = *(const C_TYPE *)(a + (base + i) * sa);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          C_TYPE in1 = abuf[i];                                               \
          obuf[i] = (EXPR);                                                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(out + (base + i + 16) * so, 1, 3);               \
          *(C_TYPE *)(out + (base + i) * so) = obuf[i];                       \
        }                                                                     \
      }                                                                       \
    }                                                                         \
  }

#define DEFINE_UNARY_KERNEL_NOSIMD(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)  \
  static void _kern_##OP_NAME##_##TYPE_ENUM(                          \
      const char *a, char *out, size_t n, intptr_t sa, intptr_t so) { \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                     \
    if (sa == es && so == es && a != out) {                           \
      const C_TYPE *pa = (const C_TYPE *)a;                           \
      C_TYPE *po = (C_TYPE *)out;                                     \
      NUMC_OMP_FOR_NOSIMD(                                            \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {         \
            C_TYPE in1 = pa[i];                                       \
            po[i] = (EXPR);                                           \
          });                                                         \
    } else if (sa == es && so == es) {                                \
      C_TYPE *p = (C_TYPE *)out;                                      \
      NUMC_OMP_FOR_NOSIMD(                                            \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {         \
            C_TYPE in1 = p[i];                                        \
            p[i] = (EXPR);                                            \
          });                                                         \
    } else {                                                          \
      for (size_t i = 0; i < n; i++) {                                \
        C_TYPE in1 = *(const C_TYPE *)(a + i * sa);                   \
        *(C_TYPE *)(out + i * so) = (EXPR);                           \
      }                                                               \
    }                                                                 \
  }

/* -- Stride-aware clip kernel macro -------------------------------- */

#define DEFINE_CLIP_KERNEL(TE, CT)                                             \
  static void _kern_clip_##TE(const char *a, char *out, size_t n, intptr_t sa, \
                              intptr_t so, double min, double max) {           \
    const CT lo = (CT)min;                                                     \
    const CT hi = (CT)max;                                                     \
    const intptr_t es = (intptr_t)sizeof(CT);                                  \
    if (sa == es && so == es && a != out) {                                    \
      const CT *restrict pa = (const CT *)a;                                   \
      CT *restrict po = (CT *)out;                                             \
      NUMC_OMP_FOR(                                                            \
          n, sizeof(CT), for (size_t i = 0; i < n; i++) {                      \
            CT v = pa[i];                                                      \
            po[i] = (v < lo) ? lo : (v > hi) ? hi : v;                         \
          });                                                                  \
    } else if (sa == es && so == es) {                                         \
      CT *restrict p = (CT *)a;                                                \
      NUMC_OMP_FOR(                                                            \
          n, sizeof(CT), for (size_t i = 0; i < n; i++) {                      \
            CT v = p[i];                                                       \
            p[i] = (v < lo) ? lo : (v > hi) ? hi : v;                          \
          });                                                                  \
    } else if (sa == es) {                                                     \
      const CT *restrict pa = (const CT *)a;                                   \
      NUMC_OMP_FOR(                                                            \
          n, sizeof(CT), for (size_t i = 0; i < n; i++) {                      \
            CT v = pa[i];                                                      \
            *(CT *)(out + i * so) = (v < lo) ? lo : (v > hi) ? hi : v;         \
          });                                                                  \
    } else if (so == es) {                                                     \
      CT *restrict po = (CT *)out;                                             \
      NUMC_OMP_FOR(                                                            \
          n, sizeof(CT), for (size_t i = 0; i < n; i++) {                      \
            __builtin_prefetch(a + (i + 16) * sa, 0, 3);                       \
            CT v = *(const CT *)(a + i * sa);                                  \
            po[i] = (v < lo) ? lo : (v > hi) ? hi : v;                         \
          });                                                                  \
    } else {                                                                   \
      for (size_t i = 0; i < n; i++) {                                         \
        __builtin_prefetch(a + (i + 16) * sa, 0, 3);                           \
        CT v = *(const CT *)(a + i * sa);                                      \
        *(CT *)(out + i * so) = (v < lo) ? lo : (v > hi) ? hi : v;             \
      }                                                                        \
    }                                                                          \
  }

#define DEFINE_QUATERNARY_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, EXPR)            \
  static void _kern_##OP_NAME##_##TYPE_ENUM(                                  \
      const char *a, const char *b, const char *c, char *out, size_t n,       \
      intptr_t sa, intptr_t sb, intptr_t sc, intptr_t so) {                   \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                             \
    if (sa == es && sb == es && sc == es && so == es) {                       \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                          \
      const C_TYPE *restrict pb = (const C_TYPE *)b;                          \
      const C_TYPE *restrict pc = (const C_TYPE *)c;                          \
      C_TYPE *restrict po = (C_TYPE *)out;                                    \
      NUMC_OMP_FOR(                                                           \
          n, sizeof(C_TYPE), for (size_t i = 0; i < n; i++) {                 \
            C_TYPE in_a = pa[i];                                              \
            C_TYPE in_b = pb[i];                                              \
            C_TYPE in_c = pc[i];                                              \
            po[i] = (EXPR);                                                   \
          });                                                                 \
    } else {                                                                  \
      for (size_t base = 0; base < n; base += NUMC_TILE_SIZE) {               \
        size_t chunk = n - base < NUMC_TILE_SIZE ? n - base : NUMC_TILE_SIZE; \
        C_TYPE abuf[NUMC_TILE_SIZE], bbuf[NUMC_TILE_SIZE],                    \
            cbuf[NUMC_TILE_SIZE], obuf[NUMC_TILE_SIZE];                       \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(a + (base + i + 16) * sa, 0, 3);                 \
          abuf[i] = *(const C_TYPE *)(a + (base + i) * sa);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(b + (base + i + 16) * sb, 0, 3);                 \
          bbuf[i] = *(const C_TYPE *)(b + (base + i) * sb);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(c + (base + i + 16) * sc, 0, 3);                 \
          cbuf[i] = *(const C_TYPE *)(c + (base + i) * sc);                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          C_TYPE in_a = abuf[i];                                              \
          C_TYPE in_b = bbuf[i];                                              \
          C_TYPE in_c = cbuf[i];                                              \
          obuf[i] = (EXPR);                                                   \
        }                                                                     \
        for (size_t i = 0; i < chunk; i++) {                                  \
          __builtin_prefetch(out + (base + i + 16) * so, 1, 3);               \
          *(C_TYPE *)(out + (base + i) * so) = obuf[i];                       \
        }                                                                     \
      }                                                                       \
    }                                                                         \
  }

#define E(OP, TE) [TE] = _kern_##OP##_##TE

#endif
