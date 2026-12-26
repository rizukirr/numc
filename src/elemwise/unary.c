#include "dispatch.h"
#include "unary_dispatch.h"
#include "math_helpers.h"
#include <math.h>
#include <numc/math.h>

#include "arch_dispatch.h"
#if NUMC_HAVE_AVX512
#include "intrinsics/elemwise_avx2.h"
#include "intrinsics/elemwise_avx512.h"
#include "intrinsics/math_avx512.h"
#elif NUMC_HAVE_AVX2
#include "intrinsics/elemwise_avx2.h"
#include "intrinsics/math_avx2.h"
#elif NUMC_HAVE_SVE
#include "intrinsics/elemwise_sve.h"
#include "intrinsics/math_sve.h"
#elif NUMC_HAVE_NEON
#include "intrinsics/elemwise_neon.h"
#include "intrinsics/math_neon.h"
#endif
#if NUMC_HAVE_RVV
#include "intrinsics/elemwise_rvv.h"
#include "intrinsics/math_rvv.h"
#endif

/* -- Stamp unary neg loop typed kernels --------------------*/

/* neg: all 10 types, native - */
#define STAMP_NEG(TE, CT) DEFINE_UNARY_KERNEL(neg, TE, CT, -in1)
GENERATE_NUMC_TYPES(STAMP_NEG)
#undef STAMP_NEG

/* -- Stamp unary abs loop typed kernels --------------------*/

/* Signed types: conditional negate */
#define STAMP_ABS(TE, CT) \
  DEFINE_UNARY_KERNEL(abs, TE, CT, (CT)(in1 < 0 ? -in1 : in1))
GENERATE_SIGNED_INT8_INT16_INT32_NUMC_TYPES(STAMP_ABS)
GENERATE_SIGNED_64BIT_NUMC_TYPES(STAMP_ABS)
#undef STAMP_ABS
/* Unsigned types: identity, for views */
#define STAMP_ABS(TE, CT) DEFINE_UNARY_KERNEL(abs, TE, CT, in1)
GENERATE_UNSIGNED_INT_NUMC_TYPES(STAMP_ABS)
#undef STAMP_ABS
/* Float types: branchless conditional */
DEFINE_UNARY_KERNEL(abs, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32,
                    (NUMC_FLOAT32)(in1 < 0.0f ? -in1 : in1))
DEFINE_UNARY_KERNEL(abs, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64,
                    (NUMC_FLOAT64)(in1 < 0.0 ? -in1 : in1))

/* -- Stamp out log loop kernels (stride-aware, wrapping scalar bit-manip) -- */

/* Integers have no -inf or NaN: log of 0 or less gives 0. */

/* < 32-bit integers: cast through float */
#define STAMP_LOG_SMALL(TE, CT)           \
  DEFINE_UNARY_KERNEL_NOSIMD(log, TE, CT, \
                             in1 > 0 ? (CT)_log_f32((float)in1) : 0)
GENERATE_INT8_INT16_NUMC_TYPES(STAMP_LOG_SMALL)
#undef STAMP_LOG_SMALL

/* 32-bit integers: cast through double */
#define STAMP_LOG_I32(TE, CT)             \
  DEFINE_UNARY_KERNEL_NOSIMD(log, TE, CT, \
                             in1 > 0 ? (CT)_log_f64((double)in1) : 0)
GENERATE_INT32_NUMC_TYPES(STAMP_LOG_I32)
#undef STAMP_LOG_I32

/* 64-bit integers: cast through double */
#define STAMP_LOG_I64(TE, CT)             \
  DEFINE_UNARY_KERNEL_NOSIMD(log, TE, CT, \
                             in1 > 0 ? (CT)_log_f64((double)in1) : 0)
GENERATE_SIGNED_64BIT_NUMC_TYPES(STAMP_LOG_I64)
#undef STAMP_LOG_I64
DEFINE_UNARY_KERNEL_NOSIMD(log, NUMC_DTYPE_UINT64, NUMC_UINT64,
                           in1 > 0 ? (NUMC_UINT64)_log_f64((double)in1) : 0)

/* float types: SIMD fast path on AVX2, scalar fallback otherwise */
#if NUMC_HAVE_AVX512
static void _simd_log_f32(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
      _mm512_storeu_ps(po + i, _mm512_log_ps(_mm512_loadu_ps(pa + i)));
    for (; i < n; i++)
      po[i] = _log_f32(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _log_f32(in1);
    }
  }
}

static void _simd_log_f64(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
      _mm512_storeu_pd(po + i, _mm512_log_pd(_mm512_loadu_pd(pa + i)));
    for (; i < n; i++)
      po[i] = _log_f64(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _log_f64(in1);
    }
  }
}
#elif NUMC_HAVE_AVX2
static void _simd_log_f32(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      __m256 va = _mm256_loadu_ps(pa + i);
      _mm256_storeu_ps(po + i, _mm256_log_ps(va));
    }
    for (; i < n; i++)
      po[i] = _log_f32(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _log_f32(in1);
    }
  }
}

static void _simd_log_f64(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
      __m256d va = _mm256_loadu_pd(pa + i);
      _mm256_storeu_pd(po + i, _mm256_log_pd(va));
    }
    for (; i < n; i++)
      po[i] = _log_f64(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _log_f64(in1);
    }
  }
}
#elif NUMC_HAVE_SVE
static void _simd_log_f32(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t vl = svcntw();
    for (size_t i = 0; i < n; i += vl) {
      svbool_t pg = svwhilelt_b32((uint32_t)i, (uint32_t)n);
      svfloat32_t va = svld1_f32(pg, pa + i);
      svst1_f32(pg, po + i, _sve_log_f32(va));
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _log_f32(in1);
    }
  }
}

static void _simd_log_f64(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t vl = svcntd();
    for (size_t i = 0; i < n; i += vl) {
      svbool_t pg = svwhilelt_b64((uint32_t)i, (uint32_t)n);
      svfloat64_t va = svld1_f64(pg, pa + i);
      svst1_f64(pg, po + i, _sve_log_f64(va));
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _log_f64(in1);
    }
  }
}
#elif NUMC_HAVE_NEON
static void _simd_log_f32(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
      float32x4_t va = vld1q_f32(pa + i);
      vst1q_f32(po + i, _neon_log_f32(va));
    }
    for (; i < n; i++)
      po[i] = _log_f32(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _log_f32(in1);
    }
  }
}

static void _simd_log_f64(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
      float64x2_t va = vld1q_f64(pa + i);
      vst1q_f64(po + i, _neon_log_f64(va));
    }
    for (; i < n; i++)
      po[i] = _log_f64(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _log_f64(in1);
    }
  }
}
#elif NUMC_HAVE_RVV
static void _simd_log_f32(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t vl;
    for (size_t i = 0; i < n; i += vl) {
      vl = __riscv_vsetvl_e32m4(n - i);
      vfloat32m4_t va = __riscv_vle32_v_f32m4(pa + i, vl);
      __riscv_vse32_v_f32m4(po + i, _rvv_log_f32(va, vl), vl);
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _log_f32(in1);
    }
  }
}

static void _simd_log_f64(const char *a, char *out, size_t n, intptr_t sa,
                          intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t vl;
    for (size_t i = 0; i < n; i += vl) {
      vl = __riscv_vsetvl_e64m4(n - i);
      vfloat64m4_t va = __riscv_vle64_v_f64m4(pa + i, vl);
      __riscv_vse64_v_f64m4(po + i, _rvv_log_f64(va, vl), vl);
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _log_f64(in1);
    }
  }
}
#else
DEFINE_UNARY_KERNEL_NOSIMD(log, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32, _log_f32(in1))
DEFINE_UNARY_KERNEL_NOSIMD(log, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64, _log_f64(in1))
#endif

#if NUMC_HAVE_AVX512 || NUMC_HAVE_AVX2 || NUMC_HAVE_SVE || NUMC_HAVE_NEON || \
    NUMC_HAVE_RVV
/* noinline keeps this loop out of the threaded wrapper, see below. */
#define DEFINE_LOG_KERNEL(TE, CT, SFX)                                        \
  __attribute__((noinline)) static void _kern_log_##TE(                       \
      const char *a, char *out, size_t n, intptr_t sa, intptr_t so) {         \
    const intptr_t es = (intptr_t)sizeof(CT);                                 \
    if (sa != es || so != es) {                                               \
      _simd_log_##SFX(a, out, n, sa, so);                                     \
      return;                                                                 \
    }                                                                         \
    const CT *pa = (const CT *)a;                                             \
    CT *po = (CT *)out;                                                       \
    for (size_t i = 0; i < n; i += NUMC_MATH_BLOCK) {                         \
      size_t m = n - i < NUMC_MATH_BLOCK ? n - i : NUMC_MATH_BLOCK;           \
      if (_all_normal_##SFX(pa + i, m)) {                                     \
        _simd_log_##SFX((const char *)(pa + i), (char *)(po + i), m, es, es); \
      } else {                                                                \
        CT tmp[NUMC_MATH_BLOCK];                                              \
        _simd_log_##SFX((const char *)(pa + i), (char *)tmp, m, es, es);      \
        for (size_t j = 0; j < m; j++)                                        \
          if (!_all_normal_##SFX(pa + i + j, 1))                              \
            tmp[j] = _log_##SFX(pa[i + j]);                                   \
        memcpy(po + i, tmp, m * sizeof(CT));                                  \
      }                                                                       \
    }                                                                         \
  }
DEFINE_LOG_KERNEL(NUMC_DTYPE_FLOAT32, NUMC_FLOAT32, f32)
DEFINE_LOG_KERNEL(NUMC_DTYPE_FLOAT64, NUMC_FLOAT64, f64)
#undef DEFINE_LOG_KERNEL
#endif

/* -- Stamp out exp loop kernels --------------------------------------- */

/* int8/int16/uint8/uint16: cast through float32 */
#define STAMP_EXP_SMALL(TE, CT) \
  DEFINE_UNARY_KERNEL_NOSIMD(exp, TE, CT, (CT)_exp_f32((float)in1))
GENERATE_INT8_INT16_NUMC_TYPES(STAMP_EXP_SMALL)
#undef STAMP_EXP_SMALL

/* int32/uint32: cast through float64 */
#define STAMP_EXP_I32(TE, CT) \
  DEFINE_UNARY_KERNEL_NOSIMD(exp, TE, CT, (CT)_exp_f64((double)in1))
GENERATE_INT32_NUMC_TYPES(STAMP_EXP_I32)
#undef STAMP_EXP_I32

/* int64: cast through float64 */
#define STAMP_EXP_I64(TE, CT) \
  DEFINE_UNARY_KERNEL_NOSIMD(exp, TE, CT, (CT)_exp_f64((double)in1))
GENERATE_SIGNED_64BIT_NUMC_TYPES(STAMP_EXP_I64)
#undef STAMP_EXP_I64

/* uint64: explicit — no X-macro covers just uint64 */
DEFINE_UNARY_KERNEL_NOSIMD(exp, NUMC_DTYPE_UINT64, NUMC_UINT64,
                           (NUMC_UINT64)_exp_f64((double)in1))

/* noinline keeps these loops out of the threaded wrapper, see below. */
#if NUMC_HAVE_AVX512 || NUMC_HAVE_AVX2 || NUMC_HAVE_SVE || NUMC_HAVE_NEON || \
    NUMC_HAVE_RVV
__attribute__((noinline)) static void
_kern_exp_NUMC_DTYPE_FLOAT32(const char *a, char *out, size_t n, intptr_t sa,
                             intptr_t so);
__attribute__((noinline)) static void
_kern_exp_NUMC_DTYPE_FLOAT64(const char *a, char *out, size_t n, intptr_t sa,
                             intptr_t so);
#endif

/* float32/float64: SIMD fast path on AVX2, scalar fallback */
#if NUMC_HAVE_AVX512
static void _kern_exp_NUMC_DTYPE_FLOAT32(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
      _mm512_storeu_ps(po + i, _mm512_exp_ps(_mm512_loadu_ps(pa + i)));
    for (; i < n; i++)
      po[i] = _exp_f32(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _exp_f32(in1);
    }
  }
}

static void _kern_exp_NUMC_DTYPE_FLOAT64(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
      _mm512_storeu_pd(po + i, _mm512_exp_pd(_mm512_loadu_pd(pa + i)));
    for (; i < n; i++)
      po[i] = _exp_f64(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _exp_f64(in1);
    }
  }
}
#elif NUMC_HAVE_AVX2
static void _kern_exp_NUMC_DTYPE_FLOAT32(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      __m256 va = _mm256_loadu_ps(pa + i);
      _mm256_storeu_ps(po + i, _mm256_exp_ps(va));
    }
    for (; i < n; i++)
      po[i] = _exp_f32(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _exp_f32(in1);
    }
  }
}

static void _kern_exp_NUMC_DTYPE_FLOAT64(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
      __m256d va = _mm256_loadu_pd(pa + i);
      _mm256_storeu_pd(po + i, _mm256_exp_pd(va));
    }
    for (; i < n; i++)
      po[i] = _exp_f64(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _exp_f64(in1);
    }
  }
}
#elif NUMC_HAVE_SVE
static void _kern_exp_NUMC_DTYPE_FLOAT32(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t vl = svcntw();
    for (size_t i = 0; i < n; i += vl) {
      svbool_t pg = svwhilelt_b32((uint32_t)i, (uint32_t)n);
      svfloat32_t va = svld1_f32(pg, pa + i);
      svst1_f32(pg, po + i, _sve_exp_f32(va));
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _exp_f32(in1);
    }
  }
}

static void _kern_exp_NUMC_DTYPE_FLOAT64(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t vl = svcntd();
    for (size_t i = 0; i < n; i += vl) {
      svbool_t pg = svwhilelt_b64((uint32_t)i, (uint32_t)n);
      svfloat64_t va = svld1_f64(pg, pa + i);
      svst1_f64(pg, po + i, _sve_exp_f64(va));
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _exp_f64(in1);
    }
  }
}
#elif NUMC_HAVE_NEON
static void _kern_exp_NUMC_DTYPE_FLOAT32(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
      float32x4_t va = vld1q_f32(pa + i);
      vst1q_f32(po + i, _neon_exp_f32(va));
    }
    for (; i < n; i++)
      po[i] = _exp_f32(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _exp_f32(in1);
    }
  }
}

static void _kern_exp_NUMC_DTYPE_FLOAT64(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
      float64x2_t va = vld1q_f64(pa + i);
      vst1q_f64(po + i, _neon_exp_f64(va));
    }
    for (; i < n; i++)
      po[i] = _exp_f64(pa[i]);
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _exp_f64(in1);
    }
  }
}
#elif NUMC_HAVE_RVV
static void _kern_exp_NUMC_DTYPE_FLOAT32(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(float);
  if (sa == es && so == es) {
    const float *pa = (const float *)a;
    float *po = (float *)out;
    size_t vl;
    for (size_t i = 0; i < n; i += vl) {
      vl = __riscv_vsetvl_e32m4(n - i);
      vfloat32m4_t va = __riscv_vle32_v_f32m4(pa + i, vl);
      __riscv_vse32_v_f32m4(po + i, _rvv_exp_f32(va, vl), vl);
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      float in1 = *(const float *)(a + i * sa);
      *(float *)(out + i * so) = _exp_f32(in1);
    }
  }
}

static void _kern_exp_NUMC_DTYPE_FLOAT64(const char *a, char *out, size_t n,
                                         intptr_t sa, intptr_t so) {
  const intptr_t es = (intptr_t)sizeof(double);
  if (sa == es && so == es) {
    const double *pa = (const double *)a;
    double *po = (double *)out;
    size_t vl;
    for (size_t i = 0; i < n; i += vl) {
      vl = __riscv_vsetvl_e64m4(n - i);
      vfloat64m4_t va = __riscv_vle64_v_f64m4(pa + i, vl);
      __riscv_vse64_v_f64m4(po + i, _rvv_exp_f64(va, vl), vl);
    }
  } else {
    for (size_t i = 0; i < n; i++) {
      double in1 = *(const double *)(a + i * sa);
      *(double *)(out + i * so) = _exp_f64(in1);
    }
  }
}
#else
DEFINE_UNARY_KERNEL_NOSIMD(exp, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32, _exp_f32(in1))
DEFINE_UNARY_KERNEL_NOSIMD(exp, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64, _exp_f64(in1))
#endif

/* -- Threaded float exp and log ------------------------------------ */

/* The NOSIMD kernels of the other builds thread by themselves. */
#if NUMC_HAVE_AVX512 || NUMC_HAVE_AVX2 || NUMC_HAVE_SVE || NUMC_HAVE_NEON || \
    NUMC_HAVE_RVV
/* The parallel region has its own function: in the wrapper it would make small
 * arrays pay for a stack frame and, with clang, an OpenMP runtime call. */
#define DEFINE_THREADED_KERNEL(OP, TE, CT)                                     \
  __attribute__((noinline)) static void _ranges_##OP##_##TE(                   \
      const char *a, char *out, size_t n) {                                    \
    const intptr_t es = (intptr_t)sizeof(CT);                                  \
    NUMC_OMP_RANGES(n, sizeof(CT), start, len,                                 \
                    _kern_##OP##_##TE(a + start * sizeof(CT),                  \
                                      out + start * sizeof(CT), len, es, es)); \
  }                                                                            \
  static void _threaded_##OP##_##TE(const char *a, char *out, size_t n,        \
                                    intptr_t sa, intptr_t so) {                \
    const intptr_t es = (intptr_t)sizeof(CT);                                  \
    if (n >= NUMC_OMP_BYTE_THRESHOLD / sizeof(CT) && sa == es && so == es)     \
      _ranges_##OP##_##TE(a, out, n);                                          \
    else                                                                       \
      _kern_##OP##_##TE(a, out, n, sa, so);                                    \
  }
DEFINE_THREADED_KERNEL(log, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32)
DEFINE_THREADED_KERNEL(log, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64)
DEFINE_THREADED_KERNEL(exp, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32)
DEFINE_THREADED_KERNEL(exp, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64)
#undef DEFINE_THREADED_KERNEL
#define E_FLOAT(OP, TE) [TE] = _threaded_##OP##_##TE
#else
#define E_FLOAT(OP, TE) E(OP, TE)
#endif

/* -- sqrt kernels ----------------------------------------------------
 * Negative integers become 0, because casting NaN to an integer is undefined.
 * Integers below 32 bits go through float, the rest through double. */

/* signed small: clamp negative to 0, cast through float32 */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_INT8, NUMC_INT8,
                    (NUMC_INT8)sqrtf((float)(in1 < 0 ? 0 : in1)))
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_INT16, NUMC_INT16,
                    (NUMC_INT16)sqrtf((float)(in1 < 0 ? 0 : in1)))

/* unsigned small: cast through float32 */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_UINT8, NUMC_UINT8,
                    (NUMC_UINT8)sqrtf((float)in1))
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_UINT16, NUMC_UINT16,
                    (NUMC_UINT16)sqrtf((float)in1))

/* int32: clamp, cast through float64 */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_INT32, NUMC_INT32,
                    (NUMC_INT32)sqrt((double)(in1 < 0 ? 0 : in1)))

/* uint32: cast through float64 */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_UINT32, NUMC_UINT32,
                    (NUMC_UINT32)sqrt((double)in1))

/* int64: clamp, cast through float64 */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_INT64, NUMC_INT64,
                    (NUMC_INT64)sqrt((double)(in1 < 0 ? 0 : in1)))

/* uint64: cast through float64 */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_UINT64, NUMC_UINT64,
                    (NUMC_UINT64)sqrt((double)in1))

/* float32: sqrtf -> hardware vsqrtps (auto-vectorized) */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_FLOAT32, NUMC_FLOAT32, sqrtf(in1))

/* float64: sqrt -> hardware vsqrtpd (auto-vectorized) */
DEFINE_UNARY_KERNEL(sqrt, NUMC_DTYPE_FLOAT64, NUMC_FLOAT64, sqrt(in1))

/* -- Dispatch tables (dtype -> kernel) ------------------------------- */

static const NumcUnaryKernel neg_table[] = {
    E(neg, NUMC_DTYPE_INT8),    E(neg, NUMC_DTYPE_INT16),
    E(neg, NUMC_DTYPE_INT32),   E(neg, NUMC_DTYPE_INT64),
    E(neg, NUMC_DTYPE_UINT8),   E(neg, NUMC_DTYPE_UINT16),
    E(neg, NUMC_DTYPE_UINT32),  E(neg, NUMC_DTYPE_UINT64),
    E(neg, NUMC_DTYPE_FLOAT32), E(neg, NUMC_DTYPE_FLOAT64),
};

static const NumcUnaryKernel abs_table[] = {
    E(abs, NUMC_DTYPE_INT8),    E(abs, NUMC_DTYPE_INT16),
    E(abs, NUMC_DTYPE_INT32),   E(abs, NUMC_DTYPE_INT64),
    E(abs, NUMC_DTYPE_UINT8),   E(abs, NUMC_DTYPE_UINT16),
    E(abs, NUMC_DTYPE_UINT32),  E(abs, NUMC_DTYPE_UINT64),
    E(abs, NUMC_DTYPE_FLOAT32), E(abs, NUMC_DTYPE_FLOAT64),
};

/* -- SIMD fast-path dispatch for unary ops ----------------------- */

#if NUMC_HAVE_AVX512 || NUMC_HAVE_AVX2 || NUMC_HAVE_SVE || NUMC_HAVE_NEON || \
    NUMC_HAVE_RVV

static const FastUnKern neg_fast_table[] = {
    [NUMC_DTYPE_INT8] = FUN(neg, i8),     [NUMC_DTYPE_INT16] = FUN(neg, i16),
    [NUMC_DTYPE_INT32] = FUN(neg, i32),   [NUMC_DTYPE_INT64] = FUN(neg, i64),
    [NUMC_DTYPE_UINT8] = FUN(neg, u8),    [NUMC_DTYPE_UINT16] = FUN(neg, u16),
    [NUMC_DTYPE_UINT32] = FUN(neg, u32),  [NUMC_DTYPE_UINT64] = FUN(neg, u64),
    [NUMC_DTYPE_FLOAT32] = FUN(neg, f32), [NUMC_DTYPE_FLOAT64] = FUN(neg, f64),
};

static const FastUnKern abs_fast_table[] = {
    [NUMC_DTYPE_INT8] = FUN(abs, i8),     [NUMC_DTYPE_INT16] = FUN(abs, i16),
    [NUMC_DTYPE_INT32] = FUN(abs, i32),   [NUMC_DTYPE_INT64] = FUN(abs, i64),
    [NUMC_DTYPE_FLOAT32] = FUN(abs, f32), [NUMC_DTYPE_FLOAT64] = FUN(abs, f64),
};

#endif /* SIMD available */

static const NumcUnaryKernel log_table[] = {
    E(log, NUMC_DTYPE_INT8),          E(log, NUMC_DTYPE_INT16),
    E(log, NUMC_DTYPE_INT32),         E(log, NUMC_DTYPE_INT64),
    E(log, NUMC_DTYPE_UINT8),         E(log, NUMC_DTYPE_UINT16),
    E(log, NUMC_DTYPE_UINT32),        E(log, NUMC_DTYPE_UINT64),
    E_FLOAT(log, NUMC_DTYPE_FLOAT32), E_FLOAT(log, NUMC_DTYPE_FLOAT64),
};

static const NumcUnaryKernel exp_table[] = {
    E(exp, NUMC_DTYPE_INT8),          E(exp, NUMC_DTYPE_INT16),
    E(exp, NUMC_DTYPE_INT32),         E(exp, NUMC_DTYPE_INT64),
    E(exp, NUMC_DTYPE_UINT8),         E(exp, NUMC_DTYPE_UINT16),
    E(exp, NUMC_DTYPE_UINT32),        E(exp, NUMC_DTYPE_UINT64),
    E_FLOAT(exp, NUMC_DTYPE_FLOAT32), E_FLOAT(exp, NUMC_DTYPE_FLOAT64),
};

static const NumcUnaryKernel sqrt_table[] = {
    E(sqrt, NUMC_DTYPE_INT8),    E(sqrt, NUMC_DTYPE_INT16),
    E(sqrt, NUMC_DTYPE_INT32),   E(sqrt, NUMC_DTYPE_INT64),
    E(sqrt, NUMC_DTYPE_UINT8),   E(sqrt, NUMC_DTYPE_UINT16),
    E(sqrt, NUMC_DTYPE_UINT32),  E(sqrt, NUMC_DTYPE_UINT64),
    E(sqrt, NUMC_DTYPE_FLOAT32), E(sqrt, NUMC_DTYPE_FLOAT64),
};

/* -- Public API, Unary ops -------------------------------------------- */

#define DEFINE_ELEMWISE_UNARY(NAME, TABLE)        \
  int numc_##NAME(NumcArray *a, NumcArray *out) { \
    int err = _check_unary(a, out);               \
    if (err)                                      \
      return err;                                 \
    return _unary_op(a, out, TABLE);              \
  }                                               \
  int numc_##NAME##_inplace(NumcArray *a) {       \
    return _unary_op_inplace(a, TABLE);           \
  }

/* abs: unsigned types are their own absolute value. Contiguous arrays are
 * copied and in-place is a no-op. */
static inline bool _dtype_is_unsigned(NumcDType dt) {
  return dt == NUMC_DTYPE_UINT8 || dt == NUMC_DTYPE_UINT16 ||
         dt == NUMC_DTYPE_UINT32 || dt == NUMC_DTYPE_UINT64;
}

#if NUMC_HAVE_AVX512 || NUMC_HAVE_AVX2 || NUMC_HAVE_SVE || NUMC_HAVE_NEON || \
    NUMC_HAVE_RVV

DEFINE_UNARY_SIMD(neg, neg_fast_table, neg_table)

int numc_abs(NumcArray *a, NumcArray *out) {
  int err = _check_unary(a, out);
  if (err)
    return err;
  if (_dtype_is_unsigned(a->dtype) && a->is_contiguous && out->is_contiguous) {
    memcpy(out->data, a->data, a->capacity);
    return 0;
  }
  if (a->is_contiguous && out->is_contiguous) {
    FastUnKern kern = abs_fast_table[a->dtype];
    if (kern) {
      size_t n = a->size, es = a->elem_size, total = n * es;
      int nt = (int)(total / NUMC_OMP_BYTES_PER_THREAD);
      NUMC_OMP_CAP_THREADS(nt);
      if (nt >= 2) {
        size_t chunk = (n + (size_t)nt - 1) / (size_t)nt;
        NUMC_PRAGMA(omp parallel for schedule(static) num_threads(nt))
        for (int t = 0; t < nt; t++) {
          size_t s = (size_t)t * chunk;
          size_t e = s + chunk;
          if (e > n)
            e = n;
          if (s < n)
            kern((const char *)a->data + s * es, (char *)out->data + s * es,
                 e - s);
        }
      } else {
        kern(a->data, out->data, n);
      }
      return 0;
    }
  }
  return _unary_op(a, out, abs_table);
}

int numc_abs_inplace(NumcArray *a) {
  if (!a) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "abs_inplace: arr is NULL");
    return NUMC_ERR_NULL;
  }
  if (_dtype_is_unsigned(a->dtype))
    return 0;
  if (a->is_contiguous) {
    FastUnKern kern = abs_fast_table[a->dtype];
    if (kern) {
      size_t n = a->size, es = a->elem_size, total = n * es;
      int nt = (int)(total / NUMC_OMP_BYTES_PER_THREAD);
      NUMC_OMP_CAP_THREADS(nt);
      if (nt >= 2) {
        size_t chunk = (n + (size_t)nt - 1) / (size_t)nt;
        NUMC_PRAGMA(omp parallel for schedule(static) num_threads(nt))
        for (int t = 0; t < nt; t++) {
          size_t s = (size_t)t * chunk;
          size_t e = s + chunk;
          if (e > n)
            e = n;
          if (s < n)
            kern((const char *)a->data + s * es, (char *)a->data + s * es,
                 e - s);
        }
      } else {
        kern(a->data, a->data, n);
      }
      return 0;
    }
  }
  return _unary_op_inplace(a, abs_table);
}

#else /* No SIMD available */

DEFINE_ELEMWISE_UNARY(neg, neg_table)

int numc_abs(NumcArray *a, NumcArray *out) {
  int err = _check_unary(a, out);
  if (err)
    return err;
  if (_dtype_is_unsigned(a->dtype) && a->is_contiguous && out->is_contiguous) {
    memcpy(out->data, a->data, a->capacity);
    return 0;
  }
  return _unary_op(a, out, abs_table);
}

int numc_abs_inplace(NumcArray *a) {
  if (!a) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "abs_inplace: arr is NULL");
    return NUMC_ERR_NULL;
  }
  if (_dtype_is_unsigned(a->dtype))
    return 0;
  return _unary_op_inplace(a, abs_table);
}

#endif
DEFINE_ELEMWISE_UNARY(log, log_table)
DEFINE_ELEMWISE_UNARY(exp, exp_table)
DEFINE_ELEMWISE_UNARY(sqrt, sqrt_table)
