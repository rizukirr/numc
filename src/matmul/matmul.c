#include "dispatch.h"
#include "kernel.h"
#include "numc/dtype.h"
#include "numc/math.h"
#include "internal.h"
#include "arch_dispatch.h"

#include <stdio.h>
#include <string.h>

#if NUMC_HAVE_AVX2
#include "intrinsics/gemm_avx2.h"
#include "intrinsics/gemmsup_avx2.h"
#endif

#if NUMC_HAVE_NEON && !NUMC_HAVE_SVE
#include "intrinsics/gemmsup_neon.h"
#endif

#if NUMC_HAVE_SVE
#include "intrinsics/gemmsup_sve.h"
#endif

#if NUMC_HAVE_RVV
#include "intrinsics/gemmsup_rvv.h"
#endif

#if NUMC_HAVE_AVX512
#include "intrinsics/gemm_avx512.h"
#include "intrinsics/gemmsup_avx512.h"
#endif

#if NUMC_HAVE_NEON
#include "intrinsics/gemm_neon.h"
#endif

#if NUMC_HAVE_SVE
#include "intrinsics/gemm_sve.h"
#endif

#if NUMC_HAVE_RVV
#include "intrinsics/gemm_rvv.h"
#endif

/* Keep idle OpenMP threads spinning for 200 ms, the MKL default. If libomp puts
 * them to sleep at once, waking them costs 40 to 70 ms, far more than a small
 * matmul. Must run before the first parallel region. User settings win. */
#ifdef HAVE_OMP
#if defined(_WIN32) || defined(_WIN64)
#include <stdlib.h>
#pragma section(".CRT$XCU", read)
static void _numc_omp_init(void) {
  if (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY")) {
    _putenv_s("KMP_BLOCKTIME", "200");
  }
}
__declspec(allocate(".CRT$XCU")) static void (*_numc_omp_init_p)(void) =
    _numc_omp_init;
#else
[[gnu::constructor]] static void _numc_omp_init(void) {
  if (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY")) {
    setenv("KMP_BLOCKTIME", "200", 0);
  }
}
#endif
#endif

void _numc_runtime_init(void) {
#ifdef HAVE_OMP
/* An empty region starts the threads, which takes about 50 ms. */
#pragma omp parallel
  { (void)0; }
#endif
}

/* -- SIMD gemm wrappers -------------------------------------------- */

/* Returns 0, or NUMC_ERR_MALLOC with out untouched. */
typedef int (*GemmSimdKernel)(const void *a, const void *b, void *out, size_t M,
                              size_t K, size_t N, intptr_t rsa, intptr_t csa,
                              intptr_t rsb, intptr_t rso);

/* For drivers that return a code */
#define GEMM_WRAP(name, CT, fn)                                                \
  static int name(const void *a, const void *b, void *out, size_t M, size_t K, \
                  size_t N, intptr_t rsa, intptr_t csa, intptr_t rsb,          \
                  intptr_t rso) {                                              \
    return fn((const CT *)a, (const CT *)b, (CT *)out, M, K, N, rsa, csa, rsb, \
              rso);                                                            \
  }

/* For drivers that allocate nothing */
#define GEMM_WRAP_VOID(name, CT, fn)                                           \
  static int name(const void *a, const void *b, void *out, size_t M, size_t K, \
                  size_t N, intptr_t rsa, intptr_t csa, intptr_t rsb,          \
                  intptr_t rso) {                                              \
    fn((const CT *)a, (const CT *)b, (CT *)out, M, K, N, rsa, csa, rsb, rso);  \
    return 0;                                                                  \
  }

#if NUMC_HAVE_AVX2
GEMM_WRAP(_gemm_i8_avx2, int8_t, gemm_i8_avx2)
GEMM_WRAP(_gemm_i16_avx2, int16_t, gemm_i16_avx2)
GEMM_WRAP(_gemm_i32_avx2, int32_t, gemm_i32_avx2)
GEMM_WRAP_VOID(_gemm_i64_avx2, int64_t, gemm_i64_avx2)
GEMM_WRAP(_gemm_u8_avx2, uint8_t, gemm_u8_avx2)
GEMM_WRAP(_gemm_u16_avx2, uint16_t, gemm_u16_avx2)
GEMM_WRAP(_gemm_u32_avx2, uint32_t, gemm_u32_avx2)
GEMM_WRAP_VOID(_gemm_u64_avx2, uint64_t, gemm_u64_avx2)
GEMM_WRAP(_gemm_f32_avx2, float, gemm_f32_avx2)
GEMM_WRAP(_gemm_f64_avx2, double, gemm_f64_avx2)
#endif

#if NUMC_HAVE_AVX512
GEMM_WRAP(_gemm_f32_avx512, float, gemm_f32_avx512)
GEMM_WRAP(_gemm_f64_avx512, double, gemm_f64_avx512)
GEMM_WRAP_VOID(_gemm_i32_avx512, int32_t, gemm_i32_avx512)
GEMM_WRAP_VOID(_gemm_u32_avx512, uint32_t, gemm_u32_avx512)
GEMM_WRAP_VOID(_gemm_i16_avx512, int16_t, gemm_i16_avx512)
GEMM_WRAP_VOID(_gemm_u16_avx512, uint16_t, gemm_u16_avx512)
GEMM_WRAP_VOID(_gemm_i64_avx512, int64_t, gemm_i64_avx512)
GEMM_WRAP_VOID(_gemm_u64_avx512, uint64_t, gemm_u64_avx512)
GEMM_WRAP_VOID(_gemm_i8_avx512, int8_t, gemm_i8_avx512)
GEMM_WRAP_VOID(_gemm_u8_avx512, uint8_t, gemm_u8_avx512)
#endif

#if NUMC_HAVE_NEON
GEMM_WRAP_VOID(_gemm_i8_neon, int8_t, gemm_i8_neon)
GEMM_WRAP_VOID(_gemm_i16_neon, int16_t, gemm_i16_neon)
GEMM_WRAP_VOID(_gemm_i32_neon, int32_t, gemm_i32_neon)
GEMM_WRAP_VOID(_gemm_i64_neon, int64_t, gemm_i64_neon)
GEMM_WRAP_VOID(_gemm_u8_neon, uint8_t, gemm_u8_neon)
GEMM_WRAP_VOID(_gemm_u16_neon, uint16_t, gemm_u16_neon)
GEMM_WRAP_VOID(_gemm_u32_neon, uint32_t, gemm_u32_neon)
GEMM_WRAP_VOID(_gemm_u64_neon, uint64_t, gemm_u64_neon)
GEMM_WRAP(_gemm_f32_neon, float, gemm_f32_neon)
GEMM_WRAP(_gemm_f64_neon, double, gemm_f64_neon)
#endif

#if NUMC_HAVE_SVE
GEMM_WRAP_VOID(_gemm_i8_sve, int8_t, gemm_i8_sve)
GEMM_WRAP_VOID(_gemm_i16_sve, int16_t, gemm_i16_sve)
GEMM_WRAP_VOID(_gemm_i32_sve, int32_t, gemm_i32_sve)
GEMM_WRAP_VOID(_gemm_i64_sve, int64_t, gemm_i64_sve)
GEMM_WRAP_VOID(_gemm_u8_sve, uint8_t, gemm_u8_sve)
GEMM_WRAP_VOID(_gemm_u16_sve, uint16_t, gemm_u16_sve)
GEMM_WRAP_VOID(_gemm_u32_sve, uint32_t, gemm_u32_sve)
GEMM_WRAP_VOID(_gemm_u64_sve, uint64_t, gemm_u64_sve)
GEMM_WRAP(_gemm_f32_sve, float, gemm_f32_sve)
GEMM_WRAP(_gemm_f64_sve, double, gemm_f64_sve)
#endif

#if NUMC_HAVE_RVV
GEMM_WRAP_VOID(_gemm_i8_rvv, int8_t, gemm_i8_rvv)
GEMM_WRAP_VOID(_gemm_i16_rvv, int16_t, gemm_i16_rvv)
GEMM_WRAP_VOID(_gemm_i32_rvv, int32_t, gemm_i32_rvv)
GEMM_WRAP_VOID(_gemm_i64_rvv, int64_t, gemm_i64_rvv)
GEMM_WRAP_VOID(_gemm_u8_rvv, uint8_t, gemm_u8_rvv)
GEMM_WRAP_VOID(_gemm_u16_rvv, uint16_t, gemm_u16_rvv)
GEMM_WRAP_VOID(_gemm_u32_rvv, uint32_t, gemm_u32_rvv)
GEMM_WRAP_VOID(_gemm_u64_rvv, uint64_t, gemm_u64_rvv)
GEMM_WRAP(_gemm_f32_rvv, float, gemm_f32_rvv)
GEMM_WRAP(_gemm_f64_rvv, double, gemm_f64_rvv)
#endif

#undef GEMM_WRAP
#undef GEMM_WRAP_VOID

/* -- SIMD gemmsup wrappers --------------------------------------- */

typedef void (*GemmSupKernel)(const void *a, const void *b, void *out, size_t M,
                              size_t K, size_t N, intptr_t rsa, intptr_t csa,
                              intptr_t rsb, intptr_t rso);

#define GEMMSUP_WRAP(name, CT, fn)                                            \
  static void name(const void *a, const void *b, void *out, size_t M,         \
                   size_t K, size_t N, intptr_t rsa, intptr_t csa,            \
                   intptr_t rsb, intptr_t rso) {                              \
    fn((const CT *)a, (const CT *)b, (CT *)out, M, K, N, rsa, csa, rsb, rso); \
  }

#if NUMC_HAVE_AVX2
GEMMSUP_WRAP(_gemmsup_i8, int8_t, gemmsup_i8_avx2)
GEMMSUP_WRAP(_gemmsup_i16, int16_t, gemmsup_i16_avx2)
GEMMSUP_WRAP(_gemmsup_i32, int32_t, gemmsup_i32_avx2)
GEMMSUP_WRAP(_gemmsup_i64, int64_t, gemmsup_i64_avx2)
GEMMSUP_WRAP(_gemmsup_u8, uint8_t, gemmsup_u8_avx2)
GEMMSUP_WRAP(_gemmsup_u16, uint16_t, gemmsup_u16_avx2)
GEMMSUP_WRAP(_gemmsup_u32, uint32_t, gemmsup_u32_avx2)
GEMMSUP_WRAP(_gemmsup_u64, uint64_t, gemmsup_u64_avx2)
GEMMSUP_WRAP(_gemmsup_f32, float, gemmsup_f32_avx2)
GEMMSUP_WRAP(_gemmsup_f64, double, gemmsup_f64_avx2)
#endif

#if NUMC_HAVE_AVX512
GEMMSUP_WRAP(_gemmsup_f32_avx512, float, gemmsup_f32_avx512)
GEMMSUP_WRAP(_gemmsup_f64_avx512, double, gemmsup_f64_avx512)
#endif

#if NUMC_HAVE_NEON && !NUMC_HAVE_SVE
GEMMSUP_WRAP(_gemmsup_f32_neon, float, gemmsup_f32_neon)
GEMMSUP_WRAP(_gemmsup_f64_neon, double, gemmsup_f64_neon)
#endif

#if NUMC_HAVE_SVE
GEMMSUP_WRAP(_gemmsup_f32_sve, float, gemmsup_f32_sve)
GEMMSUP_WRAP(_gemmsup_f64_sve, double, gemmsup_f64_sve)
#endif

#if NUMC_HAVE_RVV
GEMMSUP_WRAP(_gemmsup_f32_rvv, float, gemmsup_f32_rvv)
GEMMSUP_WRAP(_gemmsup_f64_rvv, double, gemmsup_f64_rvv)
#endif

#undef GEMMSUP_WRAP

static const GemmSupKernel gemmsup_table[NUMC_DTYPE_COUNT] = {
#if NUMC_HAVE_AVX2
    [NUMC_DTYPE_INT8] = _gemmsup_i8,
    [NUMC_DTYPE_INT16] = _gemmsup_i16,
    [NUMC_DTYPE_INT32] = _gemmsup_i32,
    [NUMC_DTYPE_INT64] = _gemmsup_i64,
    [NUMC_DTYPE_UINT8] = _gemmsup_u8,
    [NUMC_DTYPE_UINT16] = _gemmsup_u16,
    [NUMC_DTYPE_UINT32] = _gemmsup_u32,
    [NUMC_DTYPE_UINT64] = _gemmsup_u64,
    [NUMC_DTYPE_FLOAT32] = _gemmsup_f32,
    [NUMC_DTYPE_FLOAT64] = _gemmsup_f64,
#endif
#if NUMC_HAVE_AVX512
    [NUMC_DTYPE_FLOAT32] = _gemmsup_f32_avx512,
    [NUMC_DTYPE_FLOAT64] = _gemmsup_f64_avx512,
#endif
#if NUMC_HAVE_NEON && !NUMC_HAVE_SVE
    [NUMC_DTYPE_FLOAT32] = _gemmsup_f32_neon,
    [NUMC_DTYPE_FLOAT64] = _gemmsup_f64_neon,
#endif
#if NUMC_HAVE_SVE
    [NUMC_DTYPE_FLOAT32] = _gemmsup_f32_sve,
    [NUMC_DTYPE_FLOAT64] = _gemmsup_f64_sve,
#endif
#if NUMC_HAVE_RVV
    [NUMC_DTYPE_FLOAT32] = _gemmsup_f32_rvv,
    [NUMC_DTYPE_FLOAT64] = _gemmsup_f64_rvv,
#endif
};

/* Up to this many multiply-adds (M x K x N), use the kernels that skip packing.
 * Packing pays off once the matrices outgrow the cache, which wide elements do
 * at smaller sizes. AVX-512 tiles cost more to pack, so its cutoff is higher.
 * The side lengths are empirical. */
static const uint64_t gemmsup_threshold_table[NUMC_DTYPE_COUNT] = {
    [NUMC_DTYPE_INT8] = 192ULL * 192 * 192,
    [NUMC_DTYPE_INT16] = 128ULL * 128 * 128,
    [NUMC_DTYPE_INT32] = 96ULL * 96 * 96,
    [NUMC_DTYPE_INT64] = 48ULL * 48 * 48,
    [NUMC_DTYPE_UINT8] = 192ULL * 192 * 192,
    [NUMC_DTYPE_UINT16] = 128ULL * 128 * 128,
    [NUMC_DTYPE_UINT32] = 96ULL * 96 * 96,
    [NUMC_DTYPE_UINT64] = 48ULL * 48 * 48,
    [NUMC_DTYPE_FLOAT32] = 96ULL * 96 * 96,
    [NUMC_DTYPE_FLOAT64] = 48ULL * 48 * 48,
#if NUMC_HAVE_AVX512
    [NUMC_DTYPE_FLOAT32] = 128ULL * 128 * 128,
    [NUMC_DTYPE_FLOAT64] = 128ULL * 128 * 128,
#endif
};

static const GemmSimdKernel gemm_simd_table[NUMC_DTYPE_COUNT] = {
#if NUMC_HAVE_AVX2
    [NUMC_DTYPE_INT8] = _gemm_i8_avx2,
    [NUMC_DTYPE_INT16] = _gemm_i16_avx2,
    [NUMC_DTYPE_INT32] = _gemm_i32_avx2,
    [NUMC_DTYPE_INT64] = _gemm_i64_avx2,
    [NUMC_DTYPE_UINT8] = _gemm_u8_avx2,
    [NUMC_DTYPE_UINT16] = _gemm_u16_avx2,
    [NUMC_DTYPE_UINT32] = _gemm_u32_avx2,
    [NUMC_DTYPE_UINT64] = _gemm_u64_avx2,
    [NUMC_DTYPE_FLOAT32] = _gemm_f32_avx2,
    [NUMC_DTYPE_FLOAT64] = _gemm_f64_avx2,
#endif
/* A later entry replaces an earlier one. */
#if NUMC_HAVE_AVX512
    [NUMC_DTYPE_INT8] = _gemm_i8_avx512,
    [NUMC_DTYPE_INT16] = _gemm_i16_avx512,
    [NUMC_DTYPE_INT32] = _gemm_i32_avx512,
    [NUMC_DTYPE_INT64] = _gemm_i64_avx512,
    [NUMC_DTYPE_UINT8] = _gemm_u8_avx512,
    [NUMC_DTYPE_UINT16] = _gemm_u16_avx512,
    [NUMC_DTYPE_UINT32] = _gemm_u32_avx512,
    [NUMC_DTYPE_UINT64] = _gemm_u64_avx512,
    [NUMC_DTYPE_FLOAT32] = _gemm_f32_avx512,
    [NUMC_DTYPE_FLOAT64] = _gemm_f64_avx512,
#endif
#if NUMC_HAVE_NEON
    [NUMC_DTYPE_INT8] = _gemm_i8_neon,
    [NUMC_DTYPE_INT16] = _gemm_i16_neon,
    [NUMC_DTYPE_INT32] = _gemm_i32_neon,
    [NUMC_DTYPE_INT64] = _gemm_i64_neon,
    [NUMC_DTYPE_UINT8] = _gemm_u8_neon,
    [NUMC_DTYPE_UINT16] = _gemm_u16_neon,
    [NUMC_DTYPE_UINT32] = _gemm_u32_neon,
    [NUMC_DTYPE_UINT64] = _gemm_u64_neon,
    [NUMC_DTYPE_FLOAT32] = _gemm_f32_neon,
    [NUMC_DTYPE_FLOAT64] = _gemm_f64_neon,
#endif
#if NUMC_HAVE_SVE
    [NUMC_DTYPE_INT8] = _gemm_i8_sve,
    [NUMC_DTYPE_INT16] = _gemm_i16_sve,
    [NUMC_DTYPE_INT32] = _gemm_i32_sve,
    [NUMC_DTYPE_INT64] = _gemm_i64_sve,
    [NUMC_DTYPE_UINT8] = _gemm_u8_sve,
    [NUMC_DTYPE_UINT16] = _gemm_u16_sve,
    [NUMC_DTYPE_UINT32] = _gemm_u32_sve,
    [NUMC_DTYPE_UINT64] = _gemm_u64_sve,
    [NUMC_DTYPE_FLOAT32] = _gemm_f32_sve,
    [NUMC_DTYPE_FLOAT64] = _gemm_f64_sve,
#endif
#if NUMC_HAVE_RVV
    [NUMC_DTYPE_INT8] = _gemm_i8_rvv,
    [NUMC_DTYPE_INT16] = _gemm_i16_rvv,
    [NUMC_DTYPE_INT32] = _gemm_i32_rvv,
    [NUMC_DTYPE_INT64] = _gemm_i64_rvv,
    [NUMC_DTYPE_UINT8] = _gemm_u8_rvv,
    [NUMC_DTYPE_UINT16] = _gemm_u16_rvv,
    [NUMC_DTYPE_UINT32] = _gemm_u32_rvv,
    [NUMC_DTYPE_UINT64] = _gemm_u64_rvv,
    [NUMC_DTYPE_FLOAT32] = _gemm_f32_rvv,
    [NUMC_DTYPE_FLOAT64] = _gemm_f64_rvv,
#endif
};

/* -- Dispatch table for naive C23 kernels -------------------------- */

#define E(TE) [TE] = _matmul_naive_##TE
static const MatmulKernel matmul_table[] = {
    E(NUMC_DTYPE_INT8),    E(NUMC_DTYPE_INT16),  E(NUMC_DTYPE_INT32),
    E(NUMC_DTYPE_INT64),   E(NUMC_DTYPE_UINT8),  E(NUMC_DTYPE_UINT16),
    E(NUMC_DTYPE_UINT32),  E(NUMC_DTYPE_UINT64), E(NUMC_DTYPE_FLOAT32),
    E(NUMC_DTYPE_FLOAT64),
};
#undef E

/* -- Arrays that are not packed ------------------------------------ */

static inline bool _is_packed(const NumcArray *x) {
  return x->strides[1] == x->elem_size &&
         x->strides[0] == x->shape[1] * x->elem_size;
}

static void _copy_2d(char *dst, const size_t dst_strides[2], const char *src,
                     const size_t src_strides[2], const NumcArray *like) {
  for (size_t i = 0; i < like->shape[0]; i++)
    for (size_t j = 0; j < like->shape[1]; j++)
      memcpy(dst + i * dst_strides[0] + j * dst_strides[1],
             src + i * src_strides[0] + j * src_strides[1], like->elem_size);
}

/* Run matmul on packed copies of the arrays that need one. The copies do not
 * come from the arena, so threads may still share a context for reading. */
static int _matmul_on_copies(int (*matmul)(const NumcArray *, const NumcArray *,
                                           NumcArray *),
                             const NumcArray *a, const NumcArray *b,
                             NumcArray *out) {
  const NumcArray *orig[3] = {a, b, out};
  NumcArray tmp[3] = {*a, *b, *out};
  size_t strides[3][2];
  void *buf[3] = {};
  int err = 0;

  for (int i = 0; i < 3 && !err; i++) {
    const NumcArray *x = orig[i];
    if (_is_packed(x))
      continue;
    size_t bytes = x->size * x->elem_size;
    buf[i] = numc_malloc(NUMC_SIMD_ALIGN, bytes);
    if (!buf[i]) {
      NUMC_SET_ERROR(NUMC_ERR_MALLOC, "matmul: failed to allocate %zu bytes",
                     bytes);
      err = NUMC_ERR_MALLOC;
      break;
    }
    strides[i][0] = x->shape[1] * x->elem_size;
    strides[i][1] = x->elem_size;
    tmp[i].data = buf[i];
    tmp[i].strides = strides[i];
    tmp[i].capacity = bytes;
    tmp[i].is_contiguous = true;
    if (x != out)
      _copy_2d(buf[i], strides[i], x->data, x->strides, x);
  }

  if (!err)
    err = matmul(&tmp[0], &tmp[1], &tmp[2]);
  if (!err && buf[2])
    _copy_2d(out->data, out->strides, buf[2], strides[2], out);

  for (int i = 0; i < 3; i++)
    numc_free(buf[i]);
  return err;
}

int numc_matmul_naive(const NumcArray *a, const NumcArray *b, NumcArray *out) {
  int err = _check_matmul(a, b, out);
  if (err)
    return err;
  if (!_is_packed(a) || !_is_packed(b) || !_is_packed(out))
    return _matmul_on_copies(numc_matmul_naive, a, b, out);

  MatmulKernel kern = matmul_table[a->dtype];
  memset(out->data, 0, out->capacity);
  kern((const char *)a->data, (const char *)b->data, (char *)out->data,
       a->shape[0], b->shape[0], out->shape[1]);
  return 0;
}

/* -- Public Unified API -------------------------------------------- */

int numc_matmul(const NumcArray *a, const NumcArray *b, NumcArray *out) {
  int err = _check_matmul(a, b, out);
  if (err)
    return err;

  /* The SIMD kernels take any strides for a, but only a row stride for b and
   * out. */
  if (b->strides[1] != b->elem_size || out->strides[1] != out->elem_size)
    return _matmul_on_copies(numc_matmul, a, b, out);

  /* Small matrices: no packing */
  {
    size_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
    uint64_t flops = (uint64_t)m * k * n;
    GemmSupKernel sup = gemmsup_table[a->dtype];
    if (sup && flops <= gemmsup_threshold_table[a->dtype]) {
      size_t elem = numc_dtype_size(a->dtype);
      intptr_t rsa = (intptr_t)(a->strides[0] / elem);
      intptr_t csa = (intptr_t)(a->strides[1] / elem);
      intptr_t rsb = (intptr_t)(b->strides[0] / elem);
      intptr_t rso = (intptr_t)(out->strides[0] / elem);
      sup(a->data, b->data, out->data, m, k, n, rsa, csa, rsb, rso);
      return 0;
    }
  }

  /* Large matrices: packed */
  {
    GemmSimdKernel simd_kern = gemm_simd_table[a->dtype];
    if (simd_kern) {
      size_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
      size_t elem = numc_dtype_size(a->dtype);
      intptr_t rsa = (intptr_t)(a->strides[0] / elem);
      intptr_t csa = (intptr_t)(a->strides[1] / elem);
      intptr_t rsb = (intptr_t)(b->strides[0] / elem);
      intptr_t rso = (intptr_t)(out->strides[0] / elem);
      err = simd_kern(a->data, b->data, out->data, m, k, n, rsa, csa, rsb, rso);
      if (err)
        NUMC_SET_ERROR(err, "matmul: failed to allocate packing buffer");
      return err;
    }
  }

  /* No SIMD kernel for this target */
  return numc_matmul_naive(a, b, out);
}
