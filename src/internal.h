/* Structs, constants and OpenMP macros shared by the whole library. */
#ifndef NUMC_INTERNAL_H
#define NUMC_INTERNAL_H

#include "arena.h"
#include <numc/dtype.h>
#include <numc/error.h>

#include <stddef.h>
#include <stdint.h>

/* --- Constants --- */

constexpr int NUMC_DTYPE_COUNT = NUMC_DTYPE_FLOAT64 + 1;

/* Size of the shape and stride buffers on the stack. 64 because transpose marks
 * the axes it has seen in the bits of one uint64_t. */
constexpr int NUMC_MAX_DIMENSIONS = 64;

/* Shapes up to this rank live inside NumcArray and need no extra allocation.
 * 8 covers normal use and keeps the struct near 200 bytes. */
constexpr int NUMC_MAX_INLINE_DIMS = 8;

/* Size of the first arena block, 8 MB. Not a limit: later blocks double, and a
 * bigger array gets a block of its own size. Not tuned. */
constexpr int NUMC_MAX_MEMORY = 8388608;

/* Width of one AVX2 register. Wider kernels use unaligned loads. */
constexpr int NUMC_SIMD_ALIGN = 32;

/* --- Opaque struct definitions (private) --- */

/* Heap memory for an array that is older than the last checkpoint. Arena memory
 * would be freed by the restore while the array lives on. */
struct NumcKept {
  struct NumcKept *next;
  struct NumcArray *owner;
  /* No view of `data` sits before this arena position. */
  const void *position;
  alignas(NUMC_SIMD_ALIGN) unsigned char data[];
};

struct NumcCtx {
  Arena *arena;
  ArenaCheckpoint last; /* last checkpoint taken or restored */
  struct NumcKept *kept;
};

struct NumcArray {
  struct NumcCtx *ctx;
  void *data;
  size_t *shape, *strides;
  size_t _shape_buf[NUMC_MAX_INLINE_DIMS], _strides_buf[NUMC_MAX_INLINE_DIMS];
  size_t dim, elem_size, size, capacity;
  bool is_contiguous;
  NumcDType dtype;
};

/* --- Aligned alloc (private) --- */

/* alignment must be a power of two. Release with numc_free. */
void *numc_malloc(size_t alignment, size_t size);

void numc_free(void *ptr);

/* --- OMP macros (private) --- */

#if defined(_OPENMP) || defined(HAVE_OMP)
#include <omp.h>
#endif

#define NUMC_STR_(x)   #x
#define NUMC_STR(x)    NUMC_STR_(x)
#define NUMC_PRAGMA(x) _Pragma(NUMC_STR(x))

#if defined(__clang__)
#define NUMC_UNROLL(n) _Pragma(NUMC_STR(clang loop unroll_count(n)))
#elif defined(__GNUC__)
#define NUMC_UNROLL(n) _Pragma(NUMC_STR(GCC unroll n))
#else
#define NUMC_UNROLL(n)
#endif

/* Starting threads costs about 20 to 50 us, so each one needs enough data to be
 * worth it. 512 KB per thread is an empirical value. */
constexpr int NUMC_OMP_BYTES_PER_THREAD = 1 << 19;

/* 1 MB: the smallest size that gives two threads 512 KB each. */
constexpr int NUMC_OMP_BYTE_THRESHOLD = 1 << 20;

/* Reductions wait on memory more than on the CPU, so threads already help at
 * smaller sizes: 256 KB per thread, also empirical. */
constexpr int NUMC_OMP_REDUCE_BYTE_THRESHOLD = 1 << 18;
constexpr int NUMC_OMP_REDUCE_BYTES_PER_THREAD = 1 << 18;

#if defined(__clang__)
#define NUMC_LOOP_SIMD \
  _Pragma("clang loop vectorize(enable) interleave(enable)")
#define NUMC_LOOP_NOSIMD _Pragma("clang loop vectorize(disable)")
#else
#define NUMC_LOOP_SIMD NUMC_PRAGMA(omp simd)
#define NUMC_LOOP_NOSIMD
#endif

/* Never ask for more threads than OpenMP would use. */
#if defined(_OPENMP) || defined(HAVE_OMP)
#define NUMC_OMP_CAP_THREADS(nt)      \
  do {                                \
    int _max = omp_get_max_threads(); \
    if ((nt) > _max)                  \
      (nt) = _max;                    \
  } while (0)
#else
#define NUMC_OMP_CAP_THREADS(nt) ((void)(nt))
#endif

#define NUMC_OMP_FOR(n, elem_size, loop)                                    \
  do {                                                                      \
    size_t _total_bytes = (n) * (elem_size);                                \
    int _nthreads = (int)(_total_bytes / NUMC_OMP_BYTES_PER_THREAD);        \
    NUMC_OMP_CAP_THREADS(_nthreads);                                        \
    if (_nthreads >= 2) {                                                   \
      NUMC_PRAGMA(omp parallel for schedule(static) num_threads(_nthreads)) \
      loop                                                                  \
    } else {                                                                \
      NUMC_LOOP_SIMD                                                        \
      loop                                                                  \
    }                                                                       \
  } while (0)

#define NUMC_OMP_FOR_NOSIMD(n, elem_size, loop)                             \
  do {                                                                      \
    size_t _total_bytes = (n) * (elem_size);                                \
    int _nthreads = (int)(_total_bytes / NUMC_OMP_BYTES_PER_THREAD);        \
    NUMC_OMP_CAP_THREADS(_nthreads);                                        \
    if (_nthreads >= 2) {                                                   \
      NUMC_PRAGMA(omp parallel for schedule(static) num_threads(_nthreads)) \
      loop                                                                  \
    } else {                                                                \
      NUMC_LOOP_NOSIMD                                                      \
      loop                                                                  \
    }                                                                       \
  } while (0)

/* Splits n elements into one range per thread and runs call for each range,
 * with start and len naming it. Every range starts at a multiple of
 * NUMC_MATH_BLOCK (math_helpers.h), so an element goes through the same vector
 * block or scalar tail as in one pass over all n. Small arrays do not ask
 * OpenMP for the thread count. */
#define NUMC_OMP_RANGES(n, elem_size, start, len, call)                       \
  do {                                                                        \
    int _nthreads = (int)((n) * (elem_size) / NUMC_OMP_BYTES_PER_THREAD);     \
    if (_nthreads >= 2)                                                       \
      NUMC_OMP_CAP_THREADS(_nthreads);                                        \
    if (_nthreads >= 2) {                                                     \
      size_t _chunk = ((n) + (size_t)_nthreads - 1) / (size_t)_nthreads;      \
      _chunk =                                                                \
          (_chunk + NUMC_MATH_BLOCK - 1) / NUMC_MATH_BLOCK * NUMC_MATH_BLOCK; \
      NUMC_PRAGMA(omp parallel for schedule(static) num_threads(_nthreads))   \
      for (int _t = 0; _t < _nthreads; _t++) {                                \
        size_t start = (size_t)_t * _chunk;                                   \
        if (start < (n)) {                                                    \
          size_t len = (n) - start < _chunk ? (n) - start : _chunk;           \
          call;                                                               \
        }                                                                     \
      }                                                                       \
    } else {                                                                  \
      size_t start = 0, len = (n);                                            \
      call;                                                                   \
    }                                                                         \
  } while (0)

/* NUMC_OMP_FOR with a reduction clause and the reduction threshold. */
#define NUMC_OMP_REDUCE_FOR2(n, elem_size, omp_op, acc, loop)               \
  do {                                                                      \
    size_t _total_bytes = (n) * (elem_size);                                \
    int _nthreads = (int)(_total_bytes / NUMC_OMP_REDUCE_BYTES_PER_THREAD); \
    NUMC_OMP_CAP_THREADS(_nthreads);                                        \
    if (_nthreads >= 2) {                                                   \
      NUMC_PRAGMA(omp parallel for reduction(omp_op : acc)                     \
                      schedule(static) num_threads(_nthreads))              \
      loop                                                                  \
    } else {                                                                \
      NUMC_LOOP_SIMD                                                        \
      loop                                                                  \
    }                                                                       \
  } while (0)

/* Start the OpenMP threads early, so the first math call does not pay for it.
 */
void _numc_runtime_init(void);

/* numc_array_create without the fill. The caller must write every element. */
struct NumcArray *_numc_array_alloc(struct NumcCtx *ctx, const size_t *shape,
                                    size_t dim, NumcDType dtype);

#endif
