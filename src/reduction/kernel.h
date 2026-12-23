/* Kernel types, and the macros that generate one kernel per dtype. */
#ifndef NUMC_REDUCTION_KERNEL_H
#define NUMC_REDUCTION_KERNEL_H

#include "internal.h"

typedef void (*NumcReductionKernel)(const char *a, char *out, size_t n,
                                    intptr_t sa);

typedef void (*NumcBinaryReductionKernel)(const char *a, const char *b,
                                          char *out, size_t n, intptr_t sa,
                                          intptr_t sb);

#define DEFINE_REDUCTION_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, INIT, EXPR,    \
                                OMP_OP)                                    \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, char *out,      \
                                            size_t n, intptr_t sa) {       \
    if (n == 0) {                                                          \
      *(C_TYPE *)out = (INIT);                                             \
      return;                                                              \
    }                                                                      \
    C_TYPE acc = (INIT);                                                   \
    if (sa == (intptr_t)sizeof(C_TYPE)) {                                  \
      /* PATH 1: contiguous — indexed access, auto-vectorizes + OMP */     \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                       \
      NUMC_OMP_REDUCE_FOR2(                                                \
          n, sizeof(C_TYPE), OMP_OP, acc, for (size_t i = 0; i < n; i++) { \
            C_TYPE val = pa[i];                                            \
            acc = (EXPR);                                                  \
          });                                                              \
    } else {                                                               \
      /* PATH 2: strided — no OMP */                                       \
      for (size_t i = 0; i < n; i++) {                                     \
        C_TYPE val = *(const C_TYPE *)(a + i * sa);                        \
        acc = (EXPR);                                                      \
      }                                                                    \
    }                                                                      \
    *(C_TYPE *)out = acc;                                                  \
  }

#define DEFINE_BINARY_REDUCTION_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, INIT, EXPR, \
                                       OMP_OP)                                 \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, const char *b,      \
                                            char *out, size_t n, intptr_t sa,  \
                                            intptr_t sb) {                     \
    if (n == 0) {                                                              \
      *(C_TYPE *)out = (INIT);                                                 \
      return;                                                                  \
    }                                                                          \
    C_TYPE acc = (INIT);                                                       \
    const intptr_t es = (intptr_t)sizeof(C_TYPE);                              \
    if (sa == es && sb == es) {                                                \
      const C_TYPE *restrict pa =                                              \
          (const C_TYPE *)__builtin_assume_aligned(a, 32);                     \
      const C_TYPE *restrict pb =                                              \
          (const C_TYPE *)__builtin_assume_aligned(b, 32);                     \
      NUMC_OMP_REDUCE_FOR2(                                                    \
          n, sizeof(C_TYPE), OMP_OP, acc, for (size_t i = 0; i < n; i++) {     \
            C_TYPE val_a = pa[i];                                              \
            C_TYPE val_b = pb[i];                                              \
            acc = (EXPR);                                                      \
          });                                                                  \
    } else {                                                                   \
      for (size_t i = 0; i < n; i++) {                                         \
        C_TYPE val_a = *(const C_TYPE *)(a + i * sa);                          \
        C_TYPE val_b = *(const C_TYPE *)(b + i * sb);                          \
        acc = (EXPR);                                                          \
      }                                                                        \
    }                                                                          \
    *(C_TYPE *)out = acc;                                                      \
  }

/* Float sum, max and min, threaded for large contiguous arrays.
 *
 * HELPER_FN:    reduces one chunk, e.g. _pairwise_sum_f32
 * OMP_OP:       reduction clause operator: +, max or min
 * COMBINE:      merges local into global
 * STRIDED_EXPR: merges val into acc for non-contiguous data
 */
#define DEFINE_FLOAT_REDUCTION_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, INIT, \
                                      HELPER_FN, OMP_OP, COMBINE,       \
                                      STRIDED_EXPR)                     \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, char *out,   \
                                            size_t n, intptr_t sa) {    \
    if (n == 0) {                                                       \
      *(C_TYPE *)out = (INIT);                                          \
      return;                                                           \
    }                                                                   \
    if (sa == (intptr_t)sizeof(C_TYPE)) {                               \
      const C_TYPE *pa = (const C_TYPE *)a;                             \
      size_t total_bytes = n * sizeof(C_TYPE);                          \
      int nt = (int)(total_bytes / NUMC_OMP_REDUCE_BYTES_PER_THREAD);   \
      if (nt > 4)                                                       \
        nt = 4;                                                         \
      if (total_bytes > NUMC_OMP_REDUCE_BYTE_THRESHOLD && nt >= 2) {    \
        C_TYPE global = (INIT);                                         \
        NUMC_PRAGMA(omp parallel for reduction(OMP_OP:global)                  \
                        schedule(static) num_threads(nt))               \
        for (int t = 0; t < nt; t++) {                                  \
          size_t start = (size_t)t * (n / nt);                          \
          size_t end = (t == nt - 1) ? n : start + n / nt;              \
          C_TYPE local = HELPER_FN(pa + start, end - start);            \
          COMBINE;                                                      \
        }                                                               \
        *(C_TYPE *)out = global;                                        \
      } else {                                                          \
        *(C_TYPE *)out = HELPER_FN(pa, n);                              \
      }                                                                 \
    } else {                                                            \
      C_TYPE acc = (INIT);                                              \
      for (size_t i = 0; i < n; i++) {                                  \
        C_TYPE val = *(const C_TYPE *)(a + i * sa);                     \
        acc = (STRIDED_EXPR);                                           \
      }                                                                 \
      *(C_TYPE *)out = acc;                                             \
    }                                                                   \
  }

/* Index of the max or min, always int64. Contiguous data takes two passes: find
 * the value, which vectorizes, then find where it first occurs. */
#define DEFINE_ARGREDUCTION_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, INIT, CMP) \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, char *out,     \
                                            size_t n, intptr_t sa) {      \
    if (n == 0) {                                                         \
      *(int64_t *)out = 0;                                                \
      return;                                                             \
    }                                                                     \
    if (sa == (intptr_t)sizeof(C_TYPE)) {                                 \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                      \
      /* PASS 1: find extreme value (auto-vectorizes) */                  \
      C_TYPE best = (INIT);                                               \
      for (size_t i = 0; i < n; i++) {                                    \
        C_TYPE v = pa[i];                                                 \
        best = v CMP best ? v : best;                                     \
      }                                                                   \
      /* PASS 2: find first matching index (early-exit) */                \
      for (size_t i = 0; i < n; i++) {                                    \
        if (pa[i] == best) {                                              \
          *(int64_t *)out = (int64_t)i;                                   \
          return;                                                         \
        }                                                                 \
      }                                                                   \
    } else {                                                              \
      /* Strided: single-pass scalar (not vectorizable anyway) */         \
      C_TYPE best_val = (INIT);                                           \
      int64_t best_idx = 0;                                               \
      for (size_t i = 0; i < n; i++) {                                    \
        C_TYPE val = *(const C_TYPE *)(a + i * sa);                       \
        if (val CMP best_val) {                                           \
          best_val = val;                                                 \
          best_idx = (int64_t)i;                                          \
        }                                                                 \
      }                                                                   \
      *(int64_t *)out = best_idx;                                         \
    }                                                                     \
  }

/* Same for floats, one chunk at a time: a chunk is searched for the index only
 * when it beats the best value so far. 1024 doubles are 8 KB, so the chunk is
 * still in L1 for that search. */
constexpr int NUMC_ARGCHUNK = 1024;

#define DEFINE_FLOAT_ARGREDUCTION_KERNEL(OP_NAME, TYPE_ENUM, C_TYPE, INIT,     \
                                         HELPER_FN, CMP)                       \
  static void _kern_##OP_NAME##_##TYPE_ENUM(const char *a, char *out,          \
                                            size_t n, intptr_t sa) {           \
    if (n == 0) {                                                              \
      *(int64_t *)out = 0;                                                     \
      return;                                                                  \
    }                                                                          \
    if (sa == (intptr_t)sizeof(C_TYPE)) {                                      \
      const C_TYPE *restrict pa = (const C_TYPE *)a;                           \
      C_TYPE best_val = (INIT);                                                \
      int64_t best_idx = 0;                                                    \
      for (size_t base = 0; base < n; base += NUMC_ARGCHUNK) {                 \
        size_t len = (base + NUMC_ARGCHUNK <= n) ? NUMC_ARGCHUNK : (n - base); \
        C_TYPE chunk_ext = HELPER_FN(pa + base, len);                          \
        if (chunk_ext CMP best_val) {                                          \
          best_val = chunk_ext;                                                \
          for (size_t j = 0; j < len; j++) {                                   \
            if (pa[base + j] == chunk_ext) {                                   \
              best_idx = (int64_t)(base + j);                                  \
              break;                                                           \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
      *(int64_t *)out = best_idx;                                              \
    } else {                                                                   \
      /* Strided: single-pass scalar */                                        \
      C_TYPE best_val = (INIT);                                                \
      int64_t best_idx = 0;                                                    \
      for (size_t i = 0; i < n; i++) {                                         \
        C_TYPE val = *(const C_TYPE *)(a + i * sa);                            \
        if (val CMP best_val) {                                                \
          best_val = val;                                                      \
          best_idx = (int64_t)i;                                               \
        }                                                                      \
      }                                                                        \
      *(int64_t *)out = best_idx;                                              \
    }                                                                          \
  }

#endif
