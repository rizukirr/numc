/* Shape checks, N-D iteration and kernel dispatch for reductions. */
#ifndef NUMC_REDUCTION_DISPATCH_H
#define NUMC_REDUCTION_DISPATCH_H

#include "fused.h"
#include "kernel.h"
#include <numc/array.h>
#include <numc/error.h>
#include <stddef.h>
#include <string.h>

/* True if the dimensions other than axis are packed in row-major order. */
static inline bool _iter_contiguous(const struct NumcArray *a, size_t axis) {
  size_t expected = a->elem_size;
  for (size_t i = a->dim; i-- > 0;) {
    if (i == axis)
      continue;
    if (a->strides[i] != expected)
      return false;
    expected *= a->shape[i];
  }
  return true;
}

static inline void _reduce_axis_nd(NumcReductionKernel kern, const char *a,
                                   const size_t *sa, char *out,
                                   const size_t *so, const size_t *iter_shape,
                                   size_t iter_ndim, intptr_t reduce_stride,
                                   size_t reduce_len) {
  if (iter_ndim == 0) {
    kern(a, out, reduce_len, reduce_stride);
    return;
  }
  for (size_t i = 0; i < iter_shape[0]; i++) {
    _reduce_axis_nd(kern, a + i * sa[0], sa + 1, out + i * so[0], so + 1,
                    iter_shape + 1, iter_ndim - 1, reduce_stride, reduce_len);
  }
}

/* --- Full reductions of views --- */

/* A view is reduced piece by piece, in row-major logical order, without any
 * allocation. A long packed run is a piece by itself and other elements are
 * gathered into a block on the stack. */
static constexpr size_t NUMC_VIEW_BLOCK = 8192; /* bytes */
/* Shorter runs are packed, in bytes. An index costs the kernel more per call.
 */
static constexpr size_t NUMC_VIEW_RUN = 2048;
static constexpr size_t NUMC_VIEW_ARG_RUN = 4096;

/* Partial sums, maxima and minima form a binary counter, so that each one goes
 * through O(log pieces) additions. It holds one per bit of the piece count. */
static constexpr size_t NUMC_VIEW_LEVELS = 64;

typedef struct {
  /* Dimensions merged where the strides allow. The last one is the run. */
  size_t shape[NUMC_MAX_DIMENSIONS];
  size_t strides[NUMC_MAX_DIMENSIONS];
  size_t coord[NUMC_MAX_DIMENSIONS];
  size_t dim, elem_size;
  /* Elements at the start of the block that belong to the caller */
  size_t head;
  size_t run_min; /* bytes, a shorter run goes into the block */
  size_t left;    /* elements not yet returned */
  size_t taken;   /* elements already returned from the current run */
  const char *run;
  alignas(NUMC_SIMD_ALIGN) char block[NUMC_VIEW_BLOCK];
} NumcViewIter;

/* a must have at least one element. */
static inline void _view_init(NumcViewIter *it, const struct NumcArray *a) {
  size_t dim = 0;
  for (size_t i = 0; i < a->dim; i++) {
    if (a->shape[i] == 1)
      continue;
    if (dim > 0 && it->strides[dim - 1] == a->strides[i] * a->shape[i]) {
      it->shape[dim - 1] *= a->shape[i];
    } else {
      it->coord[dim] = 0;
      it->shape[dim++] = a->shape[i];
    }
    it->strides[dim - 1] = a->strides[i];
  }
  if (dim == 0) {
    it->coord[0] = 0;
    it->shape[0] = 1;
    it->strides[0] = a->elem_size;
    dim = 1;
  }
  it->dim = dim;
  it->elem_size = a->elem_size;
  it->head = 0;
  it->run_min = NUMC_VIEW_RUN;
  it->left = a->size;
  it->taken = 0;
  it->run = (const char *)a->data;
}

/* Moves m runs on, at most to the end of the second last dimension. */
static inline void _view_skip(NumcViewIter *it, size_t m) {
  for (size_t d = it->dim - 1; d-- > 0;) {
    it->run += m * it->strides[d];
    it->coord[d] += m;
    if (it->coord[d] < it->shape[d])
      return;
    it->run -= it->shape[d] * it->strides[d];
    it->coord[d] = 0;
    m = 1;
  }
}

/* Copies n elements that are stride bytes apart into a packed block. */
static inline void _view_gather(char *dst, const char *src, size_t stride,
                                size_t n, size_t elem_size) {
  if (stride == elem_size) {
    memcpy(dst, src, n * elem_size);
    return;
  }
  /* A constant size turns each memcpy into one load and one store. */
  switch (elem_size) {
#define GATHER_CASE(size)                             \
  case size:                                          \
    for (size_t i = 0; i < n; i++)                    \
      memcpy(dst + i * size, src + i * stride, size); \
    return;
    GATHER_CASE(1)
    GATHER_CASE(2)
    GATHER_CASE(4)
    GATHER_CASE(8)
#undef GATHER_CASE
  }
}

/* The next piece of packed elements, with its length in n, or nullptr after the
 * last one. A piece in the block includes the head elements. */
__attribute__((always_inline)) static inline const char *
_view_next(NumcViewIter *it, size_t *n) {
  if (it->left == 0)
    return nullptr;

  size_t es = it->elem_size;
  size_t len = it->shape[it->dim - 1], stride = it->strides[it->dim - 1];
  if (stride == es && len * es >= it->run_min) {
    const char *run = it->run;
    _view_skip(it, 1);
    it->left -= len;
    *n = len;
    return run;
  }

  size_t cap = NUMC_VIEW_BLOCK / es, fill = it->head;
  do {
    size_t room = cap - fill;
    if (it->taken == 0 && len <= room && it->dim > 1) {
      /* Whole runs, as many as fit and are left in the second last dimension */
      size_t d = it->dim - 2;
      size_t m = it->shape[d] - it->coord[d];
      if (m * len > room)
        m = room / len;
      for (size_t i = 0; i < m; i++)
        _view_gather(it->block + (fill + i * len) * es,
                     it->run + i * it->strides[d], stride, len, es);
      fill += m * len;
      it->left -= m * len;
      _view_skip(it, m);
    } else {
      /* Part of a run */
      size_t rest = len - it->taken;
      size_t take = rest < room ? rest : room;
      _view_gather(it->block + fill * es, it->run + it->taken * stride, stride,
                   take, es);
      fill += take;
      it->taken += take;
      it->left -= take;
      if (it->taken == len) {
        it->taken = 0;
        _view_skip(it, 1);
      }
    }
  } while (fill < cap && it->left > 0);
  *n = fill;
  return it->block;
}

/* Sum, max and min: the kernel also combines its own partial results. a must
 * have at least one element. */
__attribute__((noinline, unused)) static void
_reduce_view(const struct NumcArray *a, char *out, NumcReductionKernel kern) {
  NumcViewIter it;
  _view_init(&it, a);

  alignas(uint64_t) char part[NUMC_VIEW_LEVELS * sizeof(uint64_t)];
  size_t es = a->elem_size, depth = 0, pieces = 0, n = 0;
  const char *p = _view_next(&it, &n);
  if (it.left == 0) {
    kern(p, out, n, (intptr_t)es);
    return;
  }
  do {
    kern(p, part + depth++ * es, n, (intptr_t)es);
    for (size_t c = ++pieces; (c & 1) == 0; c >>= 1) {
      char *two = part + (--depth - 1) * es;
      kern(two, two, 2, (intptr_t)es);
    }
  } while ((p = _view_next(&it, &n)));
  while (depth > 1) {
    char *two = part + (--depth - 1) * es;
    kern(two, two, 2, (intptr_t)es);
  }
  memcpy(out, part, es);
}

/* Argmax and argmin: the best value so far is compared with each piece by the
 * same kernel, which takes the first of equal values. In front of a packed
 * piece that value saves the search for an index in pieces that do not beat it.
 * a must have at least one element. */
__attribute__((noinline, unused)) static void
_argreduce_view(const struct NumcArray *a, char *out,
                NumcReductionKernel kern) {
  NumcViewIter it;
  _view_init(&it, a);
  it.run_min = NUMC_VIEW_ARG_RUN;

  alignas(uint64_t) char two[2 * sizeof(uint64_t)]; /* best, then a candidate */
  size_t es = a->elem_size, n = 0;
  const char *p = _view_next(&it, &n);
  int64_t found, second;
  kern(p, (char *)&found, n, (intptr_t)es);
  if (it.left == 0) {
    *(int64_t *)out = found;
    return;
  }
  int64_t best = found;
  memcpy(two, p + (size_t)found * es, es);
  size_t seen = n; /* elements before the next piece */
  it.head = p == it.block;

  while (it.left > 0) {
    if (it.head)
      memcpy(it.block, two, es);
    p = _view_next(&it, &n);
    kern(p, (char *)&found, n, (intptr_t)es);
    if (it.head) {
      if (found != 0) {
        memcpy(two, p + (size_t)found * es, es);
        best = (int64_t)seen + found - 1;
      }
      seen += n - 1;
    } else {
      memcpy(two + es, p + (size_t)found * es, es);
      kern(two, (char *)&second, 2, (intptr_t)es);
      if (second != 0) {
        memcpy(two, two + es, es);
        best = (int64_t)seen + found;
      }
      seen += n;
    }
  }
  *(int64_t *)out = best;
}

/* An empty view goes to the kernel too, which does not read the data then. */
static inline void _reduce_full_op(const struct NumcArray *a,
                                   struct NumcArray *out,
                                   const NumcReductionKernel *table) {
  NumcReductionKernel kern = table[a->dtype];

  if (a->is_contiguous || a->size == 0) {
    kern((const char *)a->data, (char *)out->data, a->size,
         (intptr_t)a->elem_size);
  } else {
    _reduce_view(a, (char *)out->data, kern);
  }
}

static inline void _argreduce_full_op(const struct NumcArray *a,
                                      struct NumcArray *out,
                                      const NumcReductionKernel *table) {
  NumcReductionKernel kern = table[a->dtype];

  if (a->is_contiguous || a->size == 0) {
    kern((const char *)a->data, (char *)out->data, a->size,
         (intptr_t)a->elem_size);
  } else {
    _argreduce_view(a, (char *)out->data, kern);
  }
}

static inline void _reduce_axis_op(const struct NumcArray *a, size_t axis,
                                   int keepdim, struct NumcArray *out,
                                   const NumcReductionKernel *table) {
  NumcReductionKernel kern = table[a->dtype];
  size_t reduce_len = a->shape[axis];
  intptr_t reduce_stride = (intptr_t)a->strides[axis];

  /* Shape and strides without the reduced axis. With keepdim, out still has
   * that axis, so skip it there too. */
  size_t iter_ndim = a->dim - 1;
  size_t iter_shape[NUMC_MAX_DIMENSIONS];
  size_t iter_sa[NUMC_MAX_DIMENSIONS];
  size_t iter_so[NUMC_MAX_DIMENSIONS];

  for (size_t i = 0, j = 0, k = 0; i < a->dim; i++) {
    if (i == axis)
      continue;
    iter_shape[j] = a->shape[i];
    iter_sa[j] = a->strides[i];
    /* When keepdim, out has same ndim as a — skip axis in out too.
     * When !keepdim, out has ndim-1 — use sequential index k. */
    if (keepdim) {
      /* k tracks out dim, skip when k == axis */
      while (k == axis)
        k++;
      iter_so[j] = out->strides[k];
      k++;
    } else {
      iter_so[j] = out->strides[j];
    }
    j++;
  }

  if (iter_ndim == 0) {
    /* Reducing a 1D array along axis 0 → scalar */
    kern((const char *)a->data, (char *)out->data, reduce_len, reduce_stride);
  } else {
    _reduce_axis_nd(kern, (const char *)a->data, iter_sa, (char *)out->data,
                    iter_so, iter_shape, iter_ndim, reduce_stride, reduce_len);
  }
}

/* Calls a kernel that reduces ncols packed columns at every outer position. */
static inline void _reduce_rows_nd(NumcRowReduceKernel rows, const char *a,
                                   const size_t *sa, char *out,
                                   const size_t *so, const size_t *iter_shape,
                                   size_t iter_ndim, intptr_t reduce_stride,
                                   size_t reduce_len, size_t ncols) {
  if (iter_ndim == 0) {
    rows(a, reduce_stride, reduce_len, out, ncols);
    return;
  }
  for (size_t i = 0; i < iter_shape[0]; i++) {
    _reduce_rows_nd(rows, a + i * sa[0], sa + 1, out + i * so[0], so + 1,
                    iter_shape + 1, iter_ndim - 1, reduce_stride, reduce_len,
                    ncols);
  }
}

/* Fewer packed columns than this are faster one at a time. */
static constexpr size_t NUMC_ROWS_MIN_COLS = 16;

/* The address after the last element of an array that is not empty. */
static inline uintptr_t _array_end(const struct NumcArray *a) {
  uintptr_t end = (uintptr_t)a->data + a->elem_size;
  for (size_t i = 0; i < a->dim; i++)
    end += (a->shape[i] - 1) * a->strides[i];
  return end;
}

/* Reduces whole rows where the innermost dimensions other than axis are packed
 * in both a and out. False, with out unchanged, if there are too few columns, a
 * is empty, or the byte ranges of a and out overlap: a row of out is written
 * before all of a is read. */
__attribute__((noinline, unused)) static bool
_reduce_axis_rows(const struct NumcArray *a, size_t axis, int keepdim,
                  struct NumcArray *out, NumcRowReduceKernel rows) {
  size_t shape[NUMC_MAX_DIMENSIONS];
  size_t sa[NUMC_MAX_DIMENSIONS];
  size_t so[NUMC_MAX_DIMENSIONS];
  size_t dim = 0;
  for (size_t i = 0; i < a->dim; i++) {
    if (i == axis || a->shape[i] == 1)
      continue;
    shape[dim] = a->shape[i];
    sa[dim] = a->strides[i];
    so[dim++] = out->strides[keepdim || i < axis ? i : i - 1];
  }

  size_t ncols = 1;
  for (; dim > 0; dim--) {
    size_t packed = ncols * a->elem_size;
    if (sa[dim - 1] != packed || so[dim - 1] != packed)
      break;
    ncols *= shape[dim - 1];
  }
  if (ncols < NUMC_ROWS_MIN_COLS || a->size == 0)
    return false;
  if ((uintptr_t)a->data < _array_end(out) &&
      (uintptr_t)out->data < _array_end(a))
    return false;
  _reduce_rows_nd(rows, (const char *)a->data, sa, (char *)out->data, so, shape,
                  dim, (intptr_t)a->strides[axis], a->shape[axis], ncols);
  return true;
}

/* _reduce_axis_op, by whole rows where that is possible. It stays out of line
 * so that it does not change the code of the callers' path for packed input. */
__attribute__((noinline, unused)) static void
_reduce_axis_general(const struct NumcArray *a, size_t axis, int keepdim,
                     struct NumcArray *out, const NumcReductionKernel *table,
                     NumcRowReduceKernel rows) {
  if (a->dim == 0)
    unreachable(); /* no axis is valid then, see _check_reduce_axis */

  /* Packed columns lie between two elements of the axis, so a short stride
   * rules them out. */
  if (a->strides[axis] >= NUMC_ROWS_MIN_COLS * a->elem_size &&
      _reduce_axis_rows(a, axis, keepdim, out, rows))
    return;
  _reduce_axis_op(a, axis, keepdim, out, table);
}

static inline int _check_dot(const struct NumcArray *a,
                             const struct NumcArray *b,
                             const struct NumcArray *out) {
  if (!a || !b || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "dot: NULL pointer (a=%p b=%p out=%p)", a, b,
                   out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != b->dtype || a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE, "dot: dtype mismatch (a=%d b=%d out=%d)",
                   a->dtype, b->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }

  /* The five cases are listed at numc_dot in math.h. */

  /* Case 3: Either is 0-D */
  if (a->dim == 0 || b->dim == 0) {
    const struct NumcArray *other = (a->dim == 0) ? b : a;
    if (out->dim != other->dim) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "dot: output ndim mismatch (out.dim=%zu other.dim=%zu)",
                     out->dim, other->dim);
      return NUMC_ERR_SHAPE;
    }
    for (size_t i = 0; i < out->dim; i++) {
      if (out->shape[i] != other->shape[i]) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE, "dot: shape mismatch at axis %zu", i);
        return NUMC_ERR_SHAPE;
      }
    }
    return 0;
  }

  /* For all other cases, we need a common dimension to sum over.
   * a's last axis must match b's second-to-last (or only) axis. */
  size_t a_last_axis = a->dim - 1;
  size_t b_reduce_axis = (b->dim == 1) ? 0 : b->dim - 2;

  if (a->shape[a_last_axis] != b->shape[b_reduce_axis]) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "dot: axis mismatch (a.shape[%zu]=%zu b.shape[%zu]=%zu)",
                   a_last_axis, a->shape[a_last_axis], b_reduce_axis,
                   b->shape[b_reduce_axis]);
    return NUMC_ERR_SHAPE;
  }

  /* Calculate expected output dimensions */
  size_t expected_dim = (a->dim - 1) + (b->dim > 1 ? b->dim - 1 : 0);

  /* Allow 1D size-1 array as scalar output for 0D expected */
  bool is_scalar_out = (expected_dim == 0 && out->dim == 1 && out->size == 1) ||
                       (expected_dim == 0 && out->dim == 0);
  if (!is_scalar_out && out->dim != expected_dim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "dot: output ndim mismatch (out.dim=%zu expected=%zu)",
                   out->dim, expected_dim);
    return NUMC_ERR_SHAPE;
  }

  /* Check output shape: a.shape[:-1] + b.shape[:-2] + b.shape[-1:] */
  if (!is_scalar_out) {
    size_t out_idx = 0;
    for (size_t i = 0; i < a->dim - 1; i++) {
      if (out->shape[out_idx++] != a->shape[i])
        goto shape_err;
    }
    if (b->dim > 1) {
      for (size_t i = 0; i < b->dim - 2; i++) {
        if (out->shape[out_idx++] != b->shape[i])
          goto shape_err;
      }
      if (out->shape[out_idx++] != b->shape[b->dim - 1])
        goto shape_err;
    }
  }

  return 0;

shape_err:
  NUMC_SET_ERROR(NUMC_ERR_SHAPE, "dot: output shape mismatch");
  return NUMC_ERR_SHAPE;
}

static inline int _check_reduce_full(const struct NumcArray *a,
                                     const struct NumcArray *out) {
  if (!a || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "reduce full: NULL pointer (a=%p out=%p)", a,
                   out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE, "reduce full: dtype mismatch (a=%d out=%d)",
                   a->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }
  if (out->size != 1) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "reduce full: output not scalar (out.size=%zu)", out->size);
    return NUMC_ERR_SHAPE;
  }
  return 0;
}

static inline int _check_reduce_axis(const struct NumcArray *a, int axis,
                                     int keepdim, const struct NumcArray *out) {
  if (!a || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "reduce axis: NULL pointer (a=%p out=%p)", a,
                   out);
    return NUMC_ERR_NULL;
  }
  if (a->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE, "reduce axis: dtype mismatch (a=%d out=%d)",
                   a->dtype, out->dtype);
    return NUMC_ERR_TYPE;
  }
  if (axis < 0 || (size_t)axis >= a->dim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "reduce axis: invalid axis %d (ndim=%zu)",
                   axis, a->dim);
    return NUMC_ERR_SHAPE;
  }

  if (keepdim) {
    /* Output has same ndim, with shape[axis] == 1 */
    if (out->dim != a->dim) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "reduce axis: keepdim expects out.dim == a.dim "
                     "(out.dim=%zu a.dim=%zu)",
                     out->dim, a->dim);
      return NUMC_ERR_SHAPE;
    }
    for (size_t i = 0; i < a->dim; i++) {
      if (i == (size_t)axis) {
        if (out->shape[i] != 1) {
          NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                         "reduce axis: expected out.shape[%zu] == 1 (got %zu)",
                         i, out->shape[i]);
          return NUMC_ERR_SHAPE;
        }
      } else {
        if (out->shape[i] != a->shape[i]) {
          NUMC_SET_ERROR(
              NUMC_ERR_SHAPE,
              "reduce axis: shape mismatch at dim %zu (a=%zu out=%zu)", i,
              a->shape[i], out->shape[i]);
          return NUMC_ERR_SHAPE;
        }
      }
    }
  } else {
    /* Output has ndim-1 dims matching a's non-reduced dims */
    size_t expected_ndim = a->dim - 1;
    if (expected_ndim == 0) {
      if (out->size != 1) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "reduce axis: expected scalar output for 1D reduction "
                       "(out.size=%zu)",
                       out->size);
        return NUMC_ERR_SHAPE;
      }
    } else {
      if (out->dim != expected_ndim) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "reduce axis: expected out.dim=%zu but got %zu",
                       expected_ndim, out->dim);
        return NUMC_ERR_SHAPE;
      }
      for (size_t i = 0, j = 0; i < a->dim; i++) {
        if (i == (size_t)axis)
          continue;
        if (out->shape[j] != a->shape[i]) {
          NUMC_SET_ERROR(
              NUMC_ERR_SHAPE,
              "reduce axis: shape mismatch at output dim %zu (a=%zu out=%zu)",
              j, a->shape[i], out->shape[j]);
          return NUMC_ERR_SHAPE;
        }
        j++;
      }
    }
  }
  return 0;
}

static inline int _check_argreduce_full(const struct NumcArray *a,
                                        const struct NumcArray *out) {
  if (!a || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "argreduce full: NULL pointer (a=%p out=%p)",
                   a, out);
    return NUMC_ERR_NULL;
  }
  if (out->dtype != NUMC_DTYPE_INT64) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "argreduce full: output dtype must be INT64 (got %d)",
                   out->dtype);
    return NUMC_ERR_TYPE;
  }
  if (out->size != 1) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "argreduce full: output not scalar (out.size=%zu)",
                   out->size);
    return NUMC_ERR_SHAPE;
  }
  return 0;
}

static inline int _check_argreduce_axis(const struct NumcArray *a, int axis,
                                        int keepdim,
                                        const struct NumcArray *out) {
  if (!a || !out) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "argreduce axis: NULL pointer (a=%p out=%p)",
                   a, out);
    return NUMC_ERR_NULL;
  }
  if (out->dtype != NUMC_DTYPE_INT64) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "argreduce axis: output dtype must be INT64 (got %d)",
                   out->dtype);
    return NUMC_ERR_TYPE;
  }
  if (axis < 0 || (size_t)axis >= a->dim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "argreduce axis: invalid axis %d (ndim=%zu)",
                   axis, a->dim);
    return NUMC_ERR_SHAPE;
  }

  if (keepdim) {
    if (out->dim != a->dim) {
      NUMC_SET_ERROR(
          NUMC_ERR_SHAPE,
          "argreduce axis: keepdim expects out.dim == a.dim (out.dim=%zu "
          "a.dim=%zu)",
          out->dim, a->dim);
      return NUMC_ERR_SHAPE;
    }
    for (size_t i = 0; i < a->dim; i++) {
      if (i == (size_t)axis) {
        if (out->shape[i] != 1) {
          NUMC_SET_ERROR(
              NUMC_ERR_SHAPE,
              "argreduce axis: expected out.shape[%zu] == 1 (got %zu)", i,
              out->shape[i]);
          return NUMC_ERR_SHAPE;
        }
      } else {
        if (out->shape[i] != a->shape[i]) {
          NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                         "argreduce axis: shape mismatch at dim %zu (a=%zu "
                         "out=%zu)",
                         i, a->shape[i], out->shape[i]);
          return NUMC_ERR_SHAPE;
        }
      }
    }
  } else {
    size_t expected_ndim = a->dim - 1;
    if (expected_ndim == 0) {
      if (out->size != 1) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "argreduce axis: expected scalar output for 1D "
                       "reduction (out.size=%zu)",
                       out->size);
        return NUMC_ERR_SHAPE;
      }
    } else {
      if (out->dim != expected_ndim) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "argreduce axis: expected out.dim=%zu but got %zu",
                       expected_ndim, out->dim);
        return NUMC_ERR_SHAPE;
      }
      for (size_t i = 0, j = 0; i < a->dim; i++) {
        if (i == (size_t)axis)
          continue;
        if (out->shape[j] != a->shape[i]) {
          NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                         "argreduce axis: shape mismatch at output dim %zu "
                         "(a=%zu out=%zu)",
                         j, a->shape[i], out->shape[j]);
          return NUMC_ERR_SHAPE;
        }
        j++;
      }
    }
  }
  return 0;
}

#endif
