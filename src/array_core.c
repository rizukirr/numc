#include "numc/error.h"
#define ARENA_IMPLEMENTATION
#include "internal.h"
#include <numc/array.h>

#include <assert.h>
#include <stdckdint.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Row-major strides in bytes. False on overflow. */
static inline bool _calculate_strides(size_t *strides, const size_t *shape,
                                      size_t dim, size_t elem_size) {
  strides[dim - 1] = elem_size;
  for (size_t i = dim - 1; i > 0; i--) {
    if (ckd_mul(&strides[i - 1], strides[i], shape[i]))
      return false;
  }
  return true;
}

/* Point shape and strides at the inline buffers, or at the arena for high
 * ranks. */
static inline int _init_dims(struct NumcArray *arr, struct NumcCtx *ctx,
                             size_t dim) {
  if (dim <= NUMC_MAX_INLINE_DIMS) {
    arr->shape = arr->_shape_buf;
    arr->strides = arr->_strides_buf;
  } else {
    if (dim > NUMC_MAX_DIMENSIONS) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE, "array_create: rank %zu is above %d", dim,
                     NUMC_MAX_DIMENSIONS);
      return -1;
    }
    arr->shape = arena_alloc(ctx->arena, dim * sizeof(size_t), alignof(size_t));
    arr->strides =
        arena_alloc(ctx->arena, dim * sizeof(size_t), alignof(size_t));
    if (!arr->shape || !arr->strides) {
      NUMC_SET_ERROR(NUMC_ERR_MALLOC, "failed to allocate strides/shape");
      return -1;
    }
  }
  return 0;
}

NumcCtx *numc_ctx_create(void) {
  NumcCtx *ctx = numc_malloc(alignof(NumcCtx), sizeof(NumcCtx));
  if (!ctx) {
    NUMC_SET_ERROR(NUMC_ERR_MALLOC, "failed to allocate context (%zu bytes)",
                   sizeof(NumcCtx));
    return nullptr;
  }

  ctx->arena = arena_create(NUMC_MAX_MEMORY);
  if (!ctx->arena) {
    numc_free(ctx);
    NUMC_SET_ERROR(NUMC_ERR_MALLOC, "failed to create arena (%zu bytes)",
                   (size_t)NUMC_MAX_MEMORY);
    return nullptr;
  }

  ctx->last = (ArenaCheckpoint){};
  ctx->kept = nullptr;

  _numc_runtime_init();

  return ctx;
}

NumcArray *_numc_array_alloc(NumcCtx *ctx, const size_t *shape, size_t dim,
                             NumcDType dtype) {
  if (!ctx || (!shape && dim > 0)) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "array_create: NULL or invalid args (ctx=%p shape=%p "
                   "dim=%zu)",
                   (void *)ctx, (const void *)shape, dim);
    return nullptr;
  }

  size_t size = 1, capacity = 0, elem_size = numc_dtype_size(dtype);

  if (dim > 0) {
    for (size_t i = 0; i < dim; i++) {
      if (ckd_mul(&size, size, shape[i])) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "array_create: element count overflow at dim %zu", i);
        return nullptr;
      }
    }
  }

  if (ckd_mul(&capacity, size, elem_size)) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "array_create: byte-size overflow (size=%zu elem_size=%zu)",
                   size, elem_size);
    return nullptr;
  }

  NumcArray *arr =
      arena_alloc(ctx->arena, sizeof(NumcArray), alignof(NumcArray));
  if (!arr) {
    NUMC_SET_ERROR(NUMC_ERR_MALLOC, "array_create: failed to allocate header");
    return nullptr;
  }

  arr->ctx = ctx;
  if (_init_dims(arr, ctx, dim))
    return nullptr;

  arr->data = arena_alloc(ctx->arena, capacity, NUMC_SIMD_ALIGN);
  if (!arr->data) {
    NUMC_SET_ERROR(NUMC_ERR_MALLOC,
                   "array_create: failed to allocate %zu bytes of data",
                   capacity);
    return nullptr;
  }

  if (dim > 0) {
    memcpy(arr->shape, shape, dim * sizeof(size_t));
    if (!_calculate_strides(arr->strides, shape, dim, elem_size)) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "array_create: stride computation overflow");
      return nullptr;
    }
  }

  arr->dim = dim;
  arr->is_contiguous = true;
  arr->elem_size = elem_size;
  arr->size = size;
  arr->capacity = capacity;
  arr->dtype = dtype;

  return arr;
}

/* Copy one element of a constant size. Array elements are aligned to their
 * size, which lets targets without unaligned access use one load and one store
 * in place of a byte at a time. */
#define COPY_ELEM(dst, src, size)                 \
  memcpy(__builtin_assume_aligned((dst), (size)), \
         __builtin_assume_aligned((src), (size)), (size))

/* Write n copies of one element. */
static void _fill(char *dst, const void *value, size_t n, size_t elem_size) {
  /* A constant size turns each memcpy into one store. */
  switch (elem_size) {
#define FILL_CASE(size)                     \
  case size: {                              \
    alignas(size) char v[size];             \
    memcpy(v, value, size);                 \
    for (size_t i = 0; i < n; i++)          \
      COPY_ELEM(dst + i * (size), v, size); \
    return;                                 \
  }
    FILL_CASE(1)
    FILL_CASE(2)
    FILL_CASE(4)
    FILL_CASE(8)
#undef FILL_CASE
  default:
    unreachable();
  }
}

NumcArray *numc_array_create(NumcCtx *ctx, const size_t *shape, size_t dim,
                             NumcDType dtype, const void *value) {
  NumcArray *arr = _numc_array_alloc(ctx, shape, dim, dtype);
  if (!arr)
    return nullptr;

  if (!value) {
    memset(arr->data, 0, arr->capacity);
    return arr;
  }

  _fill(arr->data, value, arr->size, arr->elem_size);
  return arr;
}

/* New data, or new shape and strides, for an existing array. The memory lives
 * as long as the array does. */
static void *_alloc_for(NumcArray *arr, size_t size, size_t alignment) {
  NumcCtx *ctx = arr->ctx;
  if (arena_is_after(ctx->last, arr))
    return arena_alloc(ctx->arena, size, alignment);

  size_t total = 0;
  if (ckd_add(&total, sizeof(struct NumcKept), size))
    return nullptr;
  struct NumcKept *kept = numc_malloc(alignof(struct NumcKept), total);
  if (!kept)
    return nullptr;

  ArenaCheckpoint now = arena_checkpoint(ctx->arena);
  kept->owner = arr;
  kept->position = now.block->data + now.index;
  kept->next = ctx->kept;
  ctx->kept = kept;
  return kept->data;
}

bool numc_array_is_contiguous(NumcArray *arr) {
  size_t expected = arr->elem_size;
  for (size_t i = arr->dim; i-- > 0;) {
    if ((size_t)arr->strides[i] != expected)
      return false;
    expected *= arr->shape[i];
  }
  return true;
}

/* Copy a rows x cols block in tiles small enough to stay in cache. The
 * destination columns are adjacent. Strides are in bytes. */
static void _copy_tiled(char *dst, size_t dst_row, const char *src,
                        size_t src_row, size_t src_col, size_t rows,
                        size_t cols, size_t elem_size) {
  enum { TILE = 16 };
  switch (elem_size) {
#define TILE_CASE(size)                                       \
  case size:                                                  \
    for (size_t i = 0; i < rows; i += TILE) {                 \
      size_t i_end = rows - i < TILE ? rows : i + TILE;       \
      for (size_t j = 0; j < cols; j += TILE) {               \
        size_t j_end = cols - j < TILE ? cols : j + TILE;     \
        for (size_t r = i; r < i_end; r++)                    \
          for (size_t c = j; c < j_end; c++)                  \
            COPY_ELEM(dst + r * dst_row + c * (size),         \
                      src + r * src_row + c * src_col, size); \
      }                                                       \
    }                                                         \
    return;
    TILE_CASE(1)
    TILE_CASE(2)
    TILE_CASE(4)
    TILE_CASE(8)
#undef TILE_CASE
  default:
    unreachable();
  }
}

/* Copy a `shape` block between two strided layouts, one dimension per level. */
static void _copy_strided(char *dst, const size_t *dst_strides, const char *src,
                          const size_t *src_strides, const size_t *shape,
                          size_t dim, size_t elem_size) {
  if (dim == 0) {
    memcpy(dst, src, elem_size);
    return;
  }

  if (dim == 1) {
    size_t n = shape[0], ds = dst_strides[0], ss = src_strides[0];
    if (ds == elem_size && ss == elem_size) {
      memcpy(dst, src, n * elem_size);
      return;
    }

    /* A constant size turns each memcpy into one load and one store. */
    switch (elem_size) {
#define COPY_CASE(size)                            \
  case size:                                       \
    for (size_t i = 0; i < n; i++)                 \
      COPY_ELEM(dst + i * ds, src + i * ss, size); \
    return;
      COPY_CASE(1)
      COPY_CASE(2)
      COPY_CASE(4)
      COPY_CASE(8)
    default:
      break;
#undef COPY_CASE
    }
  }

  /* Rows that are closer together in the source than columns make a plain loop
   * miss the cache on every element. */
  if (dim == 2 && dst_strides[1] == elem_size &&
      src_strides[0] < src_strides[1]) {
    _copy_tiled(dst, dst_strides[0], src, src_strides[0], src_strides[1],
                shape[0], shape[1], elem_size);
    return;
  }

  for (size_t i = 0; i < shape[0]; i++)
    _copy_strided(dst + i * dst_strides[0], dst_strides + 1,
                  src + i * src_strides[0], src_strides + 1, shape + 1, dim - 1,
                  elem_size);
}

/* Write the elements of an array of rank 1 or more to dst in row-major order.
 */
static void _pack(char *dst, const NumcArray *arr) {
  size_t shape[arr->dim], src_strides[arr->dim], dst_strides[arr->dim];
  size_t n = 0;

  /* Drop dimensions of size 1 and merge the ones that step as one. */
  for (size_t d = 0; d < arr->dim; d++) {
    if (arr->shape[d] == 1)
      continue;
    if (n && src_strides[n - 1] == arr->strides[d] * arr->shape[d]) {
      shape[n - 1] *= arr->shape[d];
      src_strides[n - 1] = arr->strides[d];
    } else {
      shape[n] = arr->shape[d];
      src_strides[n++] = arr->strides[d];
    }
  }
  if (n == 0) {
    memcpy(dst, arr->data, arr->elem_size);
    return;
  }
  /* Cannot overflow: the byte size of the array fits in size_t. */
  _calculate_strides(dst_strides, shape, n, arr->elem_size);

  /* Walk the dimension with the smallest source stride right outside the last
   * one, so that _copy_strided can tile the two. */
  size_t p = n - 1;
  for (size_t d = 0; d < n; d++)
    if (src_strides[d] < src_strides[p])
      p = d;
  if (p != n - 1) {
    size_t len = shape[p], from = src_strides[p], to = dst_strides[p];
    for (; p < n - 2; p++) {
      shape[p] = shape[p + 1];
      src_strides[p] = src_strides[p + 1];
      dst_strides[p] = dst_strides[p + 1];
    }
    shape[p] = len;
    src_strides[p] = from;
    dst_strides[p] = to;
  }

  _copy_strided(dst, dst_strides, arr->data, src_strides, shape, n,
                arr->elem_size);
}

int numc_array_contiguous(NumcArray *arr) {
  if (!arr) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "array_contiguous: arr is NULL");
    return -1;
  }

  if (numc_array_is_contiguous(arr))
    return 0;

  void *new_data = _alloc_for(arr, arr->capacity, NUMC_SIMD_ALIGN);
  if (!new_data) {
    NUMC_SET_ERROR(NUMC_ERR_MALLOC,
                   "array_contiguous: failed to allocate %zu bytes",
                   arr->capacity);
    return -1;
  }

  _pack(new_data, arr);

  arr->data = new_data;
  if (!_calculate_strides(arr->strides, arr->shape, arr->dim, arr->elem_size)) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "array_contiguous: stride computation overflow");
    return -1;
  }
  arr->is_contiguous = true;
  return 0;
}

void numc_array_write(NumcArray *arr, const void *data) {
  if (!arr || !data)
    return;

  if (numc_array_is_contiguous(arr)) {
    memcpy(arr->data, data, arr->capacity);
    return;
  }

  const char *src = (const char *)data;
  size_t coord[NUMC_MAX_DIMENSIONS] = {};
  for (size_t i = 0; i < arr->size; i++) {
    char *dst = (char *)arr->data;
    for (size_t d = 0; d < arr->dim; d++)
      dst += coord[d] * arr->strides[d];
    memcpy(dst, src, arr->elem_size);
    src += arr->elem_size;
    for (size_t d = arr->dim; d-- > 0;) {
      if (++coord[d] < arr->shape[d])
        break;
      coord[d] = 0;
    }
  }
}

NumcArray *numc_array_copy(const NumcArray *arr) {
  if (!arr) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "array_copy: arr is NULL");
    return nullptr;
  }

  NumcArray *copy =
      _numc_array_alloc(arr->ctx, arr->shape, arr->dim, arr->dtype);
  if (!copy)
    return nullptr;

  if (arr->is_contiguous || arr->dim == 0) {
    /* Fast path: source is contiguous or scalar, direct memcpy */
    memcpy(copy->data, arr->data, arr->capacity);
  } else {
    _pack(copy->data, arr);
  }
  /* copy is always contiguous (freshly allocated by _numc_array_alloc) */
  return copy;
}

/* Do the byte ranges spanned by two arrays intersect? Interleaved views that
 * share no element count as overlapping. */
static bool _overlaps(const NumcArray *a, const NumcArray *b) {
  if (a->size == 0 || b->size == 0)
    return false;

  uintptr_t a_begin = (uintptr_t)a->data, a_end = a_begin + a->elem_size;
  for (size_t d = 0; d < a->dim; d++)
    a_end += (a->shape[d] - 1) * a->strides[d];

  uintptr_t b_begin = (uintptr_t)b->data, b_end = b_begin + b->elem_size;
  for (size_t d = 0; d < b->dim; d++)
    b_end += (b->shape[d] - 1) * b->strides[d];

  return a_begin < b_end && b_begin < a_end;
}

/* Join arrays that are views or share memory. An input with the rank of `out`
 * is concatenated along `axis`, one with a lower rank is stacked. Arguments are
 * already validated. */
static int _join_strided(NumcArray **arr, size_t n, size_t axis,
                         NumcArray *out) {
  /* Inputs that share memory with `out` must be read before it changes. */
  for (size_t i = 0; i < n; i++) {
    if (!_overlaps(arr[i], out))
      continue;

    /* Not numc_ctx_checkpoint, which would make every array older than the
     * last checkpoint. */
    ArenaCheckpoint cp = arena_checkpoint(out->ctx->arena);
    NumcArray *tmp =
        _numc_array_alloc(out->ctx, out->shape, out->dim, out->dtype);
    int ret = tmp ? _join_strided(arr, n, axis, tmp) : -1;
    if (ret == 0)
      _copy_strided(out->data, out->strides, tmp->data, tmp->strides,
                    out->shape, out->dim, out->elem_size);
    arena_restore(out->ctx->arena, cp);
    return ret;
  }

  /* Strides of `out` for one input, which lacks the new axis of a stack. */
  size_t ndim = arr[0]->dim, strides[out->dim];
  bool stack = ndim < out->dim;
  for (size_t d = 0; d < ndim; d++)
    strides[d] = out->strides[d + (stack && d >= axis)];

  char *dst = out->data;
  for (size_t i = 0; i < n; i++) {
    _copy_strided(dst, strides, arr[i]->data, arr[i]->strides, arr[i]->shape,
                  ndim, out->elem_size);
    dst += (stack ? 1 : arr[i]->shape[axis]) * out->strides[axis];
  }
  return 0;
}

/* Is `a` a view, or may it share memory with a contiguous `out`? The plain copy
 * loops handle neither. */
static inline bool _needs_strided(const NumcArray *a, const NumcArray *out) {
  uintptr_t a_begin = (uintptr_t)a->data, begin = (uintptr_t)out->data;
  return !a->is_contiguous ||
         (a_begin < begin + out->capacity && begin < a_begin + a->capacity);
}

int numc_array_concat(NumcArray **arr, size_t n, size_t axis, NumcArray *out) {
  if (!arr || !out || n == 0) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "concat: NULL or empty args (arr=%p out=%p n=%zu)",
                   (void *)arr, (void *)out, n);
    return -1;
  }

  if (!arr[0]) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "concat: arr[0] is NULL");
    return -1;
  }

  size_t ndim = arr[0]->dim;
  if (axis >= ndim) {
    NUMC_SET_ERROR(NUMC_ERR_BOUNDS, "axis must be < %zu", ndim);
    return -1;
  }

  if (out->dim != ndim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "concat: out->dim must be %zu", ndim);
    return -1;
  }

  if (arr[0]->dtype != out->dtype) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE, "arrays must have same dtype");
    return -1;
  }

  size_t sum_axis = 0;
  bool strided = !out->is_contiguous;

  for (size_t i = 0; i < n; i++) {
    if (!arr[i]) {
      NUMC_SET_ERROR(NUMC_ERR_NULL, "concat: arr[%zu] is NULL", i);
      return -1;
    }

    if (arr[i]->dim != ndim) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "arrays must have same number of dimensions");
      return -1;
    }

    if (arr[i]->dtype != out->dtype) {
      NUMC_SET_ERROR(NUMC_ERR_TYPE, "arrays must have same dtype");
      return -1;
    }

    for (size_t d = 0; d < ndim; d++) {
      if (d == axis)
        continue;

      if (arr[i]->shape[d] != arr[0]->shape[d]) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "arrays must have same shape along non-concat axis");
        return -1;
      }
    }

    sum_axis += arr[i]->shape[axis];
    strided |= _needs_strided(arr[i], out);
  }

  for (size_t d = 0; d < ndim; d++) {
    size_t expected = (d == axis) ? sum_axis : arr[0]->shape[d];
    if (out->shape[d] != expected) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE, "output shape mismatch");
      return -1;
    }
  }

  if (strided)
    return _join_strided(arr, n, axis, out);

  if (axis == 0) {
    // fast path: concat along axis=0
    unsigned char *dst = (unsigned char *)out->data;
    for (size_t i = 0; i < n; i++) {
      memcpy(dst, arr[i]->data, arr[i]->capacity);
      dst += arr[i]->capacity;
    }
  } else {
    size_t outer = 1;
    for (size_t d = 0; d < axis; d++)
      outer *= arr[0]->shape[d];

    size_t inner = out->elem_size;
    for (size_t d = axis + 1; d < ndim; d++)
      inner *= out->shape[d];


    size_t out_block = sum_axis * inner; /* bytes per outer block */
    NUMC_OMP_FOR(
        outer, out_block, for (size_t o = 0; o < outer; o++) {
          unsigned char *dst = (unsigned char *)out->data + o * out_block;
          for (size_t i = 0; i < n; i++) {
            size_t chunk = arr[i]->shape[axis] * inner;
            memcpy(dst, (unsigned char *)arr[i]->data + o * chunk, chunk);
            dst += chunk;
          }
        });
  }

  return 0;
}

int numc_array_stack(NumcArray **arr, size_t n, size_t axis, NumcArray *out) {
  if (!arr || !out || n == 0) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "stack: NULL or empty args (arr=%p, out=%p, n=%zu)",
                   (void *)arr, (void *)out, n);
    return -1;
  }

  if (!arr[0]) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "stack: arr[0] is NULL");
    return -1;
  }

  size_t ndim = arr[0]->dim;

  if (axis > ndim) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "stack: out->dim must be %zu", ndim + 1);
    return -1;
  }

  if (out->dim != ndim + 1) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "stack: out->dim must be %zu", ndim + 1);
    return -1;
  }

  bool strided = !out->is_contiguous;

  /* Every input must share rank, dtype and shape. */
  for (size_t i = 0; i < n; i++) {
    if (!arr[i]) {
      NUMC_SET_ERROR(NUMC_ERR_NULL, "stack: arr[%zu] is NULL", i);
      return -1;
    }

    if (arr[i]->dim != ndim) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "stack: arrays must have same number of dimensions");
      return -1;
    }

    if (arr[i]->dtype != out->dtype) {
      NUMC_SET_ERROR(NUMC_ERR_TYPE, "stack: arrays must have same dtype");
      return -1;
    }

    for (size_t d = 0; d < ndim; d++) {
      if (arr[i]->shape[d] != arr[0]->shape[d]) {
        NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                       "stack: all arrays must have same shape");
        return -1;
      }
    }

    strided |= _needs_strided(arr[i], out);
  }

  /* out shape == inputs' dims with the new axis (size n) spliced in at `axis`.
   */
  for (size_t d = 0; d < out->dim; d++) {
    size_t expected;
    if (d < axis)
      expected = arr[0]->shape[d];
    else if (d == axis)
      expected = n;
    else
      expected = arr[0]->shape[d - 1];

    if (out->shape[d] != expected) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE, "stack: output shape mismatch");
      return -1;
    }
  }

  if (strided)
    return _join_strided(arr, n, axis, out);

  if (axis == 0) {
    unsigned char *dst = (unsigned char *)out->data;
    for (size_t i = 0; i < n; i++) {
      memcpy(dst, arr[i]->data, arr[i]->capacity);
      dst += arr[i]->capacity;
    }
  } else {
    size_t outer = 1;
    for (size_t d = 0; d < axis; d++)
      outer *= arr[0]->shape[d];

    size_t inner = out->elem_size;
    for (size_t d = axis; d < ndim; d++)
      inner *= arr[0]->shape[d];

    size_t out_block = n * inner;
    NUMC_OMP_FOR(
        outer, out_block, for (size_t o = 0; o < outer; o++) {
          unsigned char *dst = (unsigned char *)out->data + o * out_block;
          for (size_t i = 0; i < n; i++) {
            memcpy(dst + i * inner, (unsigned char *)arr[i]->data + o * inner,
                   inner);
          }
        });
  }
  return 0;
}

/* Are the elements packed in row-major order? A dimension of size 1 is never
 * stepped, so its stride does not matter here, unlike in
 * numc_array_is_contiguous. */
static bool _is_packed(const NumcArray *arr) {
  size_t expected = arr->elem_size;
  for (size_t i = arr->dim; i-- > 0;) {
    if (arr->shape[i] != 1 && arr->strides[i] != expected)
      return false;
    expected *= arr->shape[i];
  }
  return true;
}

int numc_array_reshape(NumcArray *arr, const size_t *new_shape,
                       size_t new_dim) {
  if (!arr || !new_shape || new_dim == 0) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "reshape: NULL or invalid args (arr=%p new_shape=%p "
                   "new_dim=%zu)",
                   (void *)arr, (const void *)new_shape, new_dim);
    return -1;
  }

  if (new_dim > NUMC_MAX_DIMENSIONS) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "reshape: rank %zu is above %d", new_dim,
                   NUMC_MAX_DIMENSIONS);
    return -1;
  }

  size_t size = 1;
  for (size_t i = 0; i < new_dim; i++) {
    if (ckd_mul(&size, size, new_shape[i])) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                     "reshape: element count overflow at dim %zu", i);
      return -1;
    }
  }

  if (size != arr->size) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "reshape: cannot reshape array of size %zu into size %zu",
                   arr->size, size);
    return -1;
  }

  /* The current buffers hold at least max(arr->dim, NUMC_MAX_INLINE_DIMS)
   * entries. Nothing in `arr` changes until every allocation has worked. */
  size_t *shape = arr->shape, *strides = arr->strides;
  if (new_dim > NUMC_MAX_INLINE_DIMS && new_dim > arr->dim) {
    shape = _alloc_for(arr, 2 * new_dim * sizeof(size_t), alignof(size_t));
    if (!shape) {
      NUMC_SET_ERROR(NUMC_ERR_MALLOC,
                     "reshape: failed to allocate strides/shape");
      return -1;
    }
    strides = shape + new_dim;
  }

  /* A view that is not packed gets its own copy in row-major order. */
  if (!arr->is_contiguous && !_is_packed(arr) && numc_array_contiguous(arr))
    return -1;

  arr->shape = shape;
  arr->strides = strides;
  arr->dim = new_dim;
  memcpy(shape, new_shape, new_dim * sizeof(size_t));
  /* Cannot overflow: the byte size of the array fits in size_t. */
  _calculate_strides(strides, new_shape, new_dim, arr->elem_size);
  arr->is_contiguous = true;
  return 0;
}

NumcArray *numc_array_reshape_copy(const NumcArray *arr,
                                   const size_t *new_shape, size_t new_dim) {
  if (!arr || !new_shape || new_dim == 0) {
    NUMC_SET_ERROR(NUMC_ERR_NULL,
                   "reshape_copy: NULL or invalid args (arr=%p new_shape=%p "
                   "new_dim=%zu)",
                   (const void *)arr, (const void *)new_shape, new_dim);
    return nullptr;
  }

  NumcArray *copy = numc_array_copy(arr);
  if (!copy)
    return nullptr;

  if (numc_array_reshape(copy, new_shape, new_dim) < 0) {
    return nullptr;
  }

  return copy;
}

int numc_array_transpose(NumcArray *arr, const size_t *axes) {
  if (!arr || !axes) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "transpose: NULL arg (arr=%p axes=%p)",
                   (void *)arr, (const void *)axes);
    return -1;
  }

  size_t axes_buff[arr->dim];
  memcpy(axes_buff, axes, arr->dim * sizeof(size_t));

  uint64_t seen = 0;
  size_t shape_buff[arr->dim];
  size_t stride_buff[arr->dim];
  for (size_t i = 0; i < arr->dim; i++) {
    size_t ax = axes_buff[i];
    if (ax >= arr->dim) {
      NUMC_SET_ERROR(NUMC_ERR_BOUNDS,
                     "transpose: axis %zu out of range (ndim=%zu)", ax,
                     arr->dim);
      return -1;
    }

    if (seen & (UINT64_C(1) << ax)) {
      NUMC_SET_ERROR(NUMC_ERR_SHAPE, "transpose: repeated axis %zu", ax);
      return -1;
    }

    seen |= UINT64_C(1) << ax;

    shape_buff[i] = arr->shape[ax];
    stride_buff[i] = arr->strides[ax];
  }

  memcpy(arr->shape, shape_buff, arr->dim * sizeof(size_t));
  memcpy(arr->strides, stride_buff, arr->dim * sizeof(size_t));
  arr->is_contiguous = numc_array_is_contiguous(arr);
  return 0;
}

NumcArray *numc_array_transpose_copy(const NumcArray *arr, const size_t *axes) {
  if (!arr || !axes) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "transpose_copy: NULL arg (arr=%p axes=%p)",
                   (const void *)arr, (const void *)axes);
    return nullptr;
  }

  NumcArray *copy = numc_array_copy(arr);
  if (!copy)
    return nullptr;

  if (numc_array_transpose(copy, axes) < 0) {
    return nullptr;
  }

  return copy;
}

NumcArray *numc_array_slice(const NumcArray *arr, NumcSlice *slice) {
  if (!arr || !slice) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "slice: NULL arg (arr=%p slice=%p)",
                   (const void *)arr, (void *)slice);
    return nullptr;
  }
  if (slice->axis >= arr->dim) {
    NUMC_SET_ERROR(NUMC_ERR_BOUNDS, "slice: axis %zu out of range (ndim=%zu)",
                   slice->axis, arr->dim);
    return nullptr;
  }

  size_t dim_size = arr->shape[slice->axis];

  /* Reject slicing on zero-sized dimensions */
  if (dim_size == 0) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE,
                   "slice: cannot slice zero-sized dimension %zu", slice->axis);
    return nullptr;
  }

  // Default: step=0 -> 1, stop=0 -> full extent
  if (slice->step == 0)
    slice->step = 1;
  if (slice->stop == 0 || slice->stop > dim_size)
    slice->stop = dim_size;
  if (slice->start >= dim_size) {
    NUMC_SET_ERROR(NUMC_ERR_BOUNDS,
                   "slice: start %zu out of range (dim_size=%zu)", slice->start,
                   dim_size);
    return nullptr;
  }
  if (slice->start >= slice->stop) {
    NUMC_SET_ERROR(NUMC_ERR_VALUE, "slice: empty range (start=%zu >= stop=%zu)",
                   slice->start, slice->stop);
    return nullptr;
  }

  NumcArray *view =
      arena_alloc(arr->ctx->arena, sizeof(NumcArray), alignof(NumcArray));
  if (!view) {
    NUMC_SET_ERROR(NUMC_ERR_MALLOC, "slice: failed to allocate view header");
    return nullptr;
  }

  view->ctx = arr->ctx;
  view->dim = arr->dim;
  view->elem_size = arr->elem_size;
  view->dtype = arr->dtype;
  if (_init_dims(view, arr->ctx, arr->dim))
    return nullptr;
  memcpy(view->shape, arr->shape, arr->dim * sizeof(size_t));
  memcpy(view->strides, arr->strides, arr->dim * sizeof(size_t));

  view->data = (char *)arr->data + slice->start * arr->strides[slice->axis];
  view->shape[slice->axis] =
      (slice->stop - slice->start + slice->step - 1) / slice->step;
  view->strides[slice->axis] = arr->strides[slice->axis] * slice->step;

  size_t size = 1;
  for (size_t d = 0; d < view->dim; d++)
    size *= view->shape[d];
  view->size = size;
  view->capacity = size * view->elem_size;
  view->is_contiguous = numc_array_is_contiguous(view);

  return view;
}

size_t numc_array_size(const NumcArray *arr) {
  return arr->size;
}
size_t numc_array_capacity(const NumcArray *arr) {
  return arr->capacity;
}
size_t numc_array_elem_size(const NumcArray *arr) {
  return arr->elem_size;
}
size_t numc_array_ndim(const NumcArray *arr) {
  return arr->dim;
}
void numc_array_shape(const NumcArray *arr, size_t *shape) {
  memcpy(shape, arr->shape, arr->dim * sizeof(size_t));
}
void numc_array_strides(const NumcArray *arr, size_t *strides) {
  memcpy(strides, arr->strides, arr->dim * sizeof(size_t));
}

NumcDType numc_array_dtype(const NumcArray *arr) {
  return arr->dtype;
}
void *numc_array_data(const NumcArray *arr) {
  return arr->data;
}

void numc_ctx_free(NumcCtx *ctx) {
  if (!ctx)
    return;

  while (ctx->kept) {
    struct NumcKept *next = ctx->kept->next;
    numc_free(ctx->kept);
    ctx->kept = next;
  }
  arena_free(ctx->arena);
  numc_free(ctx);
}

NumcCheckpoint numc_ctx_checkpoint(NumcCtx *ctx) {
  assert(ctx != nullptr);
  ArenaCheckpoint cp = arena_checkpoint(ctx->arena);
  ctx->last = cp;
  return (NumcCheckpoint){._block = cp.block, ._index = cp.index};
}

/* Free the kept buffers that no array older than the checkpoint can use. Runs
 * before arena_restore, which frees the blocks that positions point into. */
__attribute__((noinline)) static void _release_kept(NumcCtx *ctx,
                                                    ArenaCheckpoint cp) {
  const void *position = cp.block ? cp.block->data + cp.index : nullptr;
  struct NumcKept **link = &ctx->kept;
  while (*link) {
    struct NumcKept *kept = *link;
    const NumcArray *owner = kept->owner;
    bool later = arena_is_after(cp, kept->position);

    /* An owner after the checkpoint is freed with it, whatever it points at. */
    if (arena_is_after(cp, owner) ||
        (later && owner->data != (void *)kept->data &&
         owner->shape != (void *)kept->data)) {
      *link = kept->next;
      numc_free(kept);
      continue;
    }

    /* The next view of this buffer can sit right at the checkpoint. */
    if (later)
      kept->position = position;
    link = &kept->next;
  }
}

void numc_ctx_restore(NumcCtx *ctx, NumcCheckpoint checkpoint) {
  assert(ctx != nullptr);
  ArenaCheckpoint cp = {.block = (struct ArenaBlock *)checkpoint._block,
                        .index = checkpoint._index};
  if (ctx->kept)
    _release_kept(ctx, cp);
  arena_restore(ctx->arena, cp);
  ctx->last = cp;
}

/* -- One-hot encoding ----------------------------------------------- */

/* Threads start above 100k rows. Each row writes one element, so small inputs
 * finish before threads would start. Empirical. */

[[maybe_unused]] static constexpr int ONE_HOT_OMP_ROWS = 100000;

#define DEFINE_ONE_HOT_KERN(DTYPE_ENUM, C_TYPE)                                       \
  static void _one_hot_f32_##DTYPE_ENUM(const char *lp, intptr_t lstride,             \
                                        float *op, size_t n, size_t nc) {             \
    NUMC_PRAGMA(omp parallel for schedule(static) if ((int64_t)n > ONE_HOT_OMP_ROWS)) \
    for (size_t i = 0; i < n; i++) {                                                  \
      int64_t idx = (int64_t)(*(const C_TYPE *)(lp + (intptr_t)i * lstride));         \
      if (idx >= 0 && (size_t)idx < nc)                                               \
        op[i * nc + (size_t)idx] = 1.0f;                                              \
    }                                                                                 \
  }                                                                                   \
  static void _one_hot_f64_##DTYPE_ENUM(const char *lp, intptr_t lstride,             \
                                        double *op, size_t n, size_t nc) {            \
    NUMC_PRAGMA(omp parallel for schedule(static) if ((int64_t)n > ONE_HOT_OMP_ROWS)) \
    for (size_t i = 0; i < n; i++) {                                                  \
      int64_t idx = (int64_t)(*(const C_TYPE *)(lp + (intptr_t)i * lstride));         \
      if (idx >= 0 && (size_t)idx < nc)                                               \
        op[i * nc + (size_t)idx] = 1.0;                                               \
    }                                                                                 \
  }

GENERATE_INT_NUMC_TYPES(DEFINE_ONE_HOT_KERN)
#undef DEFINE_ONE_HOT_KERN

typedef void (*OneHotF32Kern)(const char *, intptr_t, float *, size_t, size_t);
typedef void (*OneHotF64Kern)(const char *, intptr_t, double *, size_t, size_t);

#define F32_ENTRY(DTYPE_ENUM, C_TYPE) [DTYPE_ENUM] = _one_hot_f32_##DTYPE_ENUM,
#define F64_ENTRY(DTYPE_ENUM, C_TYPE) [DTYPE_ENUM] = _one_hot_f64_##DTYPE_ENUM,

static const OneHotF32Kern one_hot_f32_table[] = {
    GENERATE_INT_NUMC_TYPES(F32_ENTRY)};
static const OneHotF64Kern one_hot_f64_table[] = {
    GENERATE_INT_NUMC_TYPES(F64_ENTRY)};

#undef F32_ENTRY
#undef F64_ENTRY

NumcArray *numc_one_hot(NumcCtx *ctx, const NumcArray *labels,
                        size_t num_classes, NumcDType dtype) {
  if (!ctx || !labels) {
    NUMC_SET_ERROR(NUMC_ERR_NULL, "one_hot: NULL arg (ctx=%p labels=%p)",
                   (void *)ctx, (const void *)labels);
    return nullptr;
  }

  if (labels->dim != 1) {
    NUMC_SET_ERROR(NUMC_ERR_SHAPE, "one_hot: labels must be 1-D (got %zu-D)",
                   labels->dim);
    return nullptr;
  }
  if (numc_dtype_is_float(labels->dtype)) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "one_hot: labels must be integer dtype (got %d)",
                   labels->dtype);
    return nullptr;
  }
  if (!numc_dtype_is_float(dtype)) {
    NUMC_SET_ERROR(NUMC_ERR_TYPE,
                   "one_hot: output dtype must be float (got %d)", dtype);
    return nullptr;
  }

  size_t n = labels->size;
  size_t shape[2] = {n, num_classes};
  NumcArray *out = numc_array_create(ctx, shape, 2, dtype, nullptr);
  if (!out)
    return nullptr;

  const char *lp = (const char *)labels->data;
  intptr_t lstride = (intptr_t)labels->strides[0];

  if (dtype == NUMC_DTYPE_FLOAT32) {
    OneHotF32Kern kern = one_hot_f32_table[labels->dtype];
    kern(lp, lstride, (float *)out->data, n, num_classes);
  } else {
    OneHotF64Kern kern = one_hot_f64_table[labels->dtype];
    kern(lp, lstride, (double *)out->data, n, num_classes);
  }

  return out;
}
