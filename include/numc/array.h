#ifndef NUMC_ARRAY_H
#define NUMC_ARRAY_H

#include "numc/dtype.h"
#include "numc/export.h"
#include <stdbool.h>
#include <stddef.h>

/* Opaque types — defined in src/internal.h */
typedef struct NumcCtx NumcCtx;
typedef struct NumcArray NumcArray;

typedef struct {
  size_t axis, start, stop, step;
} NumcSlice;

/** Expands to the `shape, dim` argument pair: numc_array_create(ctx,
 * NUMC_SHAPE(2, 3), ...). */
#define NUMC_SHAPE(...)          \
  (const size_t[]){__VA_ARGS__}, \
      (sizeof((const size_t[]){__VA_ARGS__}) / sizeof(size_t))

#define NUMC_SLICE(arr, ...) numc_array_slice((arr), &(NumcSlice){__VA_ARGS__})

/* Functions that return a pointer give NULL on failure. Functions that return
 * int give 0 on success and a negative value on failure. numc_get_error() says
 * why. */

/* --- Context --- */

/** A saved allocation point of a context. */
typedef struct {
  void *_block;
  size_t _index;
} NumcCheckpoint;

/** Create a context. It owns every array made from it. */
NUMC_NODISCARD NUMC_API NumcCtx *numc_ctx_create(void);

/** Free the context and all its arrays. NULL-safe. */
NUMC_API void numc_ctx_free(NumcCtx *ctx);

/** Save the current allocation point. */
NUMC_API NumcCheckpoint numc_ctx_checkpoint(NumcCtx *ctx);

/** Free every array created after the checkpoint. Older arrays stay valid with
 * their current shape and data, even if they were repacked or reshaped after
 * the checkpoint. */
NUMC_API void numc_ctx_restore(NumcCtx *ctx, NumcCheckpoint checkpoint);

/* --- Array creation --- */

/** Create an array filled with `value`, a pointer to one element of `dtype`.
 * nullptr fills with zeros. An array has at most 64 dimensions. */
NUMC_NODISCARD NUMC_API NumcArray *
numc_array_create(NumcCtx *ctx, const size_t *shape, size_t dim,
                  NumcDType dtype, const void *value);

/** Copy an array into the same context. */
NUMC_NODISCARD NUMC_API NumcArray *numc_array_copy(const NumcArray *arr);

/** Copy numc_array_capacity() bytes from `data`, in row-major order, into the
 * array. A view only changes its own elements. */
NUMC_API void numc_array_write(NumcArray *arr, const void *data);

/* --- Shape manipulation --- */

/** Join `n` arrays along an existing axis. Dtypes and all other dimensions must
 * match. Inputs and `out` may be views and may share memory. */
NUMC_NODISCARD NUMC_API int numc_array_concat(NumcArray **arr, size_t n,
                                              size_t axis, NumcArray *out);
/** Join `n` arrays of the same shape along a new axis, where 0 <= axis <= rank.
 * Inputs and `out` may be views and may share memory. */
NUMC_NODISCARD NUMC_API int numc_array_stack(NumcArray **arr, size_t n,
                                             size_t axis, NumcArray *out);

/** Change the shape in place. The element count must stay the same and the new
 * rank is at most 64. Elements keep their row-major order. A view whose
 * elements are not packed in memory in that order gets its own packed copy, so
 * later writes to it do not reach the parent. Any other view stays attached. */
NUMC_NODISCARD NUMC_API int
numc_array_reshape(NumcArray *arr, const size_t *new_shape, size_t new_dim);

/** Copy the array with a new shape. */
NUMC_NODISCARD NUMC_API NumcArray *
numc_array_reshape_copy(const NumcArray *arr, const size_t *new_shape,
                        size_t new_dim);

/** Reorder the dimensions in place. `axes` lists the old axes in their new
 * order. */
NUMC_NODISCARD NUMC_API int numc_array_transpose(NumcArray *arr,
                                                 const size_t *axes);

/** Copy the array with its dimensions reordered. */
NUMC_NODISCARD NUMC_API NumcArray *
numc_array_transpose_copy(const NumcArray *arr, const size_t *axes);

/** View of one axis from `start` up to but not including `stop`. Shares the
 * data. `step` must be >= 1. */
NUMC_NODISCARD NUMC_API NumcArray *numc_array_slice(const NumcArray *arr,
                                                    NumcSlice *slice);

/** True if the elements are packed in row-major order. */
NUMC_API bool numc_array_is_contiguous(NumcArray *arr);

/** Repack the array in row-major order, in place. */
NUMC_NODISCARD NUMC_API int numc_array_contiguous(NumcArray *arr);

/* --- Properties --- */

/** Number of elements. */
NUMC_API size_t numc_array_size(const NumcArray *arr);

/** Size of the data in bytes. */
NUMC_API size_t numc_array_capacity(const NumcArray *arr);

/** Size of one element in bytes. */
NUMC_API size_t numc_array_elem_size(const NumcArray *arr);

/** Number of dimensions. */
NUMC_API size_t numc_array_ndim(const NumcArray *arr);

/** Copy the shape into a buffer of numc_array_ndim() entries. */
NUMC_API void numc_array_shape(const NumcArray *arr, size_t *shape);

/** Copy the strides, in bytes, into a buffer of numc_array_ndim() entries. */
NUMC_API void numc_array_strides(const NumcArray *arr, size_t *strides);

/** Element type. */
NUMC_API NumcDType numc_array_dtype(const NumcArray *arr);

/** Pointer to the first element. */
NUMC_API void *numc_array_data(const NumcArray *arr);

/* --- One-hot encoding --- */

/** Turn n integer labels into an (n, num_classes) array with a 1 at each label.
 * `dtype` must be a float type. */
NUMC_NODISCARD NUMC_API NumcArray *numc_one_hot(NumcCtx *ctx,
                                                const NumcArray *labels,
                                                size_t num_classes,
                                                NumcDType dtype);

/* --- Print --- */

/** Print the array to stdout. */
NUMC_API void numc_array_print(const NumcArray *array);

#endif
