#include "../helpers.h"

#ifdef __linux__
#include <sys/resource.h>
#endif

#if defined(__SANITIZE_ADDRESS__)
#define TEST_ASAN
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TEST_ASAN
#endif
#endif

#define MAX_RANK 16

static const size_t SWAP[] = {1, 0};

/* A 3x4 iota after a transpose, in row-major order. */
static const int32_t TRANSPOSED[] = {0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11};

/* int32 array that counts up from `start`. */
static NumcArray *iota(NumcCtx *ctx, const size_t *shape, size_t dim,
                       int32_t start) {
  NumcArray *arr =
      numc_array_create(ctx, shape, dim, NUMC_DTYPE_INT32, nullptr);
  if (!arr)
    return nullptr;
  int32_t *data = numc_array_data(arr);
  for (size_t i = 0; i < numc_array_size(arr); i++)
    data[i] = start + (int32_t)i;
  return arr;
}

/* Overwrite the space that a restore freed. */
static bool reuse_space(NumcCtx *ctx) {
  const int32_t junk = -77;
  for (int i = 0; i < 4; i++)
    if (!numc_array_create(ctx, NUMC_SHAPE(4096), NUMC_DTYPE_INT32, &junk))
      return false;
  return true;
}

/* Has the array this shape, and these elements in row-major order? */
static bool holds(const NumcArray *arr, const size_t *shape, size_t dim,
                  const int32_t *want) {
  size_t got_shape[MAX_RANK], strides[MAX_RANK], coord[MAX_RANK] = {};
  if (numc_array_ndim(arr) != dim)
    return false;
  numc_array_shape(arr, got_shape);
  numc_array_strides(arr, strides);
  if (memcmp(got_shape, shape, dim * sizeof(size_t)) != 0)
    return false;

  const char *data = numc_array_data(arr);
  for (size_t i = 0; i < numc_array_size(arr); i++) {
    size_t offset = 0;
    for (size_t d = 0; d < dim; d++)
      offset += coord[d] * strides[d];
    int32_t value;
    memcpy(&value, data + offset, sizeof(value));
    if (value != want[i])
      return false;
    for (size_t d = dim; d-- > 0;) {
      if (++coord[d] < shape[d])
        break;
      coord[d] = 0;
    }
  }
  return true;
}

/* The same, for an array that must also have row-major strides. */
static bool holds_packed(NumcArray *arr, const size_t *shape, size_t dim,
                         const int32_t *want) {
  return holds(arr, shape, dim, want) && numc_array_is_contiguous(arr);
}

static int repack_transposed(NumcArray *arr) {
  return numc_array_transpose(arr, SWAP) || numc_array_contiguous(arr);
}

static int test_restore_frees_later_arrays(void) {
  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG(ctx != nullptr, "ctx should be created");

  size_t shape[] = {1000};
  NumcArray *persistent =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  ASSERT_MSG_CTX(persistent != nullptr, "persistent array", ctx);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  for (int i = 0; i < 100; i++) {
    NumcArray *temp =
        numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
    ASSERT_MSG_CTX(temp != nullptr, "temporary array", ctx);
  }
  numc_ctx_restore(ctx, cp);

  NumcArray *new_arr =
      numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  ASSERT_MSG_CTX(new_arr != nullptr, "array after the restore", ctx);

  numc_ctx_free(ctx);
  return 0;
}

static int test_contiguous_survives(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(repack_transposed(arr) == 0, "repack", ctx);
  ASSERT_MSG_CTX((uintptr_t)numc_array_data(arr) % 32 == 0,
                 "repacked data is not aligned", ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  ASSERT_MSG_CTX(holds_packed(arr, NUMC_SHAPE(4, 3), TRANSPOSED),
                 "repacked array changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_reshape_transposed_survives(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(numc_array_transpose(arr, SWAP) == 0, "transpose", ctx);
  ASSERT_MSG_CTX(numc_array_reshape(arr, NUMC_SHAPE(2, 6)) == 0, "reshape",
                 ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  ASSERT_MSG_CTX(holds_packed(arr, NUMC_SHAPE(2, 6), TRANSPOSED),
                 "reshaped array changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_reshape_slice_survives(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *parent = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcArray *view = NUMC_SLICE(parent, .axis = 1, .step = 2);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(numc_array_reshape(view, NUMC_SHAPE(2, 3)) == 0, "reshape",
                 ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  const int32_t even[] = {0, 2, 4, 6, 8, 10};
  const int32_t all[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  ASSERT_MSG_CTX(holds_packed(view, NUMC_SHAPE(2, 3), even),
                 "reshaped view changed", ctx);
  ASSERT_MSG_CTX(holds_packed(parent, NUMC_SHAPE(3, 4), all), "parent changed",
                 ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_reshape_rank_4_to_9_survives(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(1, 3, 1, 4), 0);
  const size_t axes[] = {0, 3, 2, 1};

  /* The transpose makes one call allocate both a shape and new data. */
  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(numc_array_transpose(arr, axes) == 0, "transpose", ctx);
  ASSERT_MSG_CTX(
      numc_array_reshape(arr, NUMC_SHAPE(1, 2, 1, 1, 3, 1, 1, 2, 1)) == 0,
      "reshape", ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  ASSERT_MSG_CTX(
      holds_packed(arr, NUMC_SHAPE(1, 2, 1, 1, 3, 1, 1, 2, 1), TRANSPOSED),
      "rank 9 array changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_reshape_rank_9_to_12_survives(void) {
  /* The rank 9 shape is made before the checkpoint, then after it. */
  for (int late = 0; late < 2; late++) {
    NumcCtx *ctx = numc_ctx_create();
    NumcArray *arr = iota(ctx, NUMC_SHAPE(12), 0);

    NumcCheckpoint cp = {};
    if (late)
      cp = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(
        numc_array_reshape(arr, NUMC_SHAPE(3, 1, 1, 1, 1, 1, 1, 1, 4)) == 0,
        "reshape to rank 9", ctx);
    if (!late)
      cp = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(numc_array_reshape(arr, NUMC_SHAPE(1, 2, 1, 1, 3, 1, 1, 1, 1,
                                                      1, 2, 1)) == 0,
                   "reshape to rank 12", ctx);
    numc_ctx_restore(ctx, cp);
    ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

    const int32_t all[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    ASSERT_MSG_CTX(
        holds_packed(arr, NUMC_SHAPE(1, 2, 1, 1, 3, 1, 1, 1, 1, 1, 2, 1), all),
        "rank 12 array changed", ctx);
    numc_ctx_free(ctx);
  }
  return 0;
}

static int test_concat_arguments_survive(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcArray *big = iota(ctx, NUMC_SHAPE(4, 12), 100);
  NumcArray *out = NUMC_SLICE(big, .axis = 1, .step = 2);
  NumcArray *square = iota(ctx, NUMC_SHAPE(4, 4), 0);
  NumcArray *halves[] = {NUMC_SLICE(square, .axis = 0, .start = 2),
                         NUMC_SLICE(square, .axis = 0, .stop = 2)};
  ASSERT_MSG_CTX(numc_array_transpose(arr, SWAP) == 0, "transpose", ctx);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  NumcArray *twice[] = {arr, arr};
  ASSERT_MSG_CTX(numc_array_concat(twice, 2, 1, out) == 0, "concat", ctx);
  ASSERT_MSG_CTX(numc_array_concat(halves, 2, 0, square) == 0,
                 "overlapping concat", ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  int32_t joined[24], swapped[16];
  for (int i = 0; i < 24; i++)
    joined[i] = TRANSPOSED[i / 6 * 3 + i % 3];
  for (int i = 0; i < 16; i++)
    swapped[i] = (i + 8) % 16;
  ASSERT_MSG_CTX(holds(arr, NUMC_SHAPE(4, 3), TRANSPOSED), "input changed",
                 ctx);
  ASSERT_MSG_CTX(holds(out, NUMC_SHAPE(4, 6), joined), "out changed", ctx);
  ASSERT_MSG_CTX(holds(square, NUMC_SHAPE(4, 4), swapped),
                 "overlapping out changed", ctx);
  ASSERT_MSG_CTX(holds(halves[0], NUMC_SHAPE(2, 4), swapped + 8),
                 "overlapping input changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_stack_arguments_survive(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcArray *big = iota(ctx, NUMC_SHAPE(2, 4, 6), 100);
  NumcArray *out = NUMC_SLICE(big, .axis = 2, .step = 2);
  NumcArray *square = iota(ctx, NUMC_SHAPE(2, 4), 0);
  NumcArray *rows[] = {NUMC_SLICE(square, .axis = 0, .start = 1),
                       NUMC_SLICE(square, .axis = 0, .stop = 1)};
  ASSERT_MSG_CTX(numc_array_transpose(arr, SWAP) == 0, "transpose", ctx);
  for (int i = 0; i < 2; i++)
    ASSERT_MSG_CTX(numc_array_reshape(rows[i], NUMC_SHAPE(4)) == 0, "reshape",
                   ctx);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  NumcArray *twice[] = {arr, arr};
  ASSERT_MSG_CTX(numc_array_stack(twice, 2, 0, out) == 0, "stack", ctx);
  ASSERT_MSG_CTX(numc_array_stack(rows, 2, 0, square) == 0, "overlapping stack",
                 ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  int32_t joined[24], swapped[8];
  for (int i = 0; i < 24; i++)
    joined[i] = TRANSPOSED[i % 12];
  for (int i = 0; i < 8; i++)
    swapped[i] = (i + 4) % 8;
  ASSERT_MSG_CTX(holds(arr, NUMC_SHAPE(4, 3), TRANSPOSED), "input changed",
                 ctx);
  ASSERT_MSG_CTX(holds(out, NUMC_SHAPE(2, 4, 3), joined), "out changed", ctx);
  ASSERT_MSG_CTX(holds(square, NUMC_SHAPE(2, 4), swapped),
                 "overlapping out changed", ctx);
  ASSERT_MSG_CTX(holds(rows[0], NUMC_SHAPE(4), swapped + 4),
                 "overlapping input changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_nested_checkpoints(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *oldest = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcCheckpoint outer = numc_ctx_checkpoint(ctx);
  NumcArray *middle = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcCheckpoint inner = numc_ctx_checkpoint(ctx);

  ASSERT_MSG_CTX(repack_transposed(oldest) == 0, "repack oldest", ctx);
  ASSERT_MSG_CTX(repack_transposed(middle) == 0, "repack middle", ctx);
  numc_ctx_restore(ctx, inner);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
  ASSERT_MSG_CTX(holds_packed(oldest, NUMC_SHAPE(4, 3), TRANSPOSED) &&
                     holds_packed(middle, NUMC_SHAPE(4, 3), TRANSPOSED),
                 "array changed by the inner restore", ctx);

  numc_ctx_restore(ctx, outer);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
  ASSERT_MSG_CTX(holds_packed(oldest, NUMC_SHAPE(4, 3), TRANSPOSED),
                 "array changed by the outer restore", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_same_checkpoint_restored_often(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);
  const int32_t all[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  for (int i = 0; i < 6; i++) {
    /* Every second round leaves the array alone. */
    if (i % 2 == 0)
      ASSERT_MSG_CTX(repack_transposed(arr) == 0, "repack", ctx);
    numc_ctx_restore(ctx, cp);
    ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
    bool swapped = i / 2 % 2 == 0;
    ASSERT_MSG_CTX(swapped ? holds_packed(arr, NUMC_SHAPE(4, 3), TRANSPOSED)
                           : holds_packed(arr, NUMC_SHAPE(3, 4), all),
                   "repacked array changed", ctx);
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_view_of_repacked_data_survives(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcCheckpoint first = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(repack_transposed(arr) == 0, "first repack", ctx);
  NumcArray *view = NUMC_SLICE(arr, .axis = 0, .start = 1);

  /* The view still reads the first buffer when `arr` moves to a second one. */
  NumcCheckpoint second = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(repack_transposed(arr) == 0, "second repack", ctx);
  numc_ctx_restore(ctx, second);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  const int32_t all[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  ASSERT_MSG_CTX(holds(view, NUMC_SHAPE(3, 3), TRANSPOSED + 3), "view changed",
                 ctx);
  ASSERT_MSG_CTX(holds_packed(arr, NUMC_SHAPE(3, 4), all), "array changed",
                 ctx);

  numc_ctx_restore(ctx, first);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
  ASSERT_MSG_CTX(holds_packed(arr, NUMC_SHAPE(3, 4), all),
                 "array changed by the first restore", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_view_before_the_repack_position_survives(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);
  NumcArray *other = iota(ctx, NUMC_SHAPE(3, 4), 50);

  /* Repack far behind the first checkpoint. */
  NumcCheckpoint first = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
  ASSERT_MSG_CTX(repack_transposed(arr) == 0, "first repack", ctx);
  numc_ctx_restore(ctx, first);

  /* The view and the second checkpoint sit before that position. */
  NumcArray *view = NUMC_SLICE(arr, .axis = 0, .start = 1);
  NumcCheckpoint second = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(repack_transposed(arr) == 0, "second repack", ctx);
  numc_ctx_restore(ctx, second);

  /* If the first buffer was freed, this repack gets the same memory. */
  ASSERT_MSG_CTX(repack_transposed(other) == 0, "third repack", ctx);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
  ASSERT_MSG_CTX(holds(view, NUMC_SHAPE(3, 3), TRANSPOSED + 3), "view changed",
                 ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_restore_across_blocks(void) {
  NumcCtx *ctx = numc_ctx_create();
  const uint8_t junk = 7;
  NumcArray *first = iota(ctx, NUMC_SHAPE(3, 4), 0);
  /* 9 MB does not fit into the rest of the first 8 MB block. */
  NumcArray *big =
      numc_array_create(ctx, NUMC_SHAPE(9 << 20), NUMC_DTYPE_UINT8, &junk);
  NumcArray *second = iota(ctx, NUMC_SHAPE(3, 4), 0);
  ASSERT_MSG_CTX(first && big && second, "create", ctx);

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  ASSERT_MSG_CTX(numc_array_create(ctx, NUMC_SHAPE(40 << 20), NUMC_DTYPE_UINT8,
                                   &junk) != nullptr,
                 "create in a later block", ctx);
  ASSERT_MSG_CTX(repack_transposed(first) == 0, "repack first", ctx);
  ASSERT_MSG_CTX(repack_transposed(second) == 0, "repack second", ctx);
  numc_ctx_restore(ctx, cp);
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

  ASSERT_MSG_CTX(holds_packed(first, NUMC_SHAPE(4, 3), TRANSPOSED) &&
                     holds_packed(second, NUMC_SHAPE(4, 3), TRANSPOSED),
                 "repacked array changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

static int test_empty_checkpoint_frees_everything(void) {
  NumcCtx *ctx = numc_ctx_create();
  NumcCheckpoint empty = numc_ctx_checkpoint(ctx);

  for (int i = 0; i < 3; i++) {
    NumcArray *arr = iota(ctx, NUMC_SHAPE(3, 4), 0);
    NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(repack_transposed(arr) == 0, "repack", ctx);
    numc_ctx_restore(ctx, cp);
    ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);
    ASSERT_MSG_CTX(holds_packed(arr, NUMC_SHAPE(4, 3), TRANSPOSED),
                   "repacked array changed", ctx);

    numc_ctx_restore(ctx, empty);
    NumcCheckpoint now = numc_ctx_checkpoint(ctx);
    ASSERT_MSG_CTX(!now._block && now._index == 0, "context is not empty", ctx);
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_repack_loop_keeps_memory_bounded(void) {
  NumcCtx *ctx = numc_ctx_create();
  /* 8 MB. The last axis stays packed, so each repack copies whole rows. */
  size_t shape[] = {2, 1024, 1024};
  const size_t axes[] = {1, 0, 2};
  NumcArray *arr = iota(ctx, shape, 3, 0);
  ASSERT_MSG_CTX(arr, "create", ctx);

#ifdef __linux__
  struct rusage before, after;
  ASSERT_MSG_CTX(getrusage(RUSAGE_SELF, &before) == 0, "getrusage", ctx);
#endif
  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  for (int i = 0; i < 100; i++) {
    ASSERT_MSG_CTX(numc_array_transpose(arr, axes) == 0, "transpose", ctx);
    ASSERT_MSG_CTX(numc_array_contiguous(arr) == 0, "repack", ctx);
    numc_ctx_restore(ctx, cp);
  }
  ASSERT_MSG_CTX(reuse_space(ctx), "create", ctx);

#ifdef __linux__
  ASSERT_MSG_CTX(getrusage(RUSAGE_SELF, &after) == 0, "getrusage", ctx);
#ifndef TEST_ASAN /* it holds on to freed memory */
  ASSERT_MSG_CTX(after.ru_maxrss - before.ru_maxrss < 100 * 1024,
                 "old buffers were not freed", ctx);
#endif
#endif

  /* An even number of swaps gives the first layout back. */
  const int32_t *data = numc_array_data(arr);
  for (int32_t i = 0; i < 2 * 1024 * 1024; i++)
    ASSERT_MSG_CTX(data[i] == i, "repacked array changed", ctx);
  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== test_checkpoint ===\n");

  RUN_TEST(test_restore_frees_later_arrays);
  RUN_TEST(test_contiguous_survives);
  RUN_TEST(test_reshape_transposed_survives);
  RUN_TEST(test_reshape_slice_survives);
  RUN_TEST(test_reshape_rank_4_to_9_survives);
  RUN_TEST(test_reshape_rank_9_to_12_survives);
  RUN_TEST(test_concat_arguments_survive);
  RUN_TEST(test_stack_arguments_survive);
  RUN_TEST(test_nested_checkpoints);
  RUN_TEST(test_same_checkpoint_restored_often);
  RUN_TEST(test_view_of_repacked_data_survives);
  RUN_TEST(test_view_before_the_repack_position_survives);
  RUN_TEST(test_restore_across_blocks);
  RUN_TEST(test_empty_checkpoint_frees_everything);
  RUN_TEST(test_repack_loop_keeps_memory_bounded);

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails > 0;
}
