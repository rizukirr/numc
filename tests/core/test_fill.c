#include "../helpers.h"
#include "arena.h"

static int test_array_fill(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {6};
  int32_t val = 42;
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, &val);
  ASSERT_MSG(arr != nullptr, "fill should not return NULL");

  int32_t *data = (int32_t *)numc_array_data(arr);
  for (size_t i = 0; i < 6; i++) {
    ASSERT_MSG(data[i] == 42, "all elements should be 42");
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_fill_float(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3, 3};
  float val = 3.14f;
  NumcArray *arr = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, &val);

  float *data = (float *)numc_array_data(arr);
  for (size_t i = 0; i < 9; i++) {
    ASSERT_MSG(data[i] == 3.14f, "all elements should be 3.14");
  }

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_fill_scalar(void) {
  NumcCtx *ctx = numc_ctx_create();
  double val = 2.5;
  NumcArray *arr = numc_array_create(ctx, nullptr, 0, NUMC_DTYPE_FLOAT64, &val);
  ASSERT_MSG(arr != nullptr, "0D create should not return NULL");
  ASSERT_MSG(*(double *)numc_array_data(arr) == 2.5, "0D should hold default");
  numc_ctx_free(ctx);
  return 0;
}

/* AddressSanitizer poisons what follows an allocation and reports a write
 * there. Without it, the bytes after the data are filled with a canary first.
 */
static int check_fill(NumcCtx *ctx, const size_t *shape, size_t dim,
                      NumcDType dtype, size_t n) {
  const unsigned char value[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  size_t es = numc_dtype_size(dtype);
  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);

#ifndef ARENA_ASAN
  size_t guarded = n * es + 64;
  unsigned char canary = 0xAA;
  NumcArray *under =
      numc_array_create(ctx, &guarded, 1, NUMC_DTYPE_UINT8, &canary);
  ASSERT_MSG(under != nullptr, "canary create");
  const void *under_data = numc_array_data(under);
  numc_ctx_restore(ctx, cp);
#endif

  NumcArray *arr = numc_array_create(ctx, shape, dim, dtype, value);
  ASSERT_MSG(arr != nullptr, "create");
  const unsigned char *data = numc_array_data(arr);
  for (size_t i = 0; i < n; i++)
    ASSERT_MSG(memcmp(data + i * es, value, es) == 0, "element mismatch");

#ifndef ARENA_ASAN
  ASSERT_MSG(data == under_data, "data is not on top of the canary");
  for (size_t i = n * es; i < guarded; i++)
    ASSERT_MSG(data[i] == 0xAA, "wrote past the end");
#endif

  numc_ctx_restore(ctx, cp);
  return 0;
}

static int test_array_fill_every_size(void) {
  NumcCtx *ctx = numc_ctx_create();
  /* Creates the first block, which every size below fits in. */
  size_t one = 1;
  ASSERT_MSG_CTX(numc_array_create(ctx, &one, 1, NUMC_DTYPE_UINT8, nullptr),
                 "create", ctx);

  const NumcDType dtypes[] = {NUMC_DTYPE_UINT8, NUMC_DTYPE_UINT16,
                              NUMC_DTYPE_UINT32, NUMC_DTYPE_UINT64};
  for (size_t t = 0; t < 4; t++) {
    ASSERT_MSG_CTX(check_fill(ctx, nullptr, 0, dtypes[t], 1) == 0, "0D", ctx);
    for (size_t n = 1; n <= 130; n++)
      ASSERT_MSG_CTX(check_fill(ctx, &n, 1, dtypes[t], n) == 0, "1D", ctx);
    size_t large = 100003;
    ASSERT_MSG_CTX(check_fill(ctx, &large, 1, dtypes[t], large) == 0, "large",
                   ctx);
  }

  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_fill ===\n\n");

  printf("Fill:\n");
  RUN_TEST(test_array_fill);
  RUN_TEST(test_array_fill_float);
  RUN_TEST(test_array_fill_scalar);
  RUN_TEST(test_array_fill_every_size);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
