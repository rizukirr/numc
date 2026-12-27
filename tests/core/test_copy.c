#include "../helpers.h"

static int test_array_copy(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *arr = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  int32_t src[] = {1, 2, 3, 4};
  numc_array_write(arr, src);

  NumcArray *copy = numc_array_copy(arr);
  ASSERT_MSG(copy != nullptr, "copy should not be NULL");
  ASSERT_MSG(numc_array_size(copy) == 4, "copy size should match");
  ASSERT_MSG(numc_array_dtype(copy) == NUMC_DTYPE_INT32,
             "copy dtype should match");

  int32_t *copy_data = (int32_t *)numc_array_data(copy);
  int32_t *orig_data = (int32_t *)numc_array_data(arr);
  for (size_t i = 0; i < 4; i++) {
    ASSERT_MSG(copy_data[i] == orig_data[i], "copy data should match original");
  }

  // Verify it's a deep copy — modifying copy shouldn't affect original
  copy_data[0] = 999;
  ASSERT_MSG(orig_data[0] == 1, "modifying copy should not affect original");

  numc_ctx_free(ctx);
  return 0;
}

static int test_array_copy_null(void) {
  NumcArray *copy = numc_array_copy(nullptr);
  ASSERT_MSG(copy == nullptr, "copy of NULL should return NULL");
  return 0;
}

/* The copy of `view` against the element at each coordinate of `view`. */
static int check(NumcArray *view) {
  size_t dim = numc_array_ndim(view), es = numc_array_elem_size(view);
  size_t shape[8], strides[8], copy_shape[8];
  numc_array_shape(view, shape);
  numc_array_strides(view, strides);

  NumcArray *copy = numc_array_copy(view);
  ASSERT_MSG(copy != nullptr, "copy");
  ASSERT_MSG(numc_array_is_contiguous(copy), "copy is not contiguous");
  ASSERT_MSG(numc_array_ndim(copy) == dim, "rank");
  numc_array_shape(copy, copy_shape);
  ASSERT_MSG(memcmp(copy_shape, shape, dim * sizeof(size_t)) == 0, "shape");

  const char *src = numc_array_data(view), *got = numc_array_data(copy);
  for (size_t i = 0; i < numc_array_size(view); i++) {
    size_t offset = 0, rest = i;
    for (size_t d = dim; d-- > 0; rest /= shape[d])
      offset += rest % shape[d] * strides[d];
    ASSERT_MSG(memcmp(got + i * es, src + offset, es) == 0, "element mismatch");
  }
  return 0;
}

#include "view_cases.h"

int main(void) {
  int passes = 0, fails = 0;
  printf("=== core/test_copy ===\n\n");

  printf("Copy:\n");
  RUN_TEST(test_array_copy);
  RUN_TEST(test_array_copy_null);
  RUN_TEST(test_views_permutations);
  RUN_TEST(test_views_2d_around_tile);
  RUN_TEST(test_views_steps);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
