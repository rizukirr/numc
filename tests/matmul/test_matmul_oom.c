/*
 * numc_matmul() and numc_dot() when a packing buffer cannot be allocated.
 *
 * The aligned_alloc defined here replaces the C library one, which is what
 * numc_malloc() calls, so the test can refuse allocations.
 */

#include "../helpers.h"
#include <stdlib.h>

#define N 200

static bool refuse_alloc = false;
static int refused = 0;

void *aligned_alloc(size_t alignment, size_t size) {
  if (refuse_alloc) {
    refused++;
    return nullptr;
  }
  if (alignment < sizeof(void *))
    alignment = sizeof(void *);
  void *p = nullptr;
  return posix_memalign(&p, alignment, size) ? nullptr : p;
}

/* A product of N x N ones holds N everywhere. 7 marks an untouched out. */
#define STAMP_VALUES(TE, CT)      \
  static const CT one_##TE = 1;   \
  static const CT seven_##TE = 7; \
  static const CT product_##TE = (CT)N;
GENERATE_NUMC_TYPES(STAMP_VALUES)
#undef STAMP_VALUES

typedef struct {
  const char *name;
  const void *one, *seven, *product;
} DtypeValues;

#define V(TE, CT) [TE] = {#TE, &one_##TE, &seven_##TE, &product_##TE},
static const DtypeValues values[] = {GENERATE_NUMC_TYPES(V)};
#undef V

typedef int (*BinaryOp)(const NumcArray *, const NumcArray *, NumcArray *);

static bool all_equal(const NumcArray *arr, const void *value) {
  const char *data = numc_array_data(arr);
  size_t elem = numc_array_elem_size(arr);
  for (size_t i = 0; i < numc_array_size(arr); i++)
    if (memcmp(data + i * elem, value, elem) != 0)
      return false;
  return true;
}

static int check_dtype(const char *op_name, BinaryOp op, NumcDType dt,
                       NumcCtx *ctx) {
  const DtypeValues *v = &values[dt];
  size_t sh[] = {N, N};
  NumcArray *a = numc_array_create(ctx, sh, 2, dt, v->one);
  NumcArray *b = numc_array_create(ctx, sh, 2, dt, v->one);
  NumcArray *out = numc_array_create(ctx, sh, 2, dt, v->seven);
  ASSERT_MSG(a && b && out, "numc_array_create failed");

  numc_set_error(NUMC_ERR_NONE, "");
  refused = 0;
  refuse_alloc = true;
  int err = op(a, b, out);
  refuse_alloc = false;
  printf("    %s %s: %d refused\n", op_name, v->name, refused);

  if (refused) {
    ASSERT_MSG(err == NUMC_ERR_MALLOC, "expected NUMC_ERR_MALLOC");
    ASSERT_MSG(numc_get_error().code == NUMC_ERR_MALLOC, "error not set");
    ASSERT_MSG(all_equal(out, v->seven), "out was written");
  } else {
    ASSERT_MSG(err == 0, "expected success without an allocation");
  }

  ASSERT_MSG(op(a, b, out) == 0, "failed after allocation works again");
  ASSERT_MSG(all_equal(out, v->product), "wrong values");
  return 0;
}

static int check_all_dtypes(const char *op_name, BinaryOp op) {
  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG(ctx, "numc_ctx_create failed");

  int fails = 0;
  printf("\n");
  for (NumcDType dt = NUMC_DTYPE_INT8; dt <= NUMC_DTYPE_FLOAT64; dt++)
    fails += check_dtype(op_name, op, dt, ctx);

  numc_ctx_free(ctx);
  return fails;
}

static int test_replacement_is_in_use(void) {
  refused = 0;
  refuse_alloc = true;
  NumcCtx *ctx = numc_ctx_create();
  refuse_alloc = false;
  numc_ctx_free(ctx);
  ASSERT_MSG(!ctx && refused, "aligned_alloc is not replaced");
  return 0;
}

static int test_matmul_oom(void) {
  return check_all_dtypes("matmul", numc_matmul);
}

static int test_dot_oom(void) {
  return check_all_dtypes("dot", numc_dot);
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== test_matmul_oom ===\n");

  RUN_TEST(test_replacement_is_in_use);
  if (fails)
    return 1;
  RUN_TEST(test_matmul_oom);
  RUN_TEST(test_dot_oom);

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails > 0;
}
