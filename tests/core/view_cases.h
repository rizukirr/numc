/* View cases shared by test_copy and test_contiguous. The including file
 * includes helpers.h and defines `static int check(NumcArray *view)` first. */
#pragma once

/* A contiguous array whose bytes vary, so a misplaced element shows. */
static NumcArray *patterned(NumcCtx *ctx, const size_t *shape, size_t dim,
                            NumcDType dtype) {
  NumcArray *a = numc_array_create(ctx, shape, dim, dtype, nullptr);
  unsigned char *p = numc_array_data(a);
  for (size_t i = 0; i < numc_array_capacity(a); i++)
    p[i] = (unsigned char)((uint32_t)i * 2654435761u >> 13);
  return a;
}

/* Every permutation of `shape`, chosen one axis at a time. */
static int check_permutations(NumcCtx *ctx, const size_t *shape, size_t dim,
                              NumcDType dtype, size_t *axes, size_t depth) {
  if (depth == dim) {
    NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
    NumcArray *a = patterned(ctx, shape, dim, dtype);
    ASSERT_MSG(numc_array_transpose(a, axes) == 0, "transpose");
    ASSERT_MSG(check(a) == 0, "permutation");
    numc_ctx_restore(ctx, cp);
    return 0;
  }
  for (size_t ax = 0; ax < dim; ax++) {
    size_t d = 0;
    while (d < depth && axes[d] != ax)
      d++;
    if (d < depth)
      continue;
    axes[depth] = ax;
    if (check_permutations(ctx, shape, dim, dtype, axes, depth + 1))
      return 1;
  }
  return 0;
}

static const NumcDType dtypes[] = {NUMC_DTYPE_UINT8, NUMC_DTYPE_UINT16,
                                   NUMC_DTYPE_UINT32, NUMC_DTYPE_UINT64};

static int test_views_permutations(void) {
  NumcCtx *ctx = numc_ctx_create();
  const struct {
    size_t dim, shape[5];
  } cases[] = {{3, {5, 17, 19}},
               {4, {3, 5, 18, 17}},
               {3, {19, 1, 18}},
               {5, {1, 33, 1, 34, 1}}};
  for (size_t t = 0; t < 4; t++) {
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      size_t axes[5];
      ASSERT_MSG_CTX(check_permutations(ctx, cases[i].shape, cases[i].dim,
                                        dtypes[t], axes, 0) == 0,
                     "permutations", ctx);
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_views_2d_around_tile(void) {
  NumcCtx *ctx = numc_ctx_create();
  const size_t sides[] = {1, 2, 15, 16, 17, 31, 33, 50};
  const size_t axes[] = {1, 0};
  for (size_t t = 0; t < 4; t++) {
    for (size_t i = 0; i < 8; i++) {
      for (size_t j = 0; j < 8; j++) {
        NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
        size_t shape[] = {sides[i], sides[j]};
        NumcArray *a = patterned(ctx, shape, 2, dtypes[t]);
        ASSERT_MSG_CTX(numc_array_transpose(a, axes) == 0, "transpose", ctx);
        ASSERT_MSG_CTX(check(a) == 0, "2D", ctx);
        numc_ctx_restore(ctx, cp);
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_views_steps(void) {
  NumcCtx *ctx = numc_ctx_create();
  const size_t axes[] = {2, 0, 1};
  for (size_t t = 0; t < 4; t++) {
    size_t shape[] = {70, 90, 5};
    NumcArray *a = patterned(ctx, shape, 3, dtypes[t]);
    ASSERT_MSG_CTX(check(NUMC_SLICE(a, .axis = 1, .step = 3)) == 0, "step",
                   ctx);
    ASSERT_MSG_CTX(check(NUMC_SLICE(a, .axis = 2, .start = 1, .stop = 4)) == 0,
                   "narrow", ctx);

    /* {5, 70, 90} with a step on every axis. */
    ASSERT_MSG_CTX(numc_array_transpose(a, axes) == 0, "transpose", ctx);
    NumcArray *v = NUMC_SLICE(a, .axis = 0, .step = 2);
    v = NUMC_SLICE(v, .axis = 1, .start = 3, .step = 2);
    v = NUMC_SLICE(v, .axis = 2, .start = 1, .step = 3);
    ASSERT_MSG_CTX(check(v) == 0, "transposed with steps", ctx);

    /* One dimension of size 1, then all of them. */
    NumcArray *one = NUMC_SLICE(v, .axis = 1, .start = 4, .stop = 5);
    ASSERT_MSG_CTX(check(one) == 0, "size 1 dimension", ctx);
    one = NUMC_SLICE(one, .axis = 0, .start = 1, .stop = 2);
    one = NUMC_SLICE(one, .axis = 2, .start = 7, .stop = 8);
    ASSERT_MSG_CTX(check(one) == 0, "single element", ctx);
  }
  numc_ctx_free(ctx);
  return 0;
}
