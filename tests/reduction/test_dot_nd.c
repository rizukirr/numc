#include <numc/numc.h>
#include <stdio.h>
#include <assert.h>
#include <math.h>
#include <string.h>

#include "../helpers.h"

/* -- Checks against an index-by-index reference ----------------------- */

/* The cases below must fail in Release too, so they do not use assert. */

#define MAX_RANK 12

/* How an array lays out its elements */
typedef enum {
  PACKED,
  REVERSED, /* transposed with all axes in reverse order */
  SWAPPED,  /* transposed with axes `axis` and `axis + 1` exchanged */
  STEPPED,  /* every other element of `axis` */
  SLICED,   /* `axis` cut out of a longer one */
} Kind;

typedef struct {
  Kind kind;
  size_t axis;
} Layout;

/* Layout number i of an array of rank dim. There are 3 * dim + 1 of them. */
static Layout layout_at(size_t i, size_t dim) {
  if (i == 0)
    return (Layout){PACKED, 0};
  if (i == 1)
    return (Layout){REVERSED, 0};
  i -= 2;
  if (i < dim)
    return (Layout){STEPPED, i};
  i -= dim;
  if (i < dim)
    return (Layout){SLICED, i};
  return (Layout){SWAPPED, i - dim};
}

static size_t layout_count(size_t dim) {
  return 3 * dim + 1;
}

typedef struct {
  NumcArray *arr;   /* the array passed to numc_dot */
  char *base;       /* the memory it is a view of */
  size_t base_size; /* in elements */
  size_t elem_size;
  size_t dim;
  size_t shape[MAX_RANK], strides[MAX_RANK]; /* strides in elements */
} View;

static int64_t load(const void *p, NumcDType dt) {
  switch (dt) {
  case NUMC_DTYPE_INT8:
    return *(const int8_t *)p;
  case NUMC_DTYPE_INT16:
    return *(const int16_t *)p;
  case NUMC_DTYPE_INT32:
    return *(const int32_t *)p;
  case NUMC_DTYPE_INT64:
    return *(const int64_t *)p;
  case NUMC_DTYPE_UINT8:
    return *(const uint8_t *)p;
  case NUMC_DTYPE_UINT16:
    return *(const uint16_t *)p;
  case NUMC_DTYPE_UINT32:
    return *(const uint32_t *)p;
  case NUMC_DTYPE_UINT64:
    return (int64_t)*(const uint64_t *)p;
  case NUMC_DTYPE_FLOAT32:
    return (int64_t)*(const float *)p;
  case NUMC_DTYPE_FLOAT64:
    return (int64_t)*(const double *)p;
  }
  return 0;
}

static void store(void *p, NumcDType dt, int64_t v) {
  switch (dt) {
  case NUMC_DTYPE_INT8:
    *(int8_t *)p = (int8_t)v;
    break;
  case NUMC_DTYPE_INT16:
    *(int16_t *)p = (int16_t)v;
    break;
  case NUMC_DTYPE_INT32:
    *(int32_t *)p = (int32_t)v;
    break;
  case NUMC_DTYPE_INT64:
    *(int64_t *)p = v;
    break;
  case NUMC_DTYPE_UINT8:
    *(uint8_t *)p = (uint8_t)v;
    break;
  case NUMC_DTYPE_UINT16:
    *(uint16_t *)p = (uint16_t)v;
    break;
  case NUMC_DTYPE_UINT32:
    *(uint32_t *)p = (uint32_t)v;
    break;
  case NUMC_DTYPE_UINT64:
    *(uint64_t *)p = (uint64_t)v;
    break;
  case NUMC_DTYPE_FLOAT32:
    *(float *)p = (float)v;
    break;
  case NUMC_DTYPE_FLOAT64:
    *(double *)p = (double)v;
    break;
  }
}

#define SENTINEL 99

/* Makes an array of the given shape and layout. The memory behind it is filled
 * with small integers, or with SENTINEL if it is an output. */
static int make_view(View *v, NumcCtx *ctx, const size_t *shape, size_t dim,
                     NumcDType dt, Layout l, int is_out) {
  size_t made[MAX_RANK], axes[MAX_RANK];
  for (size_t i = 0; i < dim; i++) {
    made[i] = shape[i];
    axes[i] = (l.kind == REVERSED) ? dim - 1 - i : i;
  }
  if (l.kind == SWAPPED && l.axis + 1 < dim) {
    axes[l.axis] = l.axis + 1;
    axes[l.axis + 1] = l.axis;
  }
  if (l.kind == REVERSED || l.kind == SWAPPED) {
    for (size_t i = 0; i < dim; i++)
      made[i] = shape[axes[i]];
  }
  if (l.kind == STEPPED)
    made[l.axis] = 2 * shape[l.axis];
  if (l.kind == SLICED)
    made[l.axis] = shape[l.axis] + 2;

  NumcArray *arr = numc_array_create(ctx, made, dim, dt, nullptr);
  if (!arr)
    return 1;
  v->base = numc_array_data(arr);
  v->base_size = numc_array_size(arr);
  v->elem_size = numc_array_elem_size(arr);
  for (size_t i = 0; i < v->base_size; i++) {
    int64_t val = is_out ? SENTINEL : (int64_t)((i * 5 + i / 7) % 7) + 1;
    store(v->base + i * v->elem_size, dt, val);
  }

  if ((l.kind == REVERSED || l.kind == SWAPPED) &&
      numc_array_transpose(arr, axes))
    return 1;
  if (l.kind == STEPPED)
    arr = NUMC_SLICE(arr, .axis = l.axis, .start = 1, .stop = made[l.axis],
                     .step = 2);
  if (l.kind == SLICED)
    arr = NUMC_SLICE(arr, .axis = l.axis, .start = 1, .stop = shape[l.axis] + 1,
                     .step = 1);
  if (!arr)
    return 1;

  v->arr = arr;
  v->dim = dim;
  numc_array_shape(arr, v->shape);
  numc_array_strides(arr, v->strides);
  for (size_t i = 0; i < dim; i++) {
    if (v->shape[i] != shape[i])
      return 1;
    v->strides[i] /= v->elem_size;
  }
  return 0;
}

/* Position in base of the element at idx */
static size_t position(const View *v, const size_t *idx) {
  size_t pos =
      (size_t)((char *)numc_array_data(v->arr) - v->base) / v->elem_size;
  for (size_t i = 0; i < v->dim; i++)
    pos += idx[i] * v->strides[i];
  return pos;
}

/* Steps idx to the next element in row-major order. False after the last. */
static int next_index(size_t *idx, const size_t *shape, size_t dim) {
  for (size_t i = dim; i-- > 0;) {
    if (++idx[i] < shape[i])
      return 1;
    idx[i] = 0;
  }
  return 0;
}

static void describe(const char *name, const size_t *shape, size_t dim,
                     Layout l) {
  fprintf(stderr, "  %s: shape", name);
  for (size_t i = 0; i < dim; i++)
    fprintf(stderr, " %zu", shape[i]);
  fprintf(stderr, ", layout %d axis %zu\n", (int)l.kind, l.axis);
}

/* Runs numc_dot on a case and compares all of the memory behind out. */
static int check(NumcCtx *ctx, NumcDType dt, const size_t *sa, size_t na,
                 Layout la, const size_t *sb, size_t nb, Layout lb, Layout lo) {
  size_t so[MAX_RANK], no = 0;
  for (size_t i = 0; i + 1 < na; i++)
    so[no++] = sa[i];
  for (size_t i = 0; i + 2 < nb; i++)
    so[no++] = sb[i];
  if (nb > 1)
    so[no++] = sb[nb - 1];

  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  View a, b, o;
  if (make_view(&a, ctx, sa, na, dt, la, 0) ||
      make_view(&b, ctx, sb, nb, dt, lb, 0) ||
      make_view(&o, ctx, so, no, dt, lo, 1) || numc_dot(a.arr, b.arr, o.arr)) {
    fprintf(stderr, "FAIL: setup or numc_dot, dtype %d\n", (int)dt);
    goto fail;
  }

  /* What the memory behind out should hold */
  static int64_t want[1 << 16];
  if (o.base_size > sizeof(want) / sizeof(want[0]))
    goto fail;
  for (size_t i = 0; i < o.base_size; i++)
    want[i] = SENTINEL;

  size_t io[MAX_RANK] = {0};
  do {
    size_t ia[MAX_RANK] = {0}, ib[MAX_RANK] = {0}, d = 0;
    for (size_t i = 0; i + 1 < na; i++)
      ia[i] = io[d++];
    for (size_t i = 0; i + 2 < nb; i++)
      ib[i] = io[d++];
    if (nb > 1)
      ib[nb - 1] = io[d];

    size_t k_axis = (nb > 1) ? nb - 2 : 0;
    uint64_t acc = 0;
    for (size_t k = 0; k < sa[na - 1]; k++) {
      ia[na - 1] = k;
      ib[k_axis] = k;
      acc += (uint64_t)load(a.base + position(&a, ia) * a.elem_size, dt) *
             (uint64_t)load(b.base + position(&b, ib) * b.elem_size, dt);
    }
    /* Narrow to dt the same way the result is narrowed */
    uint64_t narrow;
    store(&narrow, dt, (int64_t)acc);
    want[position(&o, io)] = load(&narrow, dt);
  } while (next_index(io, so, no));

  for (size_t i = 0; i < o.base_size; i++) {
    int64_t got = load(o.base + i * o.elem_size, dt);
    if (got != want[i]) {
      fprintf(stderr, "FAIL: dtype %d, element %zu is %lld, want %lld\n",
              (int)dt, i, (long long)got, (long long)want[i]);
      goto fail;
    }
  }
  numc_ctx_restore(ctx, cp);
  return 0;

fail:
  describe("a", sa, na, la);
  describe("b", sb, nb, lb);
  describe("out", so, no, lo);
  numc_ctx_restore(ctx, cp);
  return 1;
}

/* Every layout of each array alone, of a and b each against every layout of
 * out, and of all three at once. */
static int check_layouts(NumcCtx *ctx, NumcDType dt, const size_t *sa,
                         size_t na, const size_t *sb, size_t nb) {
  size_t no = na - 1 + (nb > 1 ? nb - 1 : 0);
  size_t ca = layout_count(na), cb = layout_count(nb), co = layout_count(no);
  Layout packed = {PACKED, 0};

  for (size_t o = 0; o < co; o++) {
    Layout lo = layout_at(o, no);
    for (size_t i = 0; i < ca; i++) {
      if (check(ctx, dt, sa, na, layout_at(i, na), sb, nb, packed, lo))
        return 1;
    }
    for (size_t i = 1; i < cb; i++) {
      if (check(ctx, dt, sa, na, packed, sb, nb, layout_at(i, nb), lo))
        return 1;
    }
  }
  for (size_t i = 1; i < ca || i < cb || i < co; i++) {
    if (check(ctx, dt, sa, na, layout_at(i % ca, na), sb, nb,
              layout_at(i % cb, nb), layout_at(i % co, no)))
      return 1;
  }
  return 0;
}

static int test_all_ranks(void) {
  /* The last sa[] entry and the second-to-last sb[] entry are K */
  const size_t sa[4][4] = {{3}, {2, 3}, {4, 2, 3}, {2, 4, 2, 3}};
  const size_t sb[4][4] = {{3}, {3, 4}, {2, 3, 4}, {4, 2, 3, 2}};

  NumcCtx *ctx = numc_ctx_create();
  for (size_t na = 1; na <= 4; na++) {
    for (size_t nb = 1; nb <= 4; nb++) {
      if (na == 1 && nb == 1)
        continue;
      ASSERT_MSG_CTX(!check_layouts(ctx, NUMC_DTYPE_FLOAT32, sa[na - 1], na,
                                    sb[nb - 1], nb),
                     "rank pair", ctx);
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_length_one_axes(void) {
  const size_t sa[3][3] = {{1, 3, 4}, {3, 1, 4}, {3, 2, 1}};
  const size_t sb[3][3] = {{1, 4, 3}, {3, 1, 3}, {3, 4, 1}};
  const size_t a2[2] = {2, 4}, a2k1[2] = {2, 1};
  const size_t b2[2] = {4, 3}, b2k1[2] = {1, 3};

  NumcCtx *ctx = numc_ctx_create();
  for (size_t i = 0; i < 3; i++) {
    const size_t *b = (sa[i][2] == 1) ? b2k1 : b2;
    ASSERT_MSG_CTX(!check_layouts(ctx, NUMC_DTYPE_FLOAT32, sa[i], 3, b, 2),
                   "rank 3 a with an axis of length 1", ctx);
    const size_t *a = (sb[i][1] == 1) ? a2k1 : a2;
    ASSERT_MSG_CTX(!check_layouts(ctx, NUMC_DTYPE_FLOAT32, a, 2, sb[i], 3),
                   "rank 3 b with an axis of length 1", ctx);
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_high_rank(void) {
  const size_t deep[10] = {2, 1, 2, 1, 2, 2, 1, 2, 2, 3};
  const size_t deep_b[10] = {2, 1, 2, 1, 2, 2, 1, 2, 3, 2};
  const size_t flat_a[2] = {2, 3}, flat_b[2] = {3, 2};

  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG_CTX(!check_layouts(ctx, NUMC_DTYPE_FLOAT32, deep, 10, flat_b, 2),
                 "rank 10 a", ctx);
  ASSERT_MSG_CTX(!check_layouts(ctx, NUMC_DTYPE_FLOAT32, flat_a, 2, deep_b, 10),
                 "rank 10 b", ctx);
  numc_ctx_free(ctx);
  return 0;
}

/* Every dtype, at sizes past the vector width of the kernels */
static int test_all_dtypes(void) {
  const size_t a2[2] = {7, 35}, a3[3] = {2, 4, 35}, a_one[3] = {8, 1, 35};
  const size_t b1[1] = {35}, b2[2] = {35, 37}, b3[3] = {3, 35, 37};

  NumcCtx *ctx = numc_ctx_create();
  for (int d = 0; d < 10; d++) {
    const NumcDType dt = (NumcDType)d;
    for (size_t i = 0; i < 7; i++) {
      Layout l = layout_at(i, 2);
      Layout p = {PACKED, 0};
      ASSERT_MSG_CTX(!check(ctx, dt, a2, 2, l, b2, 2, p, p), "2-D a", ctx);
      ASSERT_MSG_CTX(!check(ctx, dt, a2, 2, p, b2, 2, l, p), "2-D b", ctx);
      ASSERT_MSG_CTX(!check(ctx, dt, a2, 2, p, b2, 2, p, l), "2-D out", ctx);
      ASSERT_MSG_CTX(!check(ctx, dt, a3, 3, l, b2, 2, p, l), "3-D a", ctx);
      ASSERT_MSG_CTX(!check(ctx, dt, a_one, 3, l, b2, 2, p, p), "(M, 1, K)",
                     ctx);
      ASSERT_MSG_CTX(!check(ctx, dt, a3, 3, p, b1, 1, p, l), "1-D b", ctx);
      ASSERT_MSG_CTX(!check(ctx, dt, a2, 2, p, b3, 3, l, l), "3-D b", ctx);
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

int main() {
  NumcCtx *ctx = numc_ctx_create();
  assert(ctx != nullptr);

  /* 1. Scalar (0D) . ND */
  {
    float val = 2.0f;
    float data[] = {1, 2, 3, 4};
    NumcArray *a =
        numc_array_create(ctx, (size_t[]){0}, 0, NUMC_DTYPE_FLOAT32, &val);
    NumcArray *b =
        numc_array_create(ctx, (size_t[]){4}, 1, NUMC_DTYPE_FLOAT32, nullptr);
    numc_array_write(b, data);
    NumcArray *out =
        numc_array_create(ctx, (size_t[]){4}, 1, NUMC_DTYPE_FLOAT32, nullptr);

    int err = numc_dot(a, b, out);
    assert(err == 0);
    float *res = (float *)numc_array_data(out);
    for (int i = 0; i < 4; i++)
      assert(res[i] == data[i] * 2.0f);
    printf("0D-1D dot passed\n");
  }

  /* 2. 1D-1D Inner Product */
  {
    float d1[] = {1, 2, 3};
    float d2[] = {4, 5, 6};
    NumcArray *a =
        numc_array_create(ctx, (size_t[]){3}, 1, NUMC_DTYPE_FLOAT32, nullptr);
    NumcArray *b =
        numc_array_create(ctx, (size_t[]){3}, 1, NUMC_DTYPE_FLOAT32, nullptr);
    numc_array_write(a, d1);
    numc_array_write(b, d2);
    NumcArray *out =
        numc_array_create(ctx, (size_t[]){1}, 1, NUMC_DTYPE_FLOAT32, nullptr);

    int err = numc_dot(a, b, out);
    assert(err == 0);
    float res = *(float *)numc_array_data(out);
    assert(res == (1 * 4 + 2 * 5 + 3 * 6));
    printf("1D-1D dot passed\n");
  }

  /* 3. 2D-2D Matrix Multiply */
  {
    /* A (2, 3) @ B (3, 2) -> (2, 2) */
    float d1[] = {1, 2, 3, 4, 5, 6};
    float d2[] = {7, 8, 9, 10, 11, 12};
    NumcArray *a = numc_array_create(ctx, (size_t[]){2, 3}, 2,
                                     NUMC_DTYPE_FLOAT32, nullptr);
    NumcArray *b = numc_array_create(ctx, (size_t[]){3, 2}, 2,
                                     NUMC_DTYPE_FLOAT32, nullptr);
    numc_array_write(a, d1);
    numc_array_write(b, d2);
    NumcArray *out = numc_array_create(ctx, (size_t[]){2, 2}, 2,
                                       NUMC_DTYPE_FLOAT32, nullptr);

    int err = numc_dot(a, b, out);
    assert(err == 0);
    float *res = (float *)numc_array_data(out);
    /* [1*7+2*9+3*11, 1*8+2*10+3*12] -> [7+18+33, 8+20+36] -> [58, 64]
       [4*7+5*9+6*11, 4*8+5*10+6*12] -> [28+45+66, 32+50+72] -> [139, 154] */
    assert(res[0] == 58);
    assert(res[1] == 64);
    assert(res[2] == 139);
    assert(res[3] == 154);
    printf("2D-2D dot passed\n");
  }

  /* 4. ND-1D */
  {
    /* (2, 3) . (3) -> (2) */
    float d1[] = {1, 2, 3, 4, 5, 6};
    float d2[] = {1, 1, 1};
    NumcArray *a = numc_array_create(ctx, (size_t[]){2, 3}, 2,
                                     NUMC_DTYPE_FLOAT32, nullptr);
    NumcArray *b =
        numc_array_create(ctx, (size_t[]){3}, 1, NUMC_DTYPE_FLOAT32, nullptr);
    numc_array_write(a, d1);
    numc_array_write(b, d2);
    NumcArray *out =
        numc_array_create(ctx, (size_t[]){2}, 1, NUMC_DTYPE_FLOAT32, nullptr);

    int err = numc_dot(a, b, out);
    assert(err == 0);
    float *res = (float *)numc_array_data(out);
    assert(res[0] == 6);
    assert(res[1] == 15);
    printf("2D-1D dot passed\n");
  }

  /* 5. High-D Dot: (2, 3) . (4, 3, 5) -> (2, 4, 5) */
  {
    size_t s_a[] = {2, 3};
    size_t s_b[] = {4, 3, 5};
    size_t s_o[] = {2, 4, 5};
    NumcArray *a =
        numc_array_create(ctx, s_a, 2, NUMC_DTYPE_FLOAT32, &(float){1.0f});
    NumcArray *b =
        numc_array_create(ctx, s_b, 3, NUMC_DTYPE_FLOAT32, &(float){1.0f});
    NumcArray *out =
        numc_array_create(ctx, s_o, 3, NUMC_DTYPE_FLOAT32, nullptr);

    int err = numc_dot(a, b, out);
    assert(err == 0);
    float *res = (float *)numc_array_data(out);
    /* sum(1 * 1) over K=3 => each element should be 3.0 */
    for (size_t i = 0; i < 2 * 4 * 5; i++) {
      if (res[i] != 3.0f) {
        printf("Error at index %zu: expected 3.0, got %f\n", i, res[i]);
        assert(res[i] == 3.0f);
      }
    }
    printf("High-D dot passed\n");
  }

  numc_ctx_free(ctx);

  int passes = 0, fails = 0;
  RUN_TEST(test_all_ranks);
  RUN_TEST(test_length_one_axes);
  RUN_TEST(test_high_rank);
  RUN_TEST(test_all_dtypes);
  printf("%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
