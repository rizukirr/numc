#include "../helpers.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* --- numc_mean (full reduction to scalar) --- */

static int test_mean_1d_float32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {6};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_FLOAT32, nullptr);
  size_t sshape[] = {1};
  NumcArray *out =
      numc_array_create(ctx, sshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  int err = numc_mean(a, out);
  ASSERT_MSG(err == 0, "mean float32 should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 3.5f, "mean([1..6]) == 3.5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_1d_int32(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {5};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  size_t sshape[] = {1};
  NumcArray *out = numc_array_create(ctx, sshape, 1, NUMC_DTYPE_INT32, nullptr);

  int32_t da[] = {10, 20, 30, 40, 50};
  numc_array_write(a, da);

  int err = numc_mean(a, out);
  ASSERT_MSG(err == 0, "mean int32 should succeed");

  int32_t *r = (int32_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 30, "mean([10,20,30,40,50]) == 30");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_1d_int32_truncates(void) {
  /* 150 / 4 = 37.5 -> truncates to 37 */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  size_t sshape[] = {1};
  NumcArray *out = numc_array_create(ctx, sshape, 1, NUMC_DTYPE_INT32, nullptr);

  int32_t da[] = {10, 20, 50, 70};
  numc_array_write(a, da);

  int err = numc_mean(a, out);
  ASSERT_MSG(err == 0, "mean int32 truncating should succeed");

  int32_t *r = (int32_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 37, "mean([10,20,50,70]) == 37 (truncated)");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_2d_float64(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT64, nullptr);
  size_t sshape[] = {1};
  NumcArray *out =
      numc_array_create(ctx, sshape, 1, NUMC_DTYPE_FLOAT64, nullptr);

  double da[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  numc_array_write(a, da);

  int err = numc_mean(a, out);
  ASSERT_MSG(err == 0, "mean float64 2d should succeed");

  double *r = (double *)numc_array_data(out);
  ASSERT_MSG(r[0] == 3.5, "mean 2x3 == 3.5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_transposed(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  size_t sshape[] = {1};
  NumcArray *out =
      numc_array_create(ctx, sshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  size_t axes[] = {1, 0};
  ASSERT_MSG(numc_array_transpose(a, axes) == 0, "transpose should succeed");
  ASSERT_MSG(!numc_array_is_contiguous(a),
             "transposed should be non-contiguous");

  int err = numc_mean(a, out);
  ASSERT_MSG(err == 0, "mean transposed should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 3.5f, "mean of transposed == 3.5 (same elements)");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_null(void) {
  int err = numc_mean(nullptr, nullptr);
  ASSERT_MSG(err == NUMC_ERR_NULL, "mean(NULL) should return NUMC_ERR_NULL");
  return 0;
}

static int test_mean_type_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  size_t sshape[] = {1};
  NumcArray *out =
      numc_array_create(ctx, sshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  int err = numc_mean(a, out);
  ASSERT_MSG(err == NUMC_ERR_TYPE,
             "mean type mismatch should return NUMC_ERR_TYPE");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_out_not_scalar(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {4};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  NumcArray *out = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);

  int err = numc_mean(a, out);
  ASSERT_MSG(err == NUMC_ERR_SHAPE,
             "mean with non-scalar out should return NUMC_ERR_SHAPE");

  numc_ctx_free(ctx);
  return 0;
}

/* --- numc_mean_axis --- */

static int test_mean_axis0_2d_float32(void) {
  /* [[1, 2, 3], [4, 5, 6]] -> mean axis=0 -> [2.5, 3.5, 4.5] */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  size_t oshape[] = {3};
  NumcArray *out =
      numc_array_create(ctx, oshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == 0, "mean_axis(0) should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.5f, "mean_axis0[0] == 2.5");
  ASSERT_MSG(r[1] == 3.5f, "mean_axis0[1] == 3.5");
  ASSERT_MSG(r[2] == 4.5f, "mean_axis0[2] == 4.5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis1_2d_float32(void) {
  /* [[1, 2, 3], [4, 5, 6]] -> mean axis=1 -> [2, 5] */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  size_t oshape[] = {2};
  NumcArray *out =
      numc_array_create(ctx, oshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 1, 0, out);
  ASSERT_MSG(err == 0, "mean_axis(1) should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.0f, "mean_axis1[0] == 2");
  ASSERT_MSG(r[1] == 5.0f, "mean_axis1[1] == 5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_1d(void) {
  /* [10, 20, 30] -> mean axis=0 -> scalar 20 */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {3};
  NumcArray *a = numc_array_create(ctx, shape, 1, NUMC_DTYPE_INT32, nullptr);
  size_t sshape[] = {1};
  NumcArray *out = numc_array_create(ctx, sshape, 1, NUMC_DTYPE_INT32, nullptr);

  int32_t da[] = {10, 20, 30};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == 0, "mean_axis 1d should succeed");

  int32_t *r = (int32_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 20, "mean_axis0 of [10,20,30] == 20");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis0_3d(void) {
  /* shape (2,2,3), mean axis=0 -> (2,3)
   * [[[1,2,3],[4,5,6]],
   *  [[7,8,9],[10,11,12]]]
   * axis=0 -> [[4,5,6],[7,8,9]] */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 3, NUMC_DTYPE_FLOAT32, nullptr);
  size_t oshape[] = {2, 3};
  NumcArray *out =
      numc_array_create(ctx, oshape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == 0, "mean_axis(0) 3d should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 4.0f, "r[0] == (1+7)/2");
  ASSERT_MSG(r[1] == 5.0f, "r[1] == (2+8)/2");
  ASSERT_MSG(r[2] == 6.0f, "r[2] == (3+9)/2");
  ASSERT_MSG(r[3] == 7.0f, "r[3] == (4+10)/2");
  ASSERT_MSG(r[4] == 8.0f, "r[4] == (5+11)/2");
  ASSERT_MSG(r[5] == 9.0f, "r[5] == (6+12)/2");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis2_3d(void) {
  /* shape (2,2,3), mean axis=2 -> (2,2)
   * [[[1,2,3],[4,5,6]],
   *  [[7,8,9],[10,11,12]]]
   * axis=2 -> [[2,5],[8,11]] */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 3, NUMC_DTYPE_FLOAT32, nullptr);
  size_t oshape[] = {2, 2};
  NumcArray *out =
      numc_array_create(ctx, oshape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 2, 0, out);
  ASSERT_MSG(err == 0, "mean_axis(2) 3d should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.0f, "r[0] == (1+2+3)/3");
  ASSERT_MSG(r[1] == 5.0f, "r[1] == (4+5+6)/3");
  ASSERT_MSG(r[2] == 8.0f, "r[2] == (7+8+9)/3");
  ASSERT_MSG(r[3] == 11.0f, "r[3] == (10+11+12)/3");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_keepdim(void) {
  /* [[1, 2, 3], [4, 5, 6]] -> mean axis=0, keepdim=1 -> [[2.5, 3.5, 4.5]] (1x3)
   */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  size_t oshape[] = {1, 3};
  NumcArray *out =
      numc_array_create(ctx, oshape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 0, 1, out);
  ASSERT_MSG(err == 0, "mean_axis keepdim should succeed");

  ASSERT_MSG(numc_array_ndim(out) == 2, "keepdim output should be 2d");
  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.5f, "keepdim mean[0] == 2.5");
  ASSERT_MSG(r[1] == 3.5f, "keepdim mean[1] == 3.5");
  ASSERT_MSG(r[2] == 4.5f, "keepdim mean[2] == 4.5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_keepdim_axis1(void) {
  /* [[1, 2, 3], [4, 5, 6]] -> mean axis=1, keepdim=1 -> [[2], [5]] (2x1) */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  size_t oshape[] = {2, 1};
  NumcArray *out =
      numc_array_create(ctx, oshape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 1, 1, out);
  ASSERT_MSG(err == 0, "mean_axis(1) keepdim should succeed");

  ASSERT_MSG(numc_array_ndim(out) == 2, "keepdim output should be 2d");
  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.0f, "keepdim mean[0] == 2");
  ASSERT_MSG(r[1] == 5.0f, "keepdim mean[1] == 5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_transposed(void) {
  /* 2x3 transposed to 3x2, mean axis=0 -> [2, 5]
   * Original: [[1,2,3],[4,5,6]]
   * Transposed (3x2): [[1,4],[2,5],[3,6]]
   * mean axis=0: [(1+2+3)/3, (4+5+6)/3] = [2, 5] */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);

  float da[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  numc_array_write(a, da);

  size_t axes[] = {1, 0};
  ASSERT_MSG(numc_array_transpose(a, axes) == 0, "transpose should succeed");

  size_t oshape[] = {2};
  NumcArray *out =
      numc_array_create(ctx, oshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == 0, "mean_axis transposed should succeed");

  float *r = (float *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2.0f, "transposed mean_axis0[0] == 2");
  ASSERT_MSG(r[1] == 5.0f, "transposed mean_axis0[1] == 5");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_int32_truncates(void) {
  /* [[1, 2, 3], [4, 5, 6]] -> mean axis=0 -> [2, 3, 4] (truncated)
   * (1+4)/2=2, (2+5)/2=3, (3+6)/2=4 */
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  size_t oshape[] = {3};
  NumcArray *out = numc_array_create(ctx, oshape, 1, NUMC_DTYPE_INT32, nullptr);

  int32_t da[] = {1, 2, 3, 4, 5, 6};
  numc_array_write(a, da);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == 0, "mean_axis int32 should succeed");

  int32_t *r = (int32_t *)numc_array_data(out);
  ASSERT_MSG(r[0] == 2, "mean_axis0[0] == (1+4)/2 = 2 (truncated)");
  ASSERT_MSG(r[1] == 3, "mean_axis0[1] == (2+5)/2 = 3 (truncated)");
  ASSERT_MSG(r[2] == 4, "mean_axis0[2] == (3+6)/2 = 4 (truncated)");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_null(void) {
  int err = numc_mean_axis(nullptr, 0, 0, nullptr);
  ASSERT_MSG(err == NUMC_ERR_NULL,
             "mean_axis(NULL) should return NUMC_ERR_NULL");
  return 0;
}

static int test_mean_axis_type_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  size_t oshape[] = {3};
  NumcArray *out =
      numc_array_create(ctx, oshape, 1, NUMC_DTYPE_FLOAT32, nullptr);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == NUMC_ERR_TYPE, "mean_axis type mismatch should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_invalid(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  size_t oshape[] = {2};
  NumcArray *out = numc_array_create(ctx, oshape, 1, NUMC_DTYPE_INT32, nullptr);

  int err = numc_mean_axis(a, 5, 0, out);
  ASSERT_MSG(err == NUMC_ERR_SHAPE, "mean_axis with invalid axis should fail");

  err = numc_mean_axis(a, -1, 0, out);
  ASSERT_MSG(err == NUMC_ERR_SHAPE, "mean_axis with negative axis should fail");

  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_shape_mismatch(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {2, 3};
  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_INT32, nullptr);
  size_t oshape[] = {2};
  NumcArray *out = numc_array_create(ctx, oshape, 1, NUMC_DTYPE_INT32, nullptr);

  int err = numc_mean_axis(a, 0, 0, out);
  ASSERT_MSG(err == NUMC_ERR_SHAPE,
             "mean_axis with wrong output shape should fail");

  numc_ctx_free(ctx);
  return 0;
}

/* --- Integer means against an independent reference --- */

/* The signed types come first in NumcDType, each group in order of size. */
static const NumcDType INT_TYPES[] = {
    NUMC_DTYPE_INT8,  NUMC_DTYPE_INT16,  NUMC_DTYPE_INT32,  NUMC_DTYPE_INT64,
    NUMC_DTYPE_UINT8, NUMC_DTYPE_UINT16, NUMC_DTYPE_UINT32, NUMC_DTYPE_UINT64};
constexpr int INT_TYPE_COUNT = 8;

static bool is_signed(NumcDType t) {
  return t <= NUMC_DTYPE_INT64;
}

static size_t type_size(NumcDType t) {
  return (size_t)1 << (t % 4);
}

/* Values travel as 64 bits, sign-extended. The host is little-endian. */
static uint64_t load(const char *p, NumcDType t) {
  uint64_t v = 0;
  size_t bits = 8 * type_size(t);
  memcpy(&v, p, type_size(t));
  if (is_signed(t) && bits < 64 && (v >> (bits - 1)))
    v |= UINT64_MAX << bits;
  return v;
}

enum {
  ALL_MIN,
  ALL_MAX,
  BELOW_MAX,   /* the mean is just below the largest value */
  ABOVE_MIN,   /* the mean is just above the smallest value */
  MIXED_SIGNS, /* a negative mean that is not a whole number */
  MIN_AND_MAX,
  BY_POSITION,
  PATTERN_COUNT
};

/* For the large inputs: both limits and mixed values. */
static const int FEW_PATTERNS[] = {ALL_MIN, ALL_MAX, BY_POSITION};

static uint64_t value_at(NumcDType t, int pattern, size_t i) {
  uint64_t max = UINT64_MAX >> (64 - 8 * type_size(t) + is_signed(t));
  uint64_t min = is_signed(t) ? ~max : 0;
  uint64_t mix = (i + 1) * 0x9E3779B97F4A7C15ULL;
  switch (pattern) {
  case ALL_MIN:
    return min;
  case ALL_MAX:
    return max;
  case BELOW_MAX:
    return i == 0 ? max - 1 : max;
  case ABOVE_MIN:
    return i == 0 ? min + 1 : min;
  case MIXED_SIGNS:
    return i % 2 ? 2 : (uint64_t)-7;
  case MIN_AND_MAX:
    return i % 2 ? max : min;
  default:
    return mix ^ (mix >> 29);
  }
}

/* Mean of n elements `step` bytes apart, truncated toward zero. It adds the
 * quotient and the remainder of each element by n, so nothing overflows. */
static uint64_t ref_mean(const char *p, size_t step, size_t n, NumcDType t) {
  if (n == 0)
    return 0;
  if (!is_signed(t)) {
    uint64_t q = 0, r = 0;
    for (size_t i = 0; i < n; i++) {
      uint64_t v = load(p + i * step, t);
      q += v / n;
      r += v % n;
      if (r >= n) {
        q++;
        r -= n;
      }
    }
    return q;
  }
  int64_t q = 0, r = 0, d = (int64_t)n;
  for (size_t i = 0; i < n; i++) {
    int64_t v = (int64_t)load(p + i * step, t);
    q += v / d;
    r += v % d;
    q += r / d;
    r %= d;
  }
  if (q > 0 && r < 0)
    q--;
  else if (q < 0 && r > 0)
    q++;
  return (uint64_t)q;
}

static NumcArray *filled(NumcCtx *ctx, const size_t *shape, size_t dim,
                         NumcDType t, int pattern) {
  NumcArray *a = numc_array_create(ctx, shape, dim, t, nullptr);
  char *data = numc_array_data(a);
  for (size_t i = 0; i < numc_array_size(a); i++) {
    uint64_t v = value_at(t, pattern, i);
    memcpy(data + i * type_size(t), &v, type_size(t));
  }
  return a;
}

/* Run numc_mean (axis < 0) or numc_mean_axis into `out`, or into a new array
 * when `out` is null, and compare every element with ref_mean. */
static int check_mean(NumcCtx *ctx, NumcArray *a, int axis, int keepdim,
                      NumcArray *out) {
  NumcDType t = numc_array_dtype(a);
  size_t es = type_size(t), dim = numc_array_ndim(a);
  size_t shape[8], oshape[8], odim = 0;
  numc_array_shape(a, shape);

  /* The input is `outer` blocks of n rows of `inner` elements. */
  size_t outer = 1, n = 1, inner = 1;
  for (size_t i = 0; i < dim; i++) {
    if (axis < 0 || i == (size_t)axis) {
      n *= shape[i];
      if (axis >= 0 && keepdim)
        oshape[odim++] = 1;
    } else {
      if (i < (size_t)axis)
        outer *= shape[i];
      else
        inner *= shape[i];
      oshape[odim++] = shape[i];
    }
  }
  if (odim == 0)
    oshape[odim++] = 1;
  if (!out)
    out = numc_array_create(ctx, oshape, odim, t, nullptr);

  int err =
      axis < 0 ? numc_mean(a, out) : numc_mean_axis(a, axis, keepdim, out);
  ASSERT_MSG(err == 0, "integer mean should succeed");

  const char *in = numc_array_data(numc_array_copy(a));
  const char *got = numc_array_data(numc_array_copy(out));
  for (size_t o = 0; o < outer; o++) {
    for (size_t i = 0; i < inner; i++) {
      uint64_t want = ref_mean(in + (o * n * inner + i) * es, inner * es, n, t);
      if (load(got + (o * inner + i) * es, t) != want) {
        fprintf(stderr, "dtype %d, n %zu, axis %d, element %zu\n", t, n, axis,
                o * inner + i);
        ASSERT_MSG(false, "integer mean differs from the reference");
      }
    }
  }
  return 0;
}

#define CHECK(call)       \
  do {                    \
    if (call) {           \
      numc_ctx_free(ctx); \
      return 1;           \
    }                     \
  } while (0)

/* Every length up to past the plain loop and a few vector blocks, at an even
 * and an odd start. */
static int test_mean_int_lengths(void) {
  NumcCtx *ctx = numc_ctx_create();
  for (int k = 0; k < INT_TYPE_COUNT; k++) {
    for (int p = 0; p < PATTERN_COUNT; p++) {
      size_t len = 700;
      NumcArray *all = filled(ctx, &len, 1, INT_TYPES[k], p);
      for (size_t n = 1; n < len; n += n < 330 ? 1 : 61) {
        for (size_t start = 0; start <= (p == BY_POSITION); start++) {
          NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
          NumcArray *a = NUMC_SLICE(all, .axis = 0, .start = start,
                                    .stop = start + n, .step = 1);
          CHECK(check_mean(ctx, a, -1, 0, nullptr));
          numc_ctx_restore(ctx, cp);
        }
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

/* Long inputs. One thread passes every flush limit that fits in memory (256
 * rows of 64 bytes for 8 and 16-bit types, 32768 rows for 32-bit types). Four
 * threads split the same data. */
static int test_mean_int_flush_and_threads(void) {
  NumcCtx *ctx = numc_ctx_create();
#ifdef _OPENMP
  int saved = omp_get_max_threads();
#endif
  for (int k = 0; k < INT_TYPE_COUNT; k++) {
    /* 2.5 MB crosses the 32-bit limit, 640 KB still starts two threads. */
    size_t bytes = type_size(INT_TYPES[k]) == 4 ? 5 << 19 : 5 << 17;
    size_t len = bytes / type_size(INT_TYPES[k]) + 13;
    for (int p = 1; p < 3; p++) {
      for (int threads = 1; threads <= 4; threads += 3) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
        NumcArray *a = filled(ctx, &len, 1, INT_TYPES[k], FEW_PATTERNS[p]);
        CHECK(check_mean(ctx, a, -1, 0, nullptr));
        numc_ctx_restore(ctx, cp);
      }
    }
  }
#ifdef _OPENMP
  omp_set_num_threads(saved);
#endif
  numc_ctx_free(ctx);
  return 0;
}

/* Sums around 2^52, 2^53 and 2^64 for the 64-bit types. */
static int test_mean_int64_large_sums(void) {
  static const NumcDType types[] = {NUMC_DTYPE_INT64, NUMC_DTYPE_UINT64};
  static const uint64_t sums[] = {1ULL << 52, 1ULL << 53, 1ULL << 62,
                                  UINT64_MAX};
  static const size_t lens[] = {1, 2, 3, 7, 255, 256, 1000};
  NumcCtx *ctx = numc_ctx_create();
  for (int k = 0; k < 2; k++) {
    for (int s = 0; s < 4; s++) {
      for (int l = 0; l < 7; l++) {
        /* The last element moves the sum to just below, at and above. The
         * signed type also gets the negated values. */
        for (int delta = -2; delta <= 2; delta++) {
          for (int sign = 1; sign >= (k == 0 ? -1 : 1); sign -= 2) {
            NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
            size_t n = lens[l];
            NumcArray *a = numc_array_create(ctx, &n, 1, types[k], nullptr);
            uint64_t *data = numc_array_data(a);
            uint64_t each = sums[s] / n;
            if (k == 0 && each > (uint64_t)INT64_MAX - 2)
              each = (uint64_t)INT64_MAX - 2;
            for (size_t i = 0; i < n; i++)
              data[i] = sign > 0 ? each : 0 - each;
            data[n - 1] += (uint64_t)(int64_t)delta;
            CHECK(check_mean(ctx, a, -1, 0, nullptr));
            CHECK(check_mean(ctx, a, 0, 0, nullptr));
            numc_ctx_restore(ctx, cp);
          }
        }
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

/* Every listed row count against every listed column count, over axis 0. */
static int check_rows_cols(const size_t *rows, size_t nrows, const size_t *cols,
                           size_t ncols, const int *patterns, int npatterns) {
  NumcCtx *ctx = numc_ctx_create();
  for (int k = 0; k < INT_TYPE_COUNT; k++) {
    for (int p = 0; p < npatterns; p++) {
      for (size_t r = 0; r < nrows; r++) {
        for (size_t c = 0; c < ncols; c++) {
          NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
          size_t shape[] = {rows[r], cols[c]};
          NumcArray *a = filled(ctx, shape, 2, INT_TYPES[k], patterns[p]);
          CHECK(check_mean(ctx, a, 0, 0, nullptr));
          numc_ctx_restore(ctx, cp);
        }
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

static int test_mean_axis_int_rows_cols(void) {
  static const size_t rows[] = {1, 2, 3, 5, 7, 255, 256, 257, 600};
  static const size_t cols[] = {1, 2, 3, 5, 63, 65};
  static const int patterns[PATTERN_COUNT] = {
      ALL_MIN,     ALL_MAX,     BELOW_MAX,  ABOVE_MIN,
      MIXED_SIGNS, MIN_AND_MAX, BY_POSITION};
  return check_rows_cols(rows, 9, cols, 6, patterns, PATTERN_COUNT);
}

/* More columns than one stack chunk holds. */
static int test_mean_axis_int_wide(void) {
  static const size_t rows[] = {1, 5, 257};
  static const size_t cols[] = {2051};
  return check_rows_cols(rows, 3, cols, 1, FEW_PATTERNS, 3);
}

/* More rows than the flush limit of 32-bit lanes. */
static int test_mean_axis_int_long(void) {
  static const size_t rows[] = {32768, 65541};
  static const size_t cols[] = {3};
  return check_rows_cols(rows, 2, cols, 1, FEW_PATTERNS, 3);
}

/* First, middle and last axis, with and without keepdim. */
static int test_mean_axis_int_3d(void) {
  static const size_t shapes[][3] = {{3, 5, 7}, {5, 300, 3}, {300, 4, 5}};
  NumcCtx *ctx = numc_ctx_create();
  for (int k = 0; k < INT_TYPE_COUNT; k++) {
    for (int p = 0; p < PATTERN_COUNT; p++) {
      for (int s = 0; s < 3; s++) {
        for (int axis = 0; axis < 3; axis++) {
          for (int keepdim = 0; keepdim < 2; keepdim++) {
            NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
            NumcArray *a = filled(ctx, shapes[s], 3, INT_TYPES[k], p);
            CHECK(check_mean(ctx, a, axis, keepdim, nullptr));
            numc_ctx_restore(ctx, cp);
          }
        }
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

/* Transposed, stepped and offset inputs. With an odd column count the views
 * that start at row 1 start at an odd byte for the 8-bit types. */
static int test_mean_int_views(void) {
  static const NumcSlice slices[] = {
      {.axis = 0, .start = 1, .stop = 300, .step = 1},
      {.axis = 0, .start = 1, .stop = 300, .step = 2},
      {.axis = 1, .start = 1, .stop = 9, .step = 1},
      {.axis = 1, .start = 0, .stop = 9, .step = 2}};
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {301, 9};
  for (int k = 0; k < INT_TYPE_COUNT; k++) {
    for (int p = 0; p < PATTERN_COUNT; p++) {
      for (int v = 0; v < 5; v++) {
        NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
        NumcArray *a = filled(ctx, shape, 2, INT_TYPES[k], p);
        if (v < 4) {
          NumcSlice slice = slices[v];
          a = numc_array_slice(a, &slice);
        } else {
          size_t axes[] = {1, 0};
          ASSERT_MSG_CTX(numc_array_transpose(a, axes) == 0,
                         "transpose should succeed", ctx);
        }
        for (int axis = -1; axis < 2; axis++)
          CHECK(check_mean(ctx, a, axis, 0, nullptr));
        numc_ctx_restore(ctx, cp);
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

/* `out` is a view. The elements around it keep their bytes. */
static int test_mean_int_out_view(void) {
  NumcCtx *ctx = numc_ctx_create();
  uint64_t fill = 0x5A5A5A5A5A5A5A5AULL;
  for (int k = 0; k < INT_TYPE_COUNT; k++) {
    NumcDType t = INT_TYPES[k];
    size_t es = type_size(t), cols = 67, big_len = 2 * cols + 3;
    size_t shape[] = {301, cols};
    NumcArray *a = filled(ctx, shape, 2, t, BY_POSITION);
    /* axis -1 is the full mean. Step 1 keeps `out` contiguous. */
    for (int axis = -1; axis <= 0; axis++) {
      for (size_t step = 1; step <= 2; step++) {
        size_t len = axis < 0 ? 1 : cols;
        NumcArray *big = numc_array_create(ctx, &big_len, 1, t, &fill);
        NumcArray *out =
            NUMC_SLICE(big, .axis = 0, .start = 1,
                       .stop = 1 + (len - 1) * step + 1, .step = step);
        CHECK(check_mean(ctx, a, axis, 0, out));
        const char *data = numc_array_data(big);
        for (size_t i = 0; i < big_len; i++) {
          if (i >= 1 && i < 1 + len * step && (i - 1) % step == 0)
            continue;
          ASSERT_MSG_CTX(memcmp(data + i * es, &fill, es) == 0,
                         "an element outside the out view changed", ctx);
        }
      }
    }
  }
  numc_ctx_free(ctx);
  return 0;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== reduction/test_mean ===\n\n");

  printf("numc_mean:\n");
  RUN_TEST(test_mean_1d_float32);
  RUN_TEST(test_mean_1d_int32);
  RUN_TEST(test_mean_1d_int32_truncates);
  RUN_TEST(test_mean_2d_float64);
  RUN_TEST(test_mean_transposed);
  RUN_TEST(test_mean_null);
  RUN_TEST(test_mean_type_mismatch);
  RUN_TEST(test_mean_out_not_scalar);

  printf("\nnumc_mean_axis:\n");
  RUN_TEST(test_mean_axis0_2d_float32);
  RUN_TEST(test_mean_axis1_2d_float32);
  RUN_TEST(test_mean_axis_1d);
  RUN_TEST(test_mean_axis0_3d);
  RUN_TEST(test_mean_axis2_3d);
  RUN_TEST(test_mean_axis_keepdim);
  RUN_TEST(test_mean_axis_keepdim_axis1);
  RUN_TEST(test_mean_axis_transposed);
  RUN_TEST(test_mean_axis_int32_truncates);
  RUN_TEST(test_mean_axis_null);
  RUN_TEST(test_mean_axis_type_mismatch);
  RUN_TEST(test_mean_axis_invalid);
  RUN_TEST(test_mean_axis_shape_mismatch);

  printf("\ninteger types:\n");
  RUN_TEST(test_mean_int_lengths);
  RUN_TEST(test_mean_int_flush_and_threads);
  RUN_TEST(test_mean_int64_large_sums);
  RUN_TEST(test_mean_axis_int_rows_cols);
  RUN_TEST(test_mean_axis_int_wide);
  RUN_TEST(test_mean_axis_int_long);
  RUN_TEST(test_mean_axis_int_3d);
  RUN_TEST(test_mean_int_views);
  RUN_TEST(test_mean_int_out_view);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
