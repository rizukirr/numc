/* Sum and mean over a middle axis must beat a strided loop that pays for a
 * kernel call on every output element. */
#include "../helpers.h"

#ifdef __OPTIMIZE__
#include <time.h>

enum { OUTER = 200, ROWS = 200, COLS = 100, ROUNDS = 7 };

/* The reference is the loop of the library at commit d28b938: one call per
 * output element, which walks the reduced axis by its stride. */
__attribute__((noinline)) static void ref_column(const char *a, float *out,
                                                 size_t n, size_t stride) {
  float acc = 0;
  for (size_t i = 0; i < n; i++)
    acc += *(const float *)(a + i * stride);
  *out = acc;
}

__attribute__((noinline)) static void ref_mean_column(const char *a, float *out,
                                                      size_t n, size_t stride) {
  ref_column(a, out, n, stride);
  *out /= (float)n;
}

typedef void (*Column)(const char *, float *, size_t, size_t);

__attribute__((noinline)) static void
ref_reduce(Column column, const char *a, const size_t *strides, float *out) {
  for (size_t i = 0; i < OUTER; i++)
    for (size_t j = 0; j < COLS; j++)
      column(a + i * strides[0] + j * strides[2], out + i * COLS + j, ROWS,
             strides[1]);
}

static double seconds(void) {
  struct timespec t;
  timespec_get(&t, TIME_UTC);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* Keep the shortest time of `stmt` in `best`. */
#define TIME(best, stmt)             \
  do {                               \
    double start = seconds();        \
    stmt;                            \
    double took = seconds() - start; \
    if (round == 0 || took < (best)) \
      (best) = took;                 \
  } while (0)

static int report(const char *name, double lib, double ref) {
  printf("  %-6s %8.3f ms, reference %8.3f ms, %.1f times faster\n", name,
         lib * 1e3, ref * 1e3, ref / lib);
  ASSERT_MSG(lib * 2 < ref, name);
  return 0;
}

static int measure(void) {
  NumcCtx *ctx = numc_ctx_create();
  ASSERT_MSG(ctx, "ctx");
  NumcArray *a = numc_array_create(ctx, NUMC_SHAPE(OUTER, ROWS, COLS),
                                   NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *out = numc_array_create(ctx, NUMC_SHAPE(OUTER, COLS),
                                     NUMC_DTYPE_FLOAT32, nullptr);
  NumcArray *ref = numc_array_create(ctx, NUMC_SHAPE(OUTER, COLS),
                                     NUMC_DTYPE_FLOAT32, nullptr);
  ASSERT_MSG_CTX(a && out && ref, "create", ctx);
  float *data = numc_array_data(a);
  for (size_t i = 0; i < numc_array_size(a); i++)
    data[i] = (float)(i % 1009) * 0.37F;

  size_t strides[3];
  numc_array_strides(a, strides);
  const char *src = numc_array_data(a);
  size_t bytes = numc_array_capacity(out);

  double sum = 0, mean = 0, sum_ref = 0, mean_ref = 0;
  bool same = true;
  for (int round = 0; round < ROUNDS; round++) {
    int ret = -1;
    TIME(sum_ref, ref_reduce(ref_column, src, strides, numc_array_data(ref)));
    TIME(sum, ret = numc_sum_axis(a, 1, 0, out));
    same &= ret == 0 &&
            memcmp(numc_array_data(out), numc_array_data(ref), bytes) == 0;

    TIME(mean_ref,
         ref_reduce(ref_mean_column, src, strides, numc_array_data(ref)));
    TIME(mean, ret = numc_mean_axis(a, 1, 0, out));
    same &= ret == 0 &&
            memcmp(numc_array_data(out), numc_array_data(ref), bytes) == 0;
  }
  numc_ctx_free(ctx);
  ASSERT_MSG(same, "library and reference disagree");

  int failed = report("sum", sum, sum_ref);
  failed += report("mean", mean, mean_ref);
  return failed;
}
#endif

int main(void) {
  printf("=== reduction/test_axis_speed ===\n\n");
#ifdef __OPTIMIZE__
  return measure() ? 1 : 0;
#else
  printf("skipped: built without optimisation\n");
  return 0;
#endif
}
