/* Filled creates, copies and repacks must beat a loop that pays for a memcpy
 * call and a coordinate walk on every element. */
#include "../helpers.h"

#ifdef __OPTIMIZE__
#include <stdlib.h>
#include <time.h>

enum { SIDE = 1000, ROUNDS = 10 };

/* The reference loops read the array through a pointer, as the library's loops
 * did at commit 0fc6b91. A byte write may alias these fields, so they are
 * loaded again for every element. The values pass through volatile reads so
 * that the compiler cannot specialise a loop for them. */
typedef struct {
  const char *data;
  size_t shape[2], strides[2];
  size_t dim, size, elem_size;
} Ref;

__attribute__((noinline)) static void ref_fill(char *dst, const Ref *arr,
                                               const void *value) {
  for (size_t i = 0; i < arr->size; i++)
    memcpy(dst + i * arr->elem_size, value, arr->elem_size);
}

__attribute__((noinline)) static void ref_copy(char *dst, const Ref *arr) {
  size_t coord[2] = {};
  for (size_t i = 0; i < arr->size; i++) {
    size_t offset = 0;
    for (size_t d = 0; d < arr->dim; d++)
      offset += coord[d] * arr->strides[d];
    memcpy(dst, arr->data + offset, arr->elem_size);
    dst += arr->elem_size;
    for (int d = (int)arr->dim - 1; d >= 0; d--) {
      if (++coord[d] < arr->shape[d])
        break;
      coord[d] = 0;
    }
  }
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
  printf("  %-12s %8.3f ms, reference %8.3f ms, %.1f times faster\n", name,
         lib * 1e3, ref * 1e3, ref / lib);
  ASSERT_MSG(lib * 2 < ref, name);
  return 0;
}

static int measure(void) {
  NumcCtx *ctx = numc_ctx_create();
  size_t shape[] = {SIDE, SIDE}, axes[] = {1, 0};
  float value = 1.5f;

  NumcArray *a = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, nullptr);
  ASSERT_MSG_CTX(a != nullptr, "create", ctx);
  float *data = numc_array_data(a);
  for (size_t i = 0; i < numc_array_size(a); i++)
    data[i] = (float)i;
  ASSERT_MSG_CTX(numc_array_transpose(a, axes) == 0, "transpose", ctx);

  size_t n = numc_array_size(a), bytes = numc_array_capacity(a);
  char *ref = malloc(bytes);
  ASSERT_MSG_CTX(ref != nullptr, "malloc", ctx);
  memset(ref, 0, bytes);

  static volatile size_t hidden_elem_size = sizeof(float), hidden_dim = 2;
  Ref src = {.data = numc_array_data(a),
             .shape = {SIDE, SIDE},
             .dim = hidden_dim,
             .size = n,
             .elem_size = hidden_elem_size};
  numc_array_strides(a, src.strides);

  /* The restore keeps the library's results in memory that is already mapped.
   * The first round pays the page faults and the minimum discards it. */
  NumcCheckpoint cp = numc_ctx_checkpoint(ctx);
  double fill = 0, copy = 0, contig = 0, fill_ref = 0, copy_ref = 0;
  bool same = true;
  for (int round = 0; round < ROUNDS; round++) {
    NumcArray *out = nullptr;

    TIME(fill_ref, ref_fill(ref, &src, &value));
    TIME(fill,
         out = numc_array_create(ctx, shape, 2, NUMC_DTYPE_FLOAT32, &value));
    same &= out && memcmp(numc_array_data(out), ref, bytes) == 0;
    numc_ctx_restore(ctx, cp);

    TIME(copy_ref, ref_copy(ref, &src));
    TIME(copy, out = numc_array_copy(a));
    same &= out && memcmp(numc_array_data(out), ref, bytes) == 0;
    numc_ctx_restore(ctx, cp);

    NumcArray *view = NUMC_SLICE(a, .axis = 0);
    int ret = -1;
    TIME(contig, ret = numc_array_contiguous(view));
    same &= ret == 0 && memcmp(numc_array_data(view), ref, bytes) == 0;
    numc_ctx_restore(ctx, cp);
  }
  free(ref);
  numc_ctx_free(ctx);
  ASSERT_MSG(same, "library and reference disagree");

  int failed = report("fill", fill, fill_ref);
  failed += report("copy", copy, copy_ref);
  failed += report("contiguous", contig, copy_ref);
  return failed;
}
#endif

int main(void) {
  printf("=== core/test_copy_speed ===\n\n");
#ifdef __OPTIMIZE__
  return measure() ? 1 : 0;
#else
  printf("skipped: built without optimisation\n");
  return 0;
#endif
}
