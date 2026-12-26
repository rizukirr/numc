/* exp, log and pow on large packed float arrays: they use several threads and
 * give the same bits as with one thread. */
#include "../helpers.h"
#include <math.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <dirent.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

enum { OP_EXP, OP_EXP_INPLACE, OP_LOG, OP_LOG_INPLACE, OP_POW, OP_COUNT };

static const char *const op_names[OP_COUNT] = {"exp", "exp_inplace", "log",
                                               "log_inplace", "pow"};

static void set_threads(int n) {
#ifdef _OPENMP
  omp_set_num_threads(n);
#else
  (void)n;
#endif
}

static int run_op(int op, NumcArray *a, NumcArray *b, NumcArray *out) {
  switch (op) {
  case OP_EXP:
    return numc_exp(a, out);
  case OP_EXP_INPLACE:
    return numc_exp_inplace(a);
  case OP_LOG:
    return numc_log(a, out);
  case OP_LOG_INPLACE:
    return numc_log_inplace(a);
  default:
    return numc_pow(a, b, out);
  }
}

/* -- Worker threads ------------------------------------------------- */

#if defined(__linux__) && defined(_OPENMP)

static int count_tasks(void) {
  DIR *dir = opendir("/proc/self/task");
  if (!dir)
    return -1;
  int n = 0;
  for (struct dirent *e = readdir(dir); e; e = readdir(dir))
    n += e->d_name[0] != '.';
  closedir(dir);
  return n;
}

/* Runs in a child that has used no threads. One thread is allowed while the
 * context and the arrays are made, so only the call under test can start
 * workers. */
static int child_starts_threads(int op, NumcDType dtype) {
  set_threads(1);
  NumcCtx *ctx = numc_ctx_create();
  size_t n = ((size_t)4 << 20) / (dtype == NUMC_DTYPE_FLOAT32 ? 4 : 8);
  size_t shape[] = {n};
  float one32 = 1.0f;
  double one64 = 1.0;
  const void *one =
      dtype == NUMC_DTYPE_FLOAT32 ? (const void *)&one32 : (const void *)&one64;
  NumcArray *a = numc_array_create(ctx, shape, 1, dtype, one);
  NumcArray *b = numc_array_create(ctx, shape, 1, dtype, one);
  NumcArray *out = numc_array_create(ctx, shape, 1, dtype, one);
  ASSERT_MSG(a && b && out, "create arrays");

  set_threads(4);
  int before = count_tasks();
  ASSERT_MSG(run_op(op, a, b, out) == 0, "op should succeed");
  int after = count_tasks();
  ASSERT_MSG(after > before, "the call should start worker threads");

  numc_ctx_free(ctx);
  return 0;
}

static void check_worker_threads(int *passes, int *fails) {
  if (count_tasks() < 0) {
    printf("  skipped: no /proc/self/task\n");
    return;
  }
  for (int op = 0; op < OP_COUNT; op++) {
    for (int d = 0; d < 2; d++) {
      NumcDType dtype = d ? NUMC_DTYPE_FLOAT64 : NUMC_DTYPE_FLOAT32;
      printf("  %-12s %-47s", op_names[op], d ? "float64" : "float32");
      fflush(stdout);
      pid_t pid = fork();
      if (pid == 0)
        _exit(child_starts_threads(op, dtype));
      int status = 0;
      if (pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
          WEXITSTATUS(status) != 0) {
        printf("FAIL\n");
        (*fails)++;
      } else {
        printf("OK\n");
        (*passes)++;
      }
    }
  }
}

#else

static void check_worker_threads(int *passes, int *fails) {
  (void)passes;
  (void)fails;
  printf("  skipped: needs Linux and OpenMP\n");
}

#endif

/* -- Same bits with 1 and 4 threads --------------------------------- */

static void put(void *data, NumcDType dtype, size_t i, double v) {
  if (dtype == NUMC_DTYPE_FLOAT32)
    ((float *)data)[i] = (float)v;
  else
    ((double *)data)[i] = v;
}

/* Ordinary positive values, with special ones at both ends and around every
 * place where 2, 3 or 4 threads can split n elements. */
static void fill(void *data, NumcDType dtype, size_t n, size_t shift) {
  double tiny = dtype == NUMC_DTYPE_FLOAT32 ? 1e-41 : 1e-310;
  const double special[] = {0.0, -0.0,     tiny,      -tiny, -2.5,
                            NAN, INFINITY, -INFINITY, 1000.0};
  const size_t count = sizeof(special) / sizeof(special[0]);
  for (size_t i = 0; i < n; i++)
    put(data, dtype, i, 0.1 + (double)((i + 7 * shift) % 4999) * 0.001);
  for (size_t nt = 2; nt <= 4; nt++) {
    size_t plain = (n + nt - 1) / nt;
    size_t rounded = (plain + 63) / 64 * 64;
    for (size_t t = 0; t <= nt; t++) {
      size_t at[] = {t * plain, t * rounded};
      for (int k = 0; k < 2; k++) {
        for (size_t j = 0; j < 24; j++) {
          size_t i = at[k] + j;
          if (i >= 12 && i - 12 < n)
            put(data, dtype, i - 12, special[(j + t + shift) % count]);
        }
      }
    }
  }
}

/* Writes src to a, runs op and copies the result to dst. */
static int result_of(int op, int threads, NumcArray *a, NumcArray *b,
                     NumcArray *out, const void *src, size_t a_bytes, void *dst,
                     size_t out_bytes) {
  bool inplace = op == OP_EXP_INPLACE || op == OP_LOG_INPLACE;
  numc_array_write(a, src);
  memset(numc_array_data(out), 0, out_bytes);
  set_threads(threads);
  if (run_op(op, a, b, out) != 0)
    return 1;
  memcpy(dst, numc_array_data(inplace ? a : out),
         inplace ? a_bytes : out_bytes);
  return 0;
}

/* a and out hold rows of n elements and b holds one row, so rows > 1 is a
 * broadcast. The result with 1 thread out of place is the reference. */
static int same_bits(NumcDType dtype, size_t rows, size_t n) {
  size_t es = dtype == NUMC_DTYPE_FLOAT32 ? 4 : 8;
  size_t bytes = rows * n * es;
  size_t shape[] = {rows, n};
  size_t skip = rows == 1;

  NumcCtx *ctx = numc_ctx_create();
  NumcArray *a = numc_array_create(ctx, shape + skip, 2 - skip, dtype, nullptr);
  NumcArray *b = numc_array_create(ctx, shape + 1, 1, dtype, nullptr);
  NumcArray *out =
      numc_array_create(ctx, shape + skip, 2 - skip, dtype, nullptr);
  char *src = malloc(bytes);
  char *bsrc = malloc(n * es);
  char *want = malloc(bytes);
  char *got = malloc(bytes);
  ASSERT_MSG(a && b && out && src && bsrc && want && got, "allocate");

  fill(src, dtype, rows * n, 0);
  fill(bsrc, dtype, n, 3);
  numc_array_write(b, bsrc);

  int bad = 0;
  int first = rows > 1 ? OP_POW : 0;
  for (int op = first; op < OP_COUNT; op++) {
    bool inplace = op == OP_EXP_INPLACE || op == OP_LOG_INPLACE;
    /* An inplace op comes right after its out of place form in the enum and
     * is compared with the same reference. */
    if (!inplace)
      ASSERT_MSG(result_of(op, 1, a, b, out, src, bytes, want, bytes) == 0,
                 "reference run");
    for (int threads = inplace ? 1 : 4; threads <= 4; threads += 3) {
      if (result_of(op, threads, a, b, out, src, bytes, got, bytes) ||
          memcmp(want, got, bytes) != 0) {
        fprintf(stderr, "FAIL: %s, %zu x %zu of %zu bytes, %d threads\n",
                op_names[op], rows, n, es, threads);
        bad = 1;
      }
    }
  }

  free(src);
  free(bsrc);
  free(want);
  free(got);
  numc_ctx_free(ctx);
  return bad;
}

/* The sizes give 2, 3 and 4 threads or more, and none divides evenly. */
static int test_same_bits_float32(void) {
  int bad = same_bits(NUMC_DTYPE_FLOAT32, 1, 262147);
  bad |= same_bits(NUMC_DTYPE_FLOAT32, 1, 393221);
  bad |= same_bits(NUMC_DTYPE_FLOAT32, 1, 1048583);
  return bad;
}

static int test_same_bits_float64(void) {
  int bad = same_bits(NUMC_DTYPE_FLOAT64, 1, 131075);
  bad |= same_bits(NUMC_DTYPE_FLOAT64, 1, 196613);
  bad |= same_bits(NUMC_DTYPE_FLOAT64, 1, 524291);
  return bad;
}

static int test_same_bits_pow_broadcast(void) {
  int bad = same_bits(NUMC_DTYPE_FLOAT32, 3, 393221);
  bad |= same_bits(NUMC_DTYPE_FLOAT64, 3, 196613);
  return bad;
}

int main(void) {
  int passes = 0, fails = 0;
  printf("=== elemwise/test_threads ===\n\n");

  /* This runs first: the children must be forked before any thread exists. */
  printf("worker threads:\n");
  check_worker_threads(&passes, &fails);

  printf("same bits with 1 and 4 threads:\n");
  RUN_TEST(test_same_bits_float32);
  RUN_TEST(test_same_bits_float64);
  RUN_TEST(test_same_bits_pow_broadcast);

  printf("\n=== Results: %d passed, %d failed ===\n", passes, fails);
  return fails > 0 ? 1 : 0;
}
