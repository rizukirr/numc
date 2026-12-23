#include <numc/numc.h>
#include <stdio.h>

int main(void) {
  NumcCtx *ctx = numc_ctx_create();
  float two = 2.0f;
  NumcArray *a =
      numc_array_create(ctx, NUMC_SHAPE(64, 64), NUMC_DTYPE_FLOAT32, &two);
  NumcArray *out =
      numc_array_create(ctx, NUMC_SHAPE(64, 64), NUMC_DTYPE_FLOAT32, NULL);
  if (!a || !out || numc_matmul(a, a, out) != 0)
    return 1;

  const float *data = (const float *)numc_array_data(out);
  for (size_t i = 0; i < 64 * 64; i++) {
    if (data[i] != 256.0f) {
      printf("out[%zu] is %f, expected 256\n", i, data[i]);
      return 1;
    }
  }
  numc_ctx_free(ctx);
  return 0;
}
