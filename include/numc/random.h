#ifndef NUMC_RANDOM_H
#define NUMC_RANDOM_H

#include "numc/array.h"
#include "numc/dtype.h"
#include "numc/export.h"
#include <stddef.h>
#include <stdint.h>

/** Seed the generator of the calling thread. Without it, a fixed default seed
 * is used. */
NUMC_API void numc_manual_seed(uint64_t seed);

/** Uniform random array. Floats are in [0, 1), integers cover their whole
 * range. */
NUMC_NODISCARD NUMC_API NumcArray *
numc_array_rand(NumcCtx *ctx, const size_t *shape, size_t dim, NumcDType dtype);

/** Normal random array with mean 0 and deviation 1. Integer types drop the
 * fraction. */
NUMC_NODISCARD NUMC_API NumcArray *numc_array_randn(NumcCtx *ctx,
                                                    const size_t *shape,
                                                    size_t dim,
                                                    NumcDType dtype);

/** He initialization for ReLU layers: normal with deviation sqrt(2 / fan_in).
 */
NUMC_NODISCARD NUMC_API NumcArray *
numc_array_random_he(NumcCtx *ctx, const size_t *shape, size_t dim,
                     NumcDType dtype, size_t fan_in);

/** Xavier initialization for tanh and sigmoid layers: uniform in [-limit,
 * limit), limit = sqrt(6 / (fan_in + fan_out)). */
NUMC_NODISCARD NUMC_API NumcArray *
numc_array_random_xavier(NumcCtx *ctx, const size_t *shape, size_t dim,
                         NumcDType dtype, size_t fan_in, size_t fan_out);

#endif /* NUMC_RANDOM_H */
