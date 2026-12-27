# numc

A fast N-dimensional tensor library in C23 for scientific computing and AI workloads. It is not production ready yet.

```c
#include <numc/numc.h>

int main(void) {
  NumcCtx *ctx = numc_ctx_create();

  NumcArray *a = numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_FLOAT32, &(float){1.0f});
  NumcArray *b = numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_FLOAT32, &(float){2.0f});
  NumcArray *c = numc_array_create(ctx, NUMC_SHAPE(2, 3), NUMC_DTYPE_FLOAT32, nullptr); // zeros

  numc_add(a, b, c);       // c = a + b
  numc_array_print(c);     // [[3, 3, 3], [3, 3, 3]]

  numc_ctx_free(ctx);      // frees a, b and c
}
```

## Features

- Hand-written AVX2, AVX-512, NEON, SVE/SVE2 and RVV kernels, with a scalar fallback for other platforms.
- Packed GEMM and OpenMP parallelization.
- Elementwise ops, reductions, matmul, broadcasting, slicing and random. Every operation supports all 10 dtypes: signed and unsigned 8 to 64-bit integers, `float32` and `float64`.
- Arena memory: a context owns its arrays and frees them together.

## Build

```bash
git clone https://github.com/rizukirr/numc.git
cd numc
./run.sh release        # optimized build
./run.sh test           # tests with AddressSanitizer
./run.sh bench          # writes bench/numc/results.csv
```

See [bench/README.md](bench/README.md) for benchmark details.

numc needs GCC 14+ or Clang 19+. On Windows, build it with `clang-cl` from a Visual Studio developer prompt:

```bash
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

MSVC (`cl.exe`) cannot compile numc, because it lacks C23 features such as `constexpr`. Projects built with MSVC can include and link numc.

Other targets need a cross-compiler and QEMU:

```bash
./run.sh neon test      # AArch64 NEON
./run.sh sve test       # AArch64 SVE
./run.sh rvv test       # RISC-V RVV
./run.sh avx512         # x86 AVX-512, build only: QEMU cannot run it
```

| CMake option | Effect |
| --- | --- |
| `NUMC_ENABLE_ASAN` | Enable AddressSanitizer |
| `NUMC_WERROR` | Treat warnings as errors |
| `NUMC_OPTIMIZE_NATIVE` | Build with `-march=native` (default ON) |

## Links

- [Documentation](https://rizukirr.github.io/numc-web/): guides, recipes and API reference
- [numc-example](https://github.com/rizukirr/numc-example): demo programs, including MNIST

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Benchmarks from real hardware are especially welcome: only AVX2 has native results so far. The NEON, SVE and RVV kernels are tested through QEMU, and the AVX-512 kernels are compiled but not tested. If you have an AVX-512, NEON, SVE or RVV machine, run `./run.sh bench` and open a PR.

## License

[MIT](LICENSE)
