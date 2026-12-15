---
name: nn-build-test
description: Build and test NN_Analysis on this Windows machine, CPU and CUDA configurations, and run the CPU vs. CUDA measurements. Use before committing code changes, when a change touches the CUDA backend (tensor.cpp, device_ops, cuda_kernels.cu, ops_cuda), or when asked to benchmark or measure.
---

# Build and test NN_Analysis

## Builds that exist here

| Folder | Configuration | Generator |
|---|---|---|
| `build-cpu` | `-DNN_USE_CUDA=OFF` | Visual Studio 17 2022 |
| `build-cuda` | `-DNN_USE_CUDA=ON` (nvcc, `CMAKE_CUDA_ARCHITECTURES=native`, RTX 2000 Ada = sm_89) | Visual Studio 17 2022 |

Both are multi-config: always pass `--config Release` / `-C Release`. A fresh folder is configured as in `docs/05_usage.md` 5.2.

```powershell
cmake --build build-cpu --config Release --parallel
ctest --test-dir build-cpu -C Release --output-on-failure
cmake --build build-cuda --config Release --parallel
ctest --test-dir build-cuda -C Release --output-on-failure
```

Builds take minutes: run them in the background and wait for the notification.

## Which build to run

- Any change to `src/`, `include/`, `apps/`, `tests/`: **both** builds. Step 2 made `Tensor` track where its copy lives, so a CPU-only change can still break the CUDA build and the other way round. CI builds the CUDA configuration but has no GPU (`cuda-build` job, chapter 7.1), so the GPU path is checked only by this local build.
- Docs only (`docs/`, `README.md`, `ROADMAP.md`): no build.
- `test_cuda` / `test_cuda_f64` exit 77 (reported as skipped) without a usable GPU; on this machine they must pass, not skip.

## Switches for comparisons (same executable)

| Variable | Effect |
|---|---|
| `NN_CUDA=0` | everything on the CPU |
| `NN_CUDA_MIN_WORK=n` | smallest work sent to the GPU (default 4194304 = 2^22; 0 = everything) |
| `OMP_NUM_THREADS=n` | CPU threads |

## Measurements

- Throughput: `build-cuda\bin\nn_bench --large` (add `--json out.json` for a machine-readable copy). Compare with `NN_CUDA=0` from the same binary.
- Training curves: `pwsh tools/run_cpu_vs_cuda.ps1 -Build build-cuda -Out build-cuda/cpu_vs_cuda -Shakespeare data/tinyshakespeare.txt`, then `py -3 tools/plot_cpu_vs_cuda.py` (chapter 6.12).
- Record the setup line with every result (OS, MSVC version, threads, GPU, CUDA version), as chapters 6.11 and 6.12 do.

## Environment pitfalls

- `python` on PATH resolves to a broken Cygwin entry here: use `py -3`.
- CUDA DLLs: the scripts prepend `%CUDA_PATH%\bin` to `PATH`; do the same when running a CUDA binary by hand.
- `bench.json`, `*.ckpt` and `*.csv` in the repository root are run outputs; do not commit them.
