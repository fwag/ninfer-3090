# ppc64le / CUDA 12.4 port (Tesla V100 on IBM POWER9)

This fork keeps NInfer building and running on **AlmaLinux 8 ppc64le with CUDA 12.4**, the last CUDA
release for ppc64le (driver 550). Upstream requires CUDA 12.8-12.9 and ships x86-64 binaries only.
Tested on an IBM AC922 (POWER9) KVM guest with 4x Tesla V100-SXM2-32GB in VFIO passthrough.

## Branches

| Branch | Content |
|---|---|
| `master` | exact mirror of [ashalliants/ninfer-3090](https://github.com/ashalliants/ninfer-3090) `master`; fast-forward only |
| `ppc64le-cuda12.4` | the port: a few commits on top of `master` |

`scripts/ppc64le/sync-upstream.sh` fetches upstream, fast-forwards `master`, rebases the port branch
on it and pushes both (`NO_PUSH=1` to only update locally).

## Changes

| File | Change |
|---|---|
| `CMakeLists.txt` | `-DNINFER_ALLOW_CUDA_12_4=ON` lowers the CUDA floor from 12.8 to 12.4 (default unchanged) |
| `src/core/copy_batch.cpp` | without `cudaMemcpyBatchAsync` (CUDA 12.8) always use the existing one-by-one copies |
| `src/ops/linear/nvfp4/nvfp4_codec.cuh` | include a software shim when `cuda_fp4.h` (CUDA 12.8) is missing |
| `src/compat/cuda_fp4_shim.cuh` | `__nv_fp4x2_e2m1`: raw byte, float2 -> E2M1 (round to nearest even, saturating), E2M1 -> float2 / half2 |
| `scripts/ppc64le/` | build script (CMake/Ninja from PyPI, libcurl 8 and FFmpeg 6 built locally), upstream sync, this file |

Everything is guarded by `CUDART_VERSION < 12080` or the CMake option, so CUDA >= 12.8 builds are unchanged.

## Build and run

```bash
git clone -b ppc64le-cuda12.4 https://github.com/fwag/ninfer-3090.git && cd ninfer-3090
scripts/ppc64le/build.sh                    # SKIP_DEPS=1 on later builds
export LD_LIBRARY_PATH=/opt/ninfer-deps/lib
NINFER_MODEL_DIR=/models scripts/download-model.sh inkling2-mini
build-v100/apps/ninfer-serve /models/inkling2-mini-q8.ninfer --spec dspark --max-context 65536
```

## Measured (one V100-SXM2-32GB, PCIe Gen3 x2 inside the VM, temperature 0, 512 tokens)

| Model | Setup | Code | Prose |
|---|---|---|---|
| Inkling-2-Mini (Q8 repack) | DSpark | 131 t/s | 101 t/s |
| Qwen3.8-27B | DFlash2 K7 | 122 t/s | 82 t/s |
| Qwen3.8-27B | MTP3 | 96 t/s | 84.5 t/s |
| Qwen3.8-Flash-Next IQ2_XS | MTP 7, warm expert cache, no CPU expert path | 77-107 t/s | 66-104 t/s |

## Known POWER-specific issue

The CPU expert path used by Flash-Next (`--cpu-verify-misses`, `--prefill-cpu-*`) has AVX2 kernels
only; on ppc64le it runs a scalar fallback that is slower than fetching the expert over PCIe. Leave
those flags out on POWER (TTFT 2.4 s -> 0.4-0.8 s, faster decode). A VSX version would fix it.
