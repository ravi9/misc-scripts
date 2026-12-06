# OpenVINO Release Package Testing

Validates that OpenVINO release artifacts are self-contained (no system OpenVINO install, no `setupvars.sh`, no `LD_LIBRARY_PATH`).

## Quick Start

```bash
# 1. Build the bundle locally (mirrors release.yml CI pack step)
REPO_ROOT=/path/to/llama.cpp bash test-ov-release-ci.sh

# 2. Test the bundle in a clean Docker container (CPU/GPU/NPU)
bash test-ov-release-package-in-docker.sh
```

## Files

| File | Purpose |
|------|---------|
| `test-ov-release-ci.sh` | Builds llama.cpp with OpenVINO, packs a self-contained tarball (Linux) |
| `test-ov-release-ci.ps1` | Windows: mirrors the `windows-openvino` job (builds only the `ggml-openvino` target, packs the backend-only zip) and checks that the zip is self-contained. See [Windows](#windows-test-ov-release-cips1). |
| `test-ov-release.Dockerfile` | Clean Ubuntu 24.04 + GPU/NPU drivers, no OpenVINO installed |
| `test-ov-release-package-in-docker.sh` | Builds Docker image, runs inference tests on CPU/GPU/NPU |

## What it tests

1. Binary loads without `LD_LIBRARY_PATH` (all deps resolved via RPATH)
2. `ldd` shows no missing shared libraries
3. Inference on CPU, GPU (if `/dev/dri`), and NPU (if `/dev/accel`)

## Environment Variables

- `MODEL_PATH` — path to GGUF model (auto-downloads `Llama-3.2-1B-Instruct-Q4_K_M.gguf` if missing)
- `REPO_ROOT` — llama.cpp source tree (default: `llama.cpp` in this folder)
- `OV_ROOT` — OpenVINO toolkit path (default: `/opt/intel/openvino`)
- `SKIP_BUILD=1` — skip build, rerun only pack + test

## Windows (`test-ov-release-ci.ps1`)

Last synced with `release.yml` and `release-publish.yml` at commit `7258196bf` (ravi9/llama.cpp, branch `dev_backend_openvino`).

The `windows-openvino` job builds only `ggml-openvino.dll`. Its zip has no `llama-cli.exe`: the "Merge artifacts" step of `release-publish.yml` adds the windows-cpu zip (tools, `llama-server`, CPU backend) to it when the release is published.

```powershell
# Configure + build ggml-openvino, pack, extract, check
.\test-ov-release-ci.ps1 -RepoRoot C:\path\to\llama.cpp -OvRoot C:\Intel\openvino

# Rerun only pack + checks on the existing build dir
.\test-ov-release-ci.ps1 -SkipBuild

# Also merge with an extracted windows-cpu package and run llama-cli.exe
.\test-ov-release-ci.ps1 -CpuPackageDir C:\path\to\llama-bin-win-cpu-x64
```

Checks on the extracted zip (exit code 0 = all pass):

1. Expected files: `ggml-openvino.dll`, `openvino.dll`, the CPU/GPU/NPU plugin DLLs, `tbb12.dll`, `cache.json`, `LICENSE`, `openvino-licensing\`.
2. Imports (`dumpbin /dependents`): every DLL that `ggml-openvino.dll` and the `openvino_*_plugin.dll` files import is in the package or in `System32`. The DLLs taken from `System32` are listed (VC++ runtime; `OpenCL.dll` if vcpkg did not copy it).
3. Load test: `ggml-openvino.dll` loads in a child PowerShell with `PATH` set to `System32` only.
4. Only with `-CpuPackageDir`: copy the windows-cpu files over the extracted package (the windows-cpu copy wins, as in "Merge artifacts") into `<TestDir>-merged`, then `llama-cli.exe --list-devices` must list an `OPENVINO<n>` device.

Parameters:

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `-RepoRoot` | `C:\llamacpp-bench\llama.cpp` | llama.cpp source tree |
| `-OvRoot` | `C:\Intel\openvino` | OpenVINO toolkit (folder with `setupvars.bat`) |
| `-VcpkgDir` | `C:\vcpkg` | vcpkg with `opencl` installed |
| `-BuildDir` | `build\ReleaseOV-CI` | build dir, relative to `-RepoRoot` |
| `-ZipPath` | `C:\llamacpp-bench\test-llama-bin-win-openvino-x64.zip` | zip to create |
| `-TestDir` | `C:\llamacpp-bench\test-openvino-extracted` | clean folder for the extracted zip |
| `-CpuPackageDir` | (none) | extracted `llama-<tag>-bin-win-cpu-x64.zip` from the same llama.cpp commit; enables check 4 |
| `-SkipBuild` | off | skip configure + build |
