# llamacpp

Scripts for the llama.cpp OpenVINO backend.

| Path | Contents |
|---|---|
| [build/](build/) | `ubuntu-llamacpp-ov-build.sh`: install OpenVINO and build llama.cpp with the OpenVINO backend on Ubuntu |
| [windows-bench/](windows-bench/) | Windows build scripts (OpenVINO, Vulkan) and a guide to benchmark the two GPU backends |
| [validation/smoke-test/](validation/smoke-test/) | Run each GGUF model with `llama-cli` on CPU, GPU and NPU and write a CSV; model download script |
| [validation/release-package/](validation/release-package/) | Reproduce the `release.yml` OpenVINO package locally and test it in a clean container |
| [validation/mtmd/](validation/mtmd/) | Compare `llama-mtmd-cli` output of the CPU and OpenVINO release binaries |

One-off benchmark scripts are in [../archive/llamacpp/](../archive/llamacpp/).
