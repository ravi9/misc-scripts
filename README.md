# misc-scripts

Personal scripts for Intel OpenVINO and the llama.cpp OpenVINO backend.

## Index

| Directory | Contents |
|---|---|
| [llamacpp/](llamacpp/) | Build, validation and benchmark scripts for the llama.cpp OpenVINO backend |
| [openvino/](openvino/) | OpenVINO install from the archive package, Intel GPU/NPU driver setup, samples |
| [utils/](utils/) | Small host tools: CPU/memory profiler, Docker install and cleanup, GitHub Actions cache cleanup |
| [archive/](archive/) | Historical scripts. Not maintained, not expected to run. |

## utils

| Script | Purpose | Needs |
|---|---|---|
| `cpu-mem-profiler.py` | Run a command and report its peak and average CPU and peak memory | `psutil` |
| `delete-ravi9-llamacpp-gh-caches.sh` | Delete GitHub Actions caches older than one day in `ravi9/llama.cpp` | `gh`, `jq`, `bc` |
| `install-docker.sh` | Install Docker with get.docker.com and add the user to the `docker` group | `curl`, `sudo` |
| `rm_docker_images.sh` | Remove exited containers and dangling images | `docker` |

## License

MIT, see [LICENSE](LICENSE). `archive/tensorflow/aws_dlami_tf_bench.sh` carries its own Apache-2.0 header.
