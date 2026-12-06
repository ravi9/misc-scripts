# archive

Historical scripts. They are not maintained and are not expected to run today.

| Path | What it was | Why it is archived |
|---|---|---|
| `tensorflow/` | TensorFlow 1.x CNN benchmarks, 2018-2020 (AWS DLAMI, Intel MKL, multi-node Horovod) | TF 1.x, Python 3.6 and `tensorflow/benchmarks` are end of life |
| `openvino/2020.4/`, `openvino/2021.1/` | OpenVINO installers for Ubuntu 18.04 and Amazon Linux 2, and `start_jupyter.sh` for an EC2 host | End-of-life OS and OpenVINO releases; some downloads are gone |
| `openvino/2021.4/` | Notebook: OpenVINO install in IBM Cloud Pak for Data | Uses `openvino-dev` and Python 3.6 |
| `openvino/2022.2.0/` | `openvino-dev` install in an Ubuntu 20.04 container | `openvino-dev` and the Inference Engine API are removed |
| `openvino/detectron2/` | Detectron2 Mask R-CNN export to ONNX, conversion with `mo`, latency loop | `mo` and the `openvino.runtime` namespace are removed |
| `openvino/test-ov-installation.py` | TF1 freeze + Model Optimizer + Inference Engine check (2021) | Notebook magics in a `.py` file; 2020-era API |
| `openvino/print_v1_cpu_gpu_npu_usage.sh` | First version of the CPU/GPU/NPU usage monitor | Superseded by `openvino/gpu-npu-drivers/print_cpu_gpu_npu_util.sh` |
| `llamacpp/update-ov-op-support-list.sh` | Regenerated the `docs/ops` support tables on the fork branch `ov-op-support-list` | The branch is deleted and no longer needed |
| `llamacpp/bench-ovlc-*` | One-off benchmarks of contributor branches against OpenVINO nightly builds | The branches and nightlies are obsolete |
