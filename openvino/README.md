# openvino

| Path | Contents |
|---|---|
| [install-openvino/](install-openvino/) | `install-openvino-from-archive.sh`: install the OpenVINO archive package into `/opt/intel` on Ubuntu |
| [gpu-npu-drivers/](gpu-npu-drivers/) | Intel GPU/NPU driver guide, `update-intel-gpu-npu-drivers.sh`, and the CPU/GPU/NPU usage monitor |
| [npu-cache-perf/](npu-cache-perf/) | Benchmark the NPU model cache modes with OpenVINO GenAI |
| [samples/](samples/) | Small test and demo scripts, see below |

Old scripts are in [../archive/openvino/](../archive/openvino/).

## samples

| Script | Purpose |
|---|---|
| `test-ov-sample.sh` | Create a venv, install `openvino`, download a model and run `benchmark_app` |
| `test-whisper-ov.sh` | Run the OpenVINO GenAI Whisper speech-recognition sample on NPU |
| `ov-genai-stream-interrupt.py` | Stop an OpenVINO GenAI streaming generation when the user presses Enter |
| `test-ovms-openai-client.py` | Query an OpenVINO Model Server through its OpenAI-compatible API |
| `upload-ov-model-to-hf.py` | Upload a model folder to the Hugging Face Hub |
| `torchcompile-sdxl-lcm-benchmark.py` | Compare SDXL-LCM latency: eager, `torch.compile` inductor and `torch.compile` OpenVINO |
