## Intel GPU and NPU Installations (Ubuntu 24.04 / 26.04)

- https://github.com/intel/linux-npu-driver/releases
- https://github.com/intel/compute-runtime/releases 
---
### Automated install / update (recommended)
- [update-intel-gpu-npu-drivers.sh](update-intel-gpu-npu-drivers.sh) compares the installed GPU and NPU drivers with the latest GitHub releases, then installs or updates them. For the Graphics Compiler (IGC) it installs the version that the compute-runtime release names, not the latest IGC release: the runtime packages work with exactly one IGC version.
- The manual steps below pin specific versions.
- When the script installs or updates the NPU driver, it also makes sure the Level Zero loader (`libze_loader.so.1`) is 1.27.0 or newer. A loader from the `level-zero` package of oneapi-src/level-zero counts too. If the loader is missing or too old, the script installs `libze1`: from the Ubuntu archive on 26.04, from the pinned PPA snapshot `.deb` on 24.04. If `NPU` is still missing from the OpenVINO device list, install `libze1` as shown in the NPU steps below.
```bash
wget https://raw.githubusercontent.com/ravi9/misc-scripts/refs/heads/main/openvino/gpu-npu-drivers/update-intel-gpu-npu-drivers.sh
bash update-intel-gpu-npu-drivers.sh
# Options: -y (no prompt), --token ghp_xxx (if the GitHub API rate limit is exceeded)
```
---
### Verify Kernel version

```bash
# Check kernel version
uname -a

# Recommended kernel is 6.17.0-20-generic or above and OS is Ubuntu 24.04 LTS
# Install atleast 6.17.0-20-generic kernel if needed
sudo apt install linux-image-6.17.0-20-generic linux-headers-6.17.0-20-generic linux-modules-extra-6.17.0-20-generic
sudo apt install linux-generic-hwe-24.04
sudo reboot

sudo apt update -y
sudo apt upgrade -y
sudo reboot
```
---
### Intel GPU and NPU Drivers Install Script: 

```bash
mkdir ~/gpu-npu-drivers
cd ~/gpu-npu-drivers

sudo apt update -y

sudo apt install ocl-icd-libopencl1 -y
sudo apt install libtbb12 -y
sudo apt install clinfo -y

# GPU driver v26.44.40734.8
mkdir neo
cd neo
wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9+23453_amd64.deb
wget https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9+23453_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-ocloc_26.44.40734.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-opencl-icd_26.44.40734.8-0_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libigdgmm12_22.10.2_amd64.deb
wget https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libze-intel-gpu1_26.44.40734.8-0_amd64.deb

sudo dpkg -i *.deb

sudo apt-get install -f -y  # Fixes missing foundational dependencies

# NPU v1.39.1
cd ~/gpu-npu-drivers
mkdir npu-drivers
cd npu-drivers

sudo dpkg --purge --force-remove-reinstreq intel-driver-compiler-npu intel-fw-npu intel-level-zero-npu intel-level-zero-npu-dbgsym

# Ubuntu 24.04:
wget https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2404.tar.gz
# Ubuntu 26.04 (use this tarball instead):
# wget https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2604.tar.gz
tar -xf linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2*.tar.gz

sudo apt update -y
sudo dpkg -i *.deb

# Level Zero loader (libze1)
# Ubuntu 24.04: with the libze1 from the Ubuntu archive (1.16.1) OpenVINO does not list the NPU. Install 1.27.0 from the PPA snapshot:
wget https://snapshot.ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/20260324T100000Z/pool/main/l/level-zero-loader/libze1_1.27.0-1~24.04~ppa2_amd64.deb
sudo dpkg -i libze1_*.deb

# If dpkg stops with "trying to overwrite ... which is also in package level-zero", you have the
# loader from oneapi-src/level-zero. Check its version: dpkg -l level-zero
# - 1.27.0 or newer: you do not need libze1. Skip this step.
# - older: update or remove the level-zero package, then install libze1 again.
# Do not use --force-overwrite: then two packages own the same loader files.

# Ubuntu 26.04: skip the PPA .deb above. The Ubuntu archive has libze1 1.28.2:
# sudo apt install -y libze1

# If permissions are missing, add your user to the necessary groups:
sudo usermod -aG render,video $USER

# Logout and Login

```
#### Verify Driver versions
```bash
dpkg -l | grep -i intel | grep -E 'igc|opencl|ocloc|igdgmm|level-zero|gpu'
```
Sample Output:
```console
$ dpkg -l | grep -i intel | grep -E 'igc|opencl|ocloc|igdgmm|level-zero|gpu'
ii  intel-igc-core-2                                 2.43.9                                           amd64        Intel(R) Graphics Compiler for OpenCL(TM)
ii  intel-igc-opencl-2                               2.43.9                                           amd64        Intel(R) Graphics Compiler for OpenCL(TM)
ii  intel-level-zero-npu                             1.39.1.20261119-44517102376~ubuntu24.04          amd64        Intel(R) Level Zero Driver for NPU hardware
ii  intel-ocloc                                      26.44.40734.8-0                                  amd64        Tool for managing Intel Compute GPU device binary format
ii  intel-opencl-icd                                 26.44.40734.8-0                                  amd64        Intel graphics compute runtime for OpenCL
ii  libigdgmm12:amd64                                22.10.2                                          amd64        Intel Graphics Memory Management Library -- shared library
ii  libze-intel-gpu1                                 26.44.40734.8-0                                  amd64        Intel(R) Graphics Compute Runtime for oneAPI Level Zero.
```
---
### Validation and Testing:

#### Intel Devices Discovery with OpenVINO
```bash
# sudo apt install python3.12-venv -y

python3 -m venv ov-test-env
source ov-test-env/bin/activate
pip install openvino
python -c "import openvino as ov; print(ov.Core().available_devices)"
# Print with device id and full name
python -c "import openvino as ov; core = ov.Core(); [print(f'Device: {d} - {core.get_property(d, \"FULL_DEVICE_NAME\")}') for d in core.available_devices]"
```
---
#### GPU Verification Methods:
```bash
# Option 1. Verify GPU hardware is detected by the PCI bus
lspci -k | grep -A 3 -Ei "VGA|DISPLAY|3D"

# Option 2. Verify GPU hardware is detected by the PCI bus
# Look for "Kernel driver in use" to ensure it's bound to 'i915' or 'xe'.
lspci -k | grep -A 3 -Ei "VGA|DISPLAY"
# or using the common Intel address 00:02.0
lspci -k -s 00:02.0

# Option 3. Check if Intel Compute Runtime (OpenCL/Level Zero) libraries are installed
dpkg -l | grep -i intel | grep -E 'igc|opencl|ocloc|igdgmm|level-zero'

# Option 4. Confirm the OS has created the GPU render node
# 'renderD128' is typically the node used for hardware acceleration and compute tasks.
ls /dev/dri/render*

# Option 5. Verify OpenCL can see the Intel Graphics hardware. Install: sudo apt install clinfo -y
clinfo -l

# Check if your user has permission to access the GPU (render group)
groups | grep -E "render|video"
```

#### NPU Verification Methods:
```bash
# Option 1. Verify NPU hardware is detected by the PCI bus
lspci -k | grep -A 3 -i "NPU"

# Option 2. Confirm the OS has created the NPU acceleration node
ls /dev/accel/accel*

# Check if your user has permission to access the NPU (accel group)
# Note: On many systems, NPU access requires being in the 'accel' or 'render' group
groups | grep -E "accel|render"
```

---
### Monitoring GPU, NPU utilization

### Using bash script
- Monitor CPU, GPU, NPU, and memory usage with [print_cpu_gpu_npu_util.sh](https://github.com/ravi9/misc-scripts/blob/main/openvino/gpu-npu-drivers/print_cpu_gpu_npu_util.sh).
- The GPU block also shows Xe Cores and EUs when `sudo` works without a password prompt (the script reads the GPU topology from debugfs).
```console
$ bash print_cpu_gpu_npu_util.sh 
 ────────────────────────────────────────────────────────────────────────────────
                               INTEL SYSTEM MONITOR
 ────────────────────────────────────────────────────────────────────────────────
  OS      Ubuntu 24.04.5 LTS             Kernel   7.0.0-31-generic
 ────────────────────────────────────────────────────────────────────────────────
  CPU     Intel(R) Core(TM) Ultra 5 236V
          Cores: 8  •  Threads: 1  •  Max Clock: 4700 MHz  •  L3: 8 MiB (1 instance)

  GPU     Intel(R) Arc(TM) Graphics
          Max Clock: 1850 MHz  •  VRAM: 13.92 GiB

  NPU     Intel Corporation Lunar Lake NPU (rev 04)
          Max Clock: 1950 MHz

  RAM     15 GB
 ────────────────────────────────────────────────────────────────────────────────
  DRIVERS
    OpenCL Compiler intel-igc-core-2 (2.43.9)
    OpenCL Runtime intel-opencl-icd (26.44.40734.8-0)
    Level Zero GPU libze-intel-gpu1 (26.44.40734.8-0)
    Level Zero NPU intel-level-zero-npu (1.39.1.20261119-44517102376~ubuntu24.04)
 ────────────────────────────────────────────────────────────────────────────────

  DEVICE  UTIL     FREQ   AVG UTIL   AVG FREQ
  CPU       1%  574 MHz         1%    654 MHz
  GPU       0%  800 MHz         0%    800 MHz
  NPU       0%    0 MHz         0%      0 MHz

  MEMORY            USED      AVG       PEAK
  NPU             0.1 GB   0.1 GB     0.1 GB
  SYS (15 GB)     4.2 GB   4.2 GB     4.2 GB

 ────────────────────────────────────────────────────────────────────────────────
  Sampling: 1s  •  Samples: 7  •  Elapsed: 00:00:08  •  Start: 2026-12-06 07:41
```

### Using nvtop
```bash
sudo snap install nvtop
sudo snap connect nvtop:hardware-observe
sudo snap connect nvtop:system-observe
sudo nvtop
```

### Using intel_gpu_top
```bash
# Only for older Intel GPUs using  i915 drivers. For recent GPUs using xe drivers use nvtop
sudo apt update && sudo apt install intel-gpu-tools
sudo intel_gpu_top
```

### Using Command line snippets
Paste it directly in the terminal !
- Xe GPU utilization
```bash
# card0 is not guaranteed: pick the first card with the xe sysfs layout.
CARD=""
for c in /sys/class/drm/card*; do
  [[ "$c" =~ /card[0-9]+$ && -f "$c/device/tile0/gt0/gtidle/idle_residency_ms" ]] && { CARD="$c"; break; }
done
IDLE_PATH="$CARD/device/tile0/gt0/gtidle/idle_residency_ms"
FREQ_PATH="$CARD/device/tile0/gt0/freq0/cur_freq"
echo "---------------------------------"
while true; do
  OLD=$(cat "$IDLE_PATH" 2>/dev/null || echo 0)
  sleep 1
  NEW=$(cat "$IDLE_PATH" 2>/dev/null || echo 0)
  # Calc Load: 100% - (Delta_Idle_ms / 1000ms * 100)
  IDLE_PCT=$(( (NEW - OLD) / 10 ))
  LOAD=$(( 100 - IDLE_PCT ))
  [[ $LOAD -lt 0 ]] && LOAD=0
  
  FREQ=$(cat "$FREQ_PATH" 2>/dev/null || echo "N/A")
  read T A < <(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t" "a}' /proc/meminfo)
  USED_GB=$(awk "BEGIN {printf \"%.1f\", ($T - $A)/1024/1024}")
  TOT_GB=$(awk "BEGIN {printf \"%.0f\", $T/1024/1024}")
  printf "\rGPU (xe): %3d%% @ %4s MHz | Sys Mem: %4s GB / %2s GB" "$LOAD" "$FREQ" "$USED_GB" "$TOT_GB"
done
```

- i915 driver - Older Intel GPUs
```bash
# card0 is not guaranteed: pick the first card with the i915 sysfs layout.
CARD=""
for c in /sys/class/drm/card*; do
  [[ "$c" =~ /card[0-9]+$ && -d "$c/engine/rcs0" ]] && { CARD="$c"; break; }
done
BUSY_PATH="$CARD/engine/rcs0/busy_time_ns"
FREQ_PATH="$CARD/gt_cur_freq_mhz"
echo "---------------------------------"
while true; do
  OLD=$(cat "$BUSY_PATH" 2>/dev/null || echo 0)
  sleep 1
  NEW=$(cat "$BUSY_PATH" 2>/dev/null || echo 0)
  # Calc Load: (Delta_ns / 1s_ns) * 100
  LOAD=$(( (NEW - OLD) / 10000000 ))
  
  FREQ=$(cat "$FREQ_PATH" 2>/dev/null || echo "N/A")
  read T A < <(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t" "a}' /proc/meminfo)
  USED_GB=$(awk "BEGIN {printf \"%.1f\", ($T - $A)/1024/1024}")
  TOT_GB=$(awk "BEGIN {printf \"%.0f\", $T/1024/1024}")
  printf "\rGPU (i915): %3d%% @ %4s MHz | Sys Mem: %4s GB / %2s GB" "$LOAD" "$FREQ" "$USED_GB" "$TOT_GB"
done
```

- NPU utilization 
```bash
echo "---------------------------------"
while true; do
  OLD=$(cat /sys/class/accel/accel0/device/npu_busy_time_us)
  sleep 1
  NEW=$(cat /sys/class/accel/accel0/device/npu_busy_time_us)
  LOAD=$(( (NEW - OLD) / 10000 ))
  FREQ=$(cat /sys/class/accel/accel0/device/npu_current_frequency_mhz)
  MEM_GB=$(awk '{printf "%.1f", $1/1024/1024/1024}' /sys/class/accel/accel0/device/npu_memory_utilization)
  read T A < <(awk '/MemTotal/{t=$2} /MemAvailable/{a=$2} END{print t" "a}' /proc/meminfo)
  USED_GB=$(awk "BEGIN {printf \"%.1f\", ($T - $A)/1024/1024}")
  TOT_GB=$(awk "BEGIN {printf \"%.0f\", $T/1024/1024}")
  printf "\rNPU: %3d%% @ %4s MHz (%4s GB) | Sys Mem: %4s GB / %2s GB" "$LOAD" "$FREQ" "$MEM_GB" "$USED_GB" "$TOT_GB"
done
```
