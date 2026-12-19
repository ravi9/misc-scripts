#!/usr/bin/env bash

: <<'USAGE'
wget https://raw.githubusercontent.com/ravi9/misc-scripts/refs/heads/main/openvino/gpu-npu-drivers/update-intel-gpu-npu-drivers.sh
bash update-intel-gpu-npu-drivers.sh
# If GitHub API rate limit exceeded, pass a personal access token as a parameter.
bash update-intel-gpu-npu-drivers.sh --token ghp_xxx
USAGE

set -Eeuo pipefail

readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly CYAN='\033[0;36m'
readonly NC='\033[0m'

TEMP_DIR=""
GITHUB_TOKEN=""
# Level Zero loader (libze_loader.so.1): OpenVINO lists the NPU only with a loader >= LIBZE1_MIN_VERSION.
# The loader comes from the libze1 package, or from the 'level-zero' package of oneapi-src/level-zero.
# The Ubuntu 24.04 archive has libze1 1.16.1, so on 24.04 the script installs this pinned PPA snapshot .deb.
readonly LIBZE1_MIN_VERSION="1.27.0"
readonly LIBZE1_UBUNTU2404_DEB_URL="https://snapshot.ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/20260324T100000Z/pool/main/l/level-zero-loader/libze1_1.27.0-1~24.04~ppa2_amd64.deb"
trap 'cleanup' EXIT INT TERM

log_info()    { echo -e "${GREEN}[INFO]${NC} $*" >&2; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $*" >&2; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
log_step()    { echo -e "${BLUE}[STEP]${NC} $*" >&2; }
log_debug()   { echo -e "${CYAN}[DEBUG]${NC} $*" >&2; }

cleanup() {
    [[ -n "${TEMP_DIR}" && -d "${TEMP_DIR}" ]] && rm -rf "${TEMP_DIR}"
}

# ----------------------------------------------------------------------
# Semantic version comparison (prefix only, up to length of v2)
# returns 0 (true) if v1 >= v2, 1 (false) otherwise
# ----------------------------------------------------------------------
ver_ge() {
    local v1="$1" v2="$2"
    [[ "$v1" == "none" ]] && return 1
    IFS='.' read -ra a1 <<< "$v1"
    IFS='.' read -ra a2 <<< "$v2"
    local max=${#a2[@]}
    for ((i=0; i<max; i++)); do
        local n1=${a1[i]:-0}
        local n2=${a2[i]:-0}
        (( 10#$n1 > 10#$n2 )) && return 0
        (( 10#$n1 < 10#$n2 )) && return 1
    done
    return 0
}

# ----------------------------------------------------------------------
# Get installed version of a package (without epoch/debian/+build suffix)
# A removed (rc) or unconfigured package counts as not installed.
# ----------------------------------------------------------------------
get_installed_version() {
    local pkg="$1"
    local ver
    ver=$(dpkg-query -W -f='${db:Status-Status} ${Version}' "$pkg" 2>/dev/null | sed -n 's/^installed //p' | cut -d':' -f2 | sed 's/[~+-].*//' || true)
    [[ -z "$ver" ]] && echo "none" || echo "$ver"
}

# ----------------------------------------------------------------------
# Call the GitHub API, using GITHUB_TOKEN if set. On failure, detects rate
# limiting specifically and suggests using a token to raise the limit.
# ----------------------------------------------------------------------
github_api_get() {
    local url="$1"
    local auth_args=()
    [[ -n "${GITHUB_TOKEN}" ]] && auth_args=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
    local response http_code body
    response=$(curl -k -sS --retry 3 --retry-delay 1 -w $'\n%{http_code}' "${auth_args[@]}" "$url" 2>/dev/null) || {
        log_error "Failed to reach GitHub API: ${url}"
        return 1
    }
    http_code="${response##*$'\n'}"
    body="${response%$'\n'*}"
    if [[ "$http_code" != "200" ]]; then
        if echo "$body" | grep -qi "rate limit exceeded"; then
            log_error "GitHub API rate limit exceeded."
            log_warn "Set a GitHub personal access token to raise the limit (60/hr -> 5000/hr):"
            log_warn "  bash update-intel-gpu-npu-drivers.sh --token=ghp_xxx"
            log_warn "  Create one at: https://github.com/settings/tokens (no scopes needed for public repos)"
        else
            log_error "GitHub API request failed (HTTP ${http_code}) for ${url}"
        fi
        return 1
    fi
    echo "$body"
}

# ----------------------------------------------------------------------
# From a GitHub release JSON, return a newline-separated list
# of "url|version" for each asset matching a given pattern.
# For .deb files: version is extracted from the filename (after _).
# For tarballs: version is the release tag (passed separately).
# ----------------------------------------------------------------------
parse_assets_with_versions() {
    local response="$1" pattern="$2"
    # Extract tag version (for NPU we'll use this directly)
    local tag
    tag=$(echo "$response" | grep -o '"tag_name": *"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"/\1/')
    tag="${tag#v}"
    # Extract URLs
    local urls
    urls=$(echo "$response" | grep -o '"browser_download_url": *"[^"]*"' | sed 's/.*"\([^"]*\)"/\1/' || true)
    local result=""
    while IFS= read -r url; do
        if [[ "$url" =~ $pattern ]]; then
            local version="$tag"
            # For .deb files, try to extract a more specific version from filename
            if [[ "$url" =~ \.deb$ ]]; then
                local filename=$(basename "$url")
                if [[ "$filename" =~ _([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+) ]]; then
                    version="${BASH_REMATCH[1]}"
                elif [[ "$filename" =~ _([0-9]+\.[0-9]+\.[0-9]+) ]]; then
                    version="${BASH_REMATCH[1]}"
                fi
            fi
            result+="${url}|${version}"$'\n'
        fi
    done <<< "$urls"
    echo "$result"
}

# ----------------------------------------------------------------------
# GPU update check (per package, using asset versions)
# ----------------------------------------------------------------------
check_gpu_updates() {
    log_step "Checking Intel GPU driver versions..."
    local repo="intel/compute-runtime"
    local cr_response assets_with_versions
    cr_response=$(github_api_get "https://api.github.com/repos/${repo}/releases/latest") || return 1
    assets_with_versions=$(parse_assets_with_versions "$cr_response" "\.deb$")

    declare -A pkg_pattern=(
        ["intel-opencl-icd"]="intel-opencl-icd_.*\.deb"
        ["intel-ocloc"]="intel-ocloc_.*\.deb"
        ["libigdgmm12"]="libigdgmm12_.*\.deb"
        ["libze-intel-gpu1"]="libze-intel-gpu1_.*\.deb"
    )
    declare -gA GPU_CR_LATEST
    declare -gA GPU_CR_ASSET
    GPU_CR_UPDATE_NEEDED=false

    for pkg in "${!pkg_pattern[@]}"; do
        local pattern="${pkg_pattern[$pkg]}"
        local match_url=""
        local match_ver=""
        while IFS='|' read -r url ver; do
            if [[ "$url" =~ $pattern ]]; then
                match_url="$url"
                match_ver="$ver"
                break
            fi
        done <<< "$assets_with_versions"
        if [[ -z "$match_url" ]]; then
            log_error "No asset found for $pkg"
            return 1
        fi
        GPU_CR_ASSET["$pkg"]="$match_url"
        GPU_CR_LATEST["$pkg"]="$match_ver"
        local installed=$(get_installed_version "$pkg")
        if [[ "$installed" == "none" ]] || ! ver_ge "$installed" "$match_ver"; then
            GPU_CR_UPDATE_NEEDED=true
        fi
    done

    # IGC (separate repo). A compute-runtime release works with exactly one IGC version
    # and names it in its release notes. The latest IGC release can be newer; with it,
    # dpkg cannot configure the runtime packages.
    local igc_repo="intel/intel-graphics-compiler"
    local igc_tag
    igc_tag=$(echo "$cr_response" | grep -oE 'intel-graphics-compiler/releases/tag/v[0-9]+(\.[0-9]+)+' | head -1 | sed 's|.*/||' || true)
    if [[ -z "$igc_tag" ]]; then
        log_error "The compute-runtime ${GPU_CR_LATEST[intel-opencl-icd]} release notes do not name the IGC version it needs."
        return 1
    fi
    local igc_response igc_assets
    igc_response=$(github_api_get "https://api.github.com/repos/${igc_repo}/releases/tags/${igc_tag}") || return 1
    igc_assets=$(parse_assets_with_versions "$igc_response" "\.deb$")
    declare -A igc_pattern=(
        ["intel-igc-core-2"]="intel-igc-core-2_.*\.deb"
        ["intel-igc-opencl-2"]="intel-igc-opencl-2_.*\.deb"
    )
    declare -gA IGC_REQUIRED
    declare -gA IGC_ASSET
    GPU_IGC_UPDATE_NEEDED=false

    for pkg in "${!igc_pattern[@]}"; do
        local pattern="${igc_pattern[$pkg]}"
        local match_url=""
        local match_ver=""
        while IFS='|' read -r url ver; do
            if [[ "$url" =~ $pattern ]]; then
                match_url="$url"
                match_ver="$ver"
                break
            fi
        done <<< "$igc_assets"
        if [[ -z "$match_url" ]]; then
            log_error "No asset found for $pkg"
            return 1
        fi
        IGC_ASSET["$pkg"]="$match_url"
        IGC_REQUIRED["$pkg"]="$match_ver"
        local installed=$(get_installed_version "$pkg")
        # Exact match: a newer IGC is as wrong as an older one.
        if [[ "$installed" != "$match_ver" ]]; then
            GPU_IGC_UPDATE_NEEDED=true
        fi
    done
}

# ----------------------------------------------------------------------
# NPU update check (using tarball asset and release tag version)
# ----------------------------------------------------------------------
check_npu_updates() {
    log_step "Checking Intel NPU driver versions..."
    local repo="intel/linux-npu-driver"
    local api_url="https://api.github.com/repos/${repo}/releases/latest"
    local response
    response=$(github_api_get "$api_url") || return 1
    local tag
    tag=$(echo "$response" | grep -o '"tag_name": *"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"/\1/')
    tag="${tag#v}"
    NPU_LATEST="$tag"

    # Tarball asset tag follows the Ubuntu release: 24.04 -> ubuntu2404, 26.04 -> ubuntu2604
    local os_tag
    os_tag="ubuntu$( . /etc/os-release 2>/dev/null ; echo "${VERSION_ID:-}" | tr -d '.' )"
    local tarball_urls tarball_url
    tarball_urls=$(echo "$response" | grep -o '"browser_download_url": *"[^"]*"' | sed 's/.*"\([^"]*\)"/\1/' || true)
    tarball_url=$(echo "$tarball_urls" | grep -E "${os_tag}.*\.tar\.gz" | head -1 || true)
    if [[ -z "$tarball_url" && "$os_tag" != "ubuntu2404" ]]; then
        log_warn "No NPU tarball found for '${os_tag}'; falling back to the ubuntu2404 tarball."
        tarball_url=$(echo "$tarball_urls" | grep -E "ubuntu2404.*\.tar\.gz" | head -1 || true)
    fi
    if [[ -z "$tarball_url" ]]; then
        log_error "No Ubuntu tarball found for NPU (expected filename containing '${os_tag}.tar.gz' or 'ubuntu2404.tar.gz')"
        return 1
    fi
    NPU_ASSET_URL="$tarball_url"

    local pkg="intel-level-zero-npu"
    local installed=$(get_installed_version "$pkg")
    if [[ "$installed" == "none" ]] || ! ver_ge "$installed" "$NPU_LATEST"; then
        NPU_UPDATE_NEEDED=true
    else
        NPU_UPDATE_NEEDED=false
    fi
}

# ----------------------------------------------------------------------
# Print compact version summary (like original)
# ----------------------------------------------------------------------
print_summary() {
    echo -e "\n${CYAN}========== Version Summary ==========${NC}"
    echo -e "${BLUE}GPU Compute Runtime (intel-opencl-icd, ocloc, libigdgmm12, libze-intel-gpu1):${NC}"
    local cr_cur=()
    for pkg in intel-opencl-icd intel-ocloc libigdgmm12 libze-intel-gpu1; do
        cr_cur+=("$(get_installed_version "$pkg")")
    done
    echo "  Current versions: ${cr_cur[*]}"
    echo "  Latest:           ${GPU_CR_LATEST[intel-opencl-icd]} (runtime version)"
    echo "  Update needed:    ${GPU_CR_UPDATE_NEEDED}"

    echo -e "\n${BLUE}Intel Graphics Compiler (igc-core-2, igc-opencl-2):${NC}"
    local igc_cur=()
    for pkg in intel-igc-core-2 intel-igc-opencl-2; do
        igc_cur+=("$(get_installed_version "$pkg")")
    done
    echo "  Current versions: ${igc_cur[*]}"
    echo "  Required:         ${IGC_REQUIRED[intel-igc-core-2]} (IGC version for compute-runtime ${GPU_CR_LATEST[intel-opencl-icd]})"
    echo "  Update needed:    ${GPU_IGC_UPDATE_NEEDED}"

    echo -e "\n${BLUE}NPU Driver (intel-level-zero-npu):${NC}"
    echo "  Current version:  $(get_installed_version intel-level-zero-npu)"
    echo "  Latest:           ${NPU_LATEST}"
    echo "  Update needed:    ${NPU_UPDATE_NEEDED}"
    echo -e "${CYAN}=======================================${NC}\n"
}

# ----------------------------------------------------------------------
# Install .deb files from URLs
# ----------------------------------------------------------------------
install_debs_from_urls() {
    local urls=("$@")
    local deb_files=()
    for url in "${urls[@]}"; do
        local filename=$(basename "$url")
        local dest="${TEMP_DIR}/${filename}"
        log_info "Downloading ${filename} ..."
        curl -k -sSfL --retry 3 --retry-delay 1 -o "$dest" "$url" || return 1
        deb_files+=("$dest")
    done
    [[ ${#deb_files[@]} -eq 0 ]] && return 0
    log_info "Installing ${#deb_files[@]} package(s) with dpkg..."
    # --no-remove: apt must add missing dependencies, not remove a driver to fix them.
    sudo dpkg -i "${deb_files[@]}" || sudo apt-get install -f -y --no-remove
}

# ----------------------------------------------------------------------
# Perform GPU update
# ----------------------------------------------------------------------
perform_gpu_update() {
    log_step "Updating Intel GPU drivers..."
    [[ "$GPU_IGC_UPDATE_NEEDED" != "true" && "$GPU_CR_UPDATE_NEEDED" != "true" ]] && { log_info "GPU drivers already up to date."; return 0; }

    # Install IGC and the compute-runtime packages in one dpkg call. The runtime needs
    # exactly its IGC version, so an IGC change alone breaks the installed runtime.
    local urls=()
    for pkg in intel-igc-core-2 intel-igc-opencl-2; do
        urls+=("${IGC_ASSET[$pkg]}")
    done
    for pkg in intel-opencl-icd intel-ocloc libigdgmm12 libze-intel-gpu1; do
        urls+=("${GPU_CR_ASSET[$pkg]}")
    done
    install_debs_from_urls "${urls[@]}" || return 1
}

# ----------------------------------------------------------------------
# Version of the Level Zero loader that the dynamic linker uses, from the
# real file name (libze_loader.so.1.28.2 -> 1.28.2). It does not matter
# which package owns the file.
# ----------------------------------------------------------------------
get_ze_loader_version() {
    local lib ver
    lib=$(/sbin/ldconfig -p 2>/dev/null | awk '$1 == "libze_loader.so.1" && /x86-64/ {print $NF; exit}' || true)
    [[ -n "$lib" ]] || { echo "none"; return 0; }
    ver=$(readlink -f "$lib" || true)
    ver="${ver##*.so.}"
    [[ "$ver" =~ ^[0-9]+(\.[0-9]+)+$ ]] && echo "$ver" || echo "none"
}

# ----------------------------------------------------------------------
# Make sure a Level Zero loader new enough for the NPU is installed
# ----------------------------------------------------------------------
ensure_ze_loader() {
    local installed
    installed=$(get_ze_loader_version)
    if ver_ge "$installed" "$LIBZE1_MIN_VERSION"; then
        log_info "Level Zero loader ${installed} is already installed (>= ${LIBZE1_MIN_VERSION})."
        return 0
    fi

    # Version that apt would install (without epoch/debian/+build suffix)
    local candidate
    candidate=$(LC_ALL=C apt-cache policy libze1 2>/dev/null | sed -n 's/^ *Candidate: *//p' | cut -d':' -f2 | sed 's/[~+-].*//' || true)
    [[ "$candidate" =~ ^[0-9] ]] || candidate="none"

    if ver_ge "$candidate" "$LIBZE1_MIN_VERSION"; then
        log_info "Installing libze1 ${candidate} from the Ubuntu archive ..."
        sudo apt-get install -y --no-remove libze1 || return 1
    elif grep -q '^VERSION_ID="24.04"' /etc/os-release 2>/dev/null; then
        local filename
        filename=$(basename "$LIBZE1_UBUNTU2404_DEB_URL")
        local dest="${TEMP_DIR}/${filename}"
        log_info "Downloading ${filename} ..."
        curl -k -sSfL --retry 3 --retry-delay 1 -o "$dest" "$LIBZE1_UBUNTU2404_DEB_URL" || return 1
        # No --force-overwrite: if another package owns the loader files, do not replace them.
        if ! sudo dpkg -i "$dest"; then
            log_error "Could not install ${filename}. If another package owns the loader files (for example 'level-zero'), update or remove that package, then run again."
            return 1
        fi
    else
        log_warn "No Level Zero loader >= ${LIBZE1_MIN_VERSION} found for this Ubuntu release (installed: ${installed}, apt candidate libze1: ${candidate})."
        log_warn "OpenVINO may not list the NPU until you install libze1 >= ${LIBZE1_MIN_VERSION}."
    fi
}

# ----------------------------------------------------------------------
# Perform NPU update
# ----------------------------------------------------------------------
perform_npu_update() {
    log_step "Updating Intel NPU driver..."
    [[ "$NPU_UPDATE_NEEDED" != "true" ]] && { log_info "NPU driver already up to date."; return 0; }
    log_info "Downloading NPU tarball (${NPU_LATEST}) ..."
    local tarball="${TEMP_DIR}/npu_driver.tar.gz"
    curl -k -sSfL --retry 3 --retry-delay 1 -o "$tarball" "${NPU_ASSET_URL}" || return 1
    local extract_dir="${TEMP_DIR}/npu_extract"
    mkdir -p "$extract_dir"
    tar -xzf "$tarball" -C "$extract_dir" || return 1
    mapfile -t debs < <(find "$extract_dir" -name '*.deb' -type f)
    [[ ${#debs[@]} -eq 0 ]] && { log_error "No .deb files in NPU tarball"; return 1; }
    sudo dpkg --purge --force-remove-reinstreq intel-driver-compiler-npu intel-fw-npu intel-level-zero-npu 2>/dev/null || true
    sudo dpkg -i "${debs[@]}" || sudo apt-get install -f -y --no-remove || return 1
    ensure_ze_loader || return 1
}

# ----------------------------------------------------------------------
# Fail if a driver package is not fully installed after the update
# ----------------------------------------------------------------------
verify_packages_installed() {
    local missing=()
    for pkg in intel-igc-core-2 intel-igc-opencl-2 intel-opencl-icd intel-ocloc libigdgmm12 \
               libze-intel-gpu1 intel-level-zero-npu; do
        [[ "$(get_installed_version "$pkg")" != "none" ]] || missing+=("$pkg")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        log_error "Not installed after the update: ${missing[*]}"
        return 1
    fi
}

# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------
validate_installation() {
    log_step "Validating driver installation..."
    echo -e "${BLUE}--- Installed Intel packages ---${NC}"
    dpkg -l | grep -i intel | grep -E 'igc|opencl|ocloc|igdgmm|level-zero|gpu' || echo "None found."
    echo -e "${BLUE}--- OpenCL platforms ---${NC}"
    command -v clinfo &>/dev/null && clinfo -l || echo "clinfo not installed."
    echo -e "${BLUE}--- GPU render nodes ---${NC}"
    ls -l /dev/dri/render* 2>/dev/null || echo "None."
    echo -e "${BLUE}--- NPU acceleration nodes ---${NC}"
    ls -l /dev/accel/accel* 2>/dev/null || echo "None."
    echo -e "${BLUE}--- Group memberships (render, video) ---${NC}"
    groups | grep -E "render|video" || echo "User not in render/video groups."
    if command -v python3 &>/dev/null && python3 -c "import openvino" &>/dev/null; then
        echo -e "${BLUE}--- OpenVINO available devices ---${NC}"
        python3 -c "import openvino as ov; print('Devices:', ov.Core().available_devices)"
    fi
}

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
main() {
    local AUTO_YES=false
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -y|--yes) AUTO_YES=true ;;
            -t|--token)
                [[ $# -ge 2 ]] || { log_error "Option $1 requires a value: $1 ghp_xxx"; exit 1; }
                GITHUB_TOKEN="$2"; shift ;;
            --token=*) GITHUB_TOKEN="${1#*=}" ;;
            *) log_error "Unknown option: $1"; exit 1 ;;
        esac
        shift
    done

    log_info "Intel GPU/NPU Driver Auto-Updater started."
    
    if ! grep -qE "Ubuntu (24|26)\.04" /etc/os-release; then
        log_warn "This script is validated on Ubuntu 24.04 and 26.04. Detected OS: $(grep 'PRETTY_NAME' /etc/os-release | cut -d '=' -f2 | tr -d '\"')."
    fi

    TEMP_DIR=$(mktemp -d)
    log_debug "Using temporary directory: ${TEMP_DIR}"

    check_gpu_updates || exit 1
    check_npu_updates || exit 1
    print_summary

    local updates_available=false
    if [[ "$GPU_CR_UPDATE_NEEDED" == "true" || "$GPU_IGC_UPDATE_NEEDED" == "true" || "$NPU_UPDATE_NEEDED" == "true" ]]; then
        updates_available=true
    fi

    # No Intel GPU/NPU drivers installed: treat as a fresh install and ask first.
    local any_intel_pkg_present=false
    for pkg in intel-opencl-icd intel-ocloc libigdgmm12 libze-intel-gpu1 \
               intel-igc-core-2 intel-igc-opencl-2 intel-level-zero-npu; do
        if dpkg-query -W "$pkg" >/dev/null 2>&1; then
            any_intel_pkg_present=true
            break
        fi
    done

    if [[ "$any_intel_pkg_present" == false ]]; then
        if [[ "$AUTO_YES" == false ]]; then
            read -p "Intel GPU/NPU drivers not found. Do you want to install them now? (y/N) " -n 1 -r
            echo
            [[ ! $REPLY =~ ^[Yy]$ ]] && { log_info "Install cancelled."; exit 0; }
        fi
        log_info "No drivers detected; proceeding with fresh installation."
    elif [[ "$updates_available" == "true" ]]; then
        if [[ "$AUTO_YES" == false ]]; then
            read -p "Driver updates are available. Do you want to update now? (y/N) " -n 1 -r
            echo
            [[ ! $REPLY =~ ^[Yy]$ ]] && { log_info "Update cancelled."; exit 0; }
        fi
    else
        log_info "All drivers are already up to date. Exiting."
        exit 0
    fi

    sudo apt update -y
    sudo apt install -y curl wget dpkg clinfo 2>/dev/null || true

    for grp in render video; do
        if ! groups | grep -q "\b${grp}\b"; then
            sudo usermod -aG "${grp}" "$USER"
            log_warn "Added user to group '${grp}' – changes take effect next login."
        fi
    done

    perform_gpu_update || { log_error "GPU update failed"; exit 1; }
    perform_npu_update || { log_error "NPU update failed"; exit 1; }
    sudo apt-get install -f -y --no-remove

    validate_installation
    verify_packages_installed || { log_error "The driver update is not complete. See the dpkg/apt messages above."; exit 1; }
    log_info "All operations completed successfully."
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi
