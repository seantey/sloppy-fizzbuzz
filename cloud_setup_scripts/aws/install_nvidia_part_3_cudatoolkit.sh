#!/usr/bin/env bash
set -euo pipefail

# Minimal fix for: "could not select device driver "" with capabilities: [[gpu]]"
# Ubuntu (Noble/24.04 and similar). No app containers started here.

log(){ printf "\n\033[1;32m[+] %s\033[0m\n" "$*"; }
warn(){ printf "\n\033[1;33m[!] %s\033[0m\n" "$*"; }
die(){ printf "\n\033[1;31m[x] %s\033[0m\n" "$*"; exit 1; }
need(){ command -v "$1" >/dev/null 2>&1; }

# --- Preflight ---
if [[ $EUID -ne 0 ]]; then SUDO="sudo"; else SUDO=""; fi
. /etc/os-release || die "Cannot read /etc/os-release"
[[ "${ID}" = "ubuntu" ]] || die "This script targets Ubuntu (found: ${ID})."

# Ensure host driver present
need nvidia-smi || die "Host NVIDIA driver not found (nvidia-smi missing). Install the driver first."

# Ensure curl/gnupg available
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends curl gnupg2 ca-certificates

# --- Add NVIDIA Container Toolkit APT repo & install ---
log "Adding NVIDIA Container Toolkit APT repo"
$SUDO mkdir -p /usr/share/keyrings
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | $SUDO gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

log "Installing nvidia-container-toolkit"
$SUDO apt-get update -y
$SUDO apt-get install -y nvidia-container-toolkit

# --- Configure Docker runtime & restart daemon ---
log "Configuring Docker to use NVIDIA runtime"
$SUDO nvidia-ctk runtime configure --runtime=docker

log "Restarting Docker"
$SUDO systemctl restart docker

# --- Verification (official sample workload) ---
log "Verifying GPU access inside Docker"
if ! docker run --rm --gpus all ubuntu nvidia-smi >/dev/null 2>&1; then
  warn "Retrying with explicit --runtime=nvidia"
  docker run --rm --runtime=nvidia --gpus all ubuntu nvidia-smi \
    || die "GPU not accessible inside Docker. Check 'docker info' runtimes and /etc/docker/daemon.json."
fi

log "Success: Docker can access the GPU."
