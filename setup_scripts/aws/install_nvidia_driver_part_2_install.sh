#!/usr/bin/env bash
# Part 2 — NVIDIA GRID Driver Install (Ubuntu/Debian), using official AWS CLI installer (no apt awscli).
# Assumes Part 1 was completed and you're already on the updated kernel.
# Remember to set AWS access key or IAM role with S3 read access in order to read public s3 bucket with nvidia drivers.

set -euo pipefail

AWS_BUCKET="s3://ec2-linux-nvidia-drivers/latest/"
GRUB_ARG="rdblacklist=nouveau"
BLACKLIST_FILE="/etc/modprobe.d/blacklist.conf"
KMS_FILE="/etc/modprobe.d/nouveau-kms.conf"
GRUB_DEFAULT="/etc/default/grub"

# sudo helper
if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi

log()  { printf "\n==> %s\n" "$*"; }
warn() { printf "\n[WARN] %s\n" "$*" >&2; }
have_cmd(){ command -v "$1" >/dev/null 2>&1; }
nouveau_loaded(){ lsmod | grep -qi '^nouveau'; }

# 1) Prereqs to build the NVIDIA kernel module + tools for AWS CLI install
log "Installing kernel headers/tools and unzip/curl…"
$SUDO apt-get update -y
$SUDO apt-get install -y \
  "linux-headers-$(uname -r)" \
  "linux-modules-extra-$(uname -r)" \
  build-essential dkms unzip curl

# 2) Blacklist nouveau (no stray backslashes)
log "Blacklisting nouveau (future boots) …"
$SUDO tee -a "$BLACKLIST_FILE" >/dev/null <<'EOF'
blacklist vga16fb
blacklist nouveau
blacklist rivafb
blacklist nvidiafb
blacklist rivatv
EOF
echo 'options nouveau modeset=0' | $SUDO tee "$KMS_FILE" >/dev/null

# 3) Ensure GRUB has rdblacklist=nouveau (simple replace-or-append, your original one-liner)
log "Ensuring GRUB_CMDLINE_LINUX has '$GRUB_ARG' …"
if grep -q '^GRUB_CMDLINE_LINUX=' "$GRUB_DEFAULT"; then
  $SUDO sed -i 's/^GRUB_CMDLINE_LINUX=.*/GRUB_CMDLINE_LINUX="rdblacklist=nouveau"/' "$GRUB_DEFAULT"
else
  echo 'GRUB_CMDLINE_LINUX="rdblacklist=nouveau"' | $SUDO tee -a "$GRUB_DEFAULT" >/dev/null
fi

# Update boot artifacts (takes effect on next boot if/when you reboot)
log "Updating initramfs and GRUB (no reboot triggered) …"
$SUDO update-initramfs -u
$SUDO update-grub

# 4) Try to unload nouveau live (best effort; OK if it fails)
if nouveau_loaded; then
  log "Attempting to unload 'nouveau' live …"
  $SUDO modprobe -r nouveau || warn "Could not unload 'nouveau' live. The NVIDIA installer may require a reboot."
fi

# 5) Install AWS CLI v2 via official installer if not present
if ! have_cmd aws; then
  log "Installing AWS CLI v2 via official installer …"
  workdir="$(mktemp -d)"
  trap 'rm -rf "$workdir"' EXIT
  (
    cd "$workdir"
    curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o awscliv2.zip
    unzip -q awscliv2.zip
    # Standard system-wide install path:
    $SUDO ./aws/install -i /usr/local/aws-cli -b /usr/local/bin
  )
  # Verify availability
  if ! have_cmd aws; then
    warn "AWS CLI installation appears to have failed or isn't in PATH."
    exit 2
  fi
fi

# 6) Download and run the NVIDIA GRID installer
log "Downloading NVIDIA GRID driver from ${AWS_BUCKET} …"
aws s3 cp --recursive "$AWS_BUCKET" .

log "Running NVIDIA installer …"
chmod +x NVIDIA-Linux-x86_64*.run
$SUDO /bin/sh ./NVIDIA-Linux-x86_64*.run

# 7) Verify
if have_cmd nvidia-smi; then
  log "nvidia-smi (first 10 lines):"
  nvidia-smi -q | head || true
else
  warn "nvidia-smi not found or driver not loaded yet. If Secure Boot is enabled or nouveau couldn’t unload, a reboot may be required."
fi

log "Part 2 complete."
