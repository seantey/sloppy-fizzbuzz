#!/usr/bin/env bash
# ============================================================
# Docker Engine Installation Script for Ubuntu 24.04+ (Noble)
# Source: https://docs.docker.com/engine/install/ubuntu/
# ============================================================

set -e  # Exit immediately on error
set -o pipefail

echo "=== 🧹 Removing older Docker versions (if any)..."
sudo apt-get remove -y docker docker-engine docker.io containerd runc || true

echo "=== 📦 Updating apt and installing prerequisites..."
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg lsb-release

echo "=== 🔐 Adding Docker’s official GPG key..."
sudo install -m 0755 -d /etc/apt/keyrings
if [ ! -f /etc/apt/keyrings/docker.gpg ]; then
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
fi
sudo chmod a+r /etc/apt/keyrings/docker.gpg

echo "=== 🧭 Setting up the Docker apt repository..."
UBUNTU_CODENAME=$(. /etc/os-release && echo "$VERSION_CODENAME")
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME} stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

echo "=== 🧰 Installing Docker Engine, CLI, and related components..."
sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

echo "=== 🚀 Enabling and starting Docker service..."
sudo systemctl enable docker
sudo systemctl start docker

echo "=== 🔍 Verifying Docker installation..."
if sudo docker run --rm hello-world >/dev/null 2>&1; then
  echo "✅ Docker is installed and working correctly!"
else
  echo "⚠️ Docker installation completed, but test failed. Try running: sudo docker run hello-world"
fi

echo "=== 👤 Adding current user to the 'docker' group (optional)..."
sudo usermod -aG docker $USER

echo "============================================================"
echo "✅ Docker installation complete!"
echo "ℹ️ Log out and back in (or run 'newgrp docker') to use Docker without sudo."
echo "============================================================"
