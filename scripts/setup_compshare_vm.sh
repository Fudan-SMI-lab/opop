#!/usr/bin/env bash
# Idempotent 1-command provisioning script for a fresh Compshare (优云智算)
# Ubuntu 22.04 KVM VM (e.g., 2x RTX 4090, CUDA 12.8 driver).
# Zero secrets are stored in this file; configure OpenCode API keys separately.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/Fudan-SMI-lab/opop.git}"
REPO_BRANCH="${REPO_BRANCH:-v8}"
WORKDIR="${WORKDIR:-$HOME/opop-v8}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/v8}"
CUDA_HOME_DIR="${CUDA_HOME_DIR:-/usr/local/cuda-12.8}"

echo "[1/6] Configuring non-root GPU PMU & Linux perf permissions..."
sudo tee /etc/modprobe.d/nvidia-profiling.conf >/dev/null <<'EOF'
options nvidia NVreg_RestrictProfilingToAdminUsers=0
EOF
sudo tee /etc/sysctl.d/99-profiling.conf >/dev/null <<'EOF'
kernel.perf_event_paranoid = 1
kernel.kptr_restrict = 0
EOF
sudo sysctl --system >/dev/null
sudo update-initramfs -u >/dev/null 2>&1 || true

echo "[2/6] Checking system profiling tools & CUDA PATH..."
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential git curl ripgrep jq tmux ninja-build >/dev/null

if [ -d "$CUDA_HOME_DIR/bin" ]; then
  sudo tee /etc/profile.d/cuda-path.sh >/dev/null <<EOF
export CUDA_HOME="$CUDA_HOME_DIR"
export PATH="$CUDA_HOME_DIR/bin:\$HOME/.local/bin:\$HOME/.opencode/bin:\$PATH"
EOF
  export PATH="$CUDA_HOME_DIR/bin:$HOME/.local/bin:$HOME/.opencode/bin:$PATH"
fi

echo "[3/6] Installing uv and Python 3.12 venv ($VENV_DIR)..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -d "$VENV_DIR" ]; then
  uv venv "$VENV_DIR" --python 3.12
fi

echo "[4/6] Installing pinned PyTorch cu128 + project dependencies..."
uv pip install --python "$VENV_DIR/bin/python" \
  --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128 \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match \
  "torch==2.11.0+cu128"
uv pip install --python "$VENV_DIR/bin/python" \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "pydantic>=2.7" "optuna~=4.9" "httpx>=0.27" "pyyaml>=6.0" "pytest>=8.0" \
  "psutil" "numpy" "scipy" "transformers" "accelerate" "jsonschema" "ninja"

echo "[5/6] Cloning/updating KernelCompass $REPO_BRANCH and installing editable..."
if [ ! -d "$WORKDIR/.git" ]; then
  git clone -b "$REPO_BRANCH" --single-branch "$REPO_URL" "$WORKDIR"
else
  git -C "$WORKDIR" fetch origin "$REPO_BRANCH"
  git -C "$WORKDIR" checkout "$REPO_BRANCH"
  git -C "$WORKDIR" pull --ff-only origin "$REPO_BRANCH"
fi
uv pip install --python "$VENV_DIR/bin/python" --no-deps -e "$WORKDIR"

echo "[6/6] Installing Node 22 + OpenCode V1 (opencode-ai@1.19.2) & verifying hardware stack..."
if [ ! -x "$HOME/.local/node/bin/node" ]; then
  mkdir -p "$HOME/.local"
  curl -fsSL https://npmmirror.com/mirrors/node/v22.14.0/node-v22.14.0-linux-x64.tar.xz -o /tmp/node22.tar.xz
  tar -xf /tmp/node22.tar.xz -C "$HOME/.local"
  mv "$HOME/.local/node-v22.14.0-linux-x64" "$HOME/.local/node"
  rm -f /tmp/node22.tar.xz
fi
export PATH="$HOME/.local/node/bin:$HOME/.local/bin:$HOME/.opencode/bin:$PATH"
if ! command -v opencode >/dev/null 2>&1 || [[ "$(opencode --version 2>/dev/null || true)" != 1.* ]]; then
  npm --registry=https://registry.npmmirror.com install -g opencode-ai@1.19.2
  mkdir -p "$HOME/.opencode/bin"
  ln -sf "$HOME/.local/node/bin/opencode" "$HOME/.opencode/bin/opencode"
fi

echo "=== Verification Summary ==="
nvidia-smi --query-gpu=index,name,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
grep -H "RmProfilingAdminOnly" /proc/driver/nvidia/params || true
"$VENV_DIR/bin/python" -c "import torch, triton, kernel_optimizer; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpus:', torch.cuda.device_count(), 'nccl:', torch.cuda.nccl.version(), 'triton:', triton.__version__)"
which nsys ncu nvcc cuobjdump opencode || true
echo "NOTE: If RmProfilingAdminOnly is still 1, run 'sudo reboot' once to activate non-root PMU counters."
