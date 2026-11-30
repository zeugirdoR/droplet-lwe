#!/usr/bin/env bash
# Phase-1 Environment Bootstrap for System76 Pop!_OS (RTX 4070 + 24-core i9-14900HX)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== 1. System76 Hardware & NVIDIA Driver Check ==="
lscpu | grep -E "Model name|CPU\(s\):" || true
free -h
nvidia-smi

echo "=== 2. Installing System Build, Lattice-Reduction & NVIDIA UVM Tools (apt) ==="
sudo apt update
sudo apt install -y \
  nvidia-modprobe \
  build-essential cmake pkg-config git curl \
  libgmp-dev libmpfr-dev libfplll-dev fplll-tools \
  libflint-dev libeigen3-dev libopenblas-dev liblapack-dev \
  python3-venv python3-dev

echo "=== 3. Activating NVIDIA Unified Memory (nvidia_uvm) for PyTorch/JAX CUDA ==="
sudo modprobe nvidia_uvm
nvidia-modprobe -u -c=0 || true
lsmod | grep nvidia

echo "=== 4. Building 'flatter' Fast Lattice Reducer (Ryan & Heninger, CRYPTO 2023) ==="
mkdir -p "$ROOT_DIR/bin"
if [ ! -x "$ROOT_DIR/bin/flatter" ]; then
  TMP_FLATTER="$(mktemp -d)"
  if git clone --depth 1 https://github.com/keeganryan/flatter.git "$TMP_FLATTER/flatter"; then
    cmake -S "$TMP_FLATTER/flatter" -B "$TMP_FLATTER/build" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$ROOT_DIR/.local_flatter" \
      -DCMAKE_INSTALL_RPATH="$ROOT_DIR/.local_flatter/lib" && \
    cmake --build "$TMP_FLATTER/build" -j"$(nproc)" && \
    cmake --install "$TMP_FLATTER/build" && \
    ln -sf "$ROOT_DIR/.local_flatter/bin/flatter" "$ROOT_DIR/bin/flatter" || \
    echo "WARNING: Optional flatter build failed; falling back to native fplll BKZ-2.0."
  fi
  rm -rf "$TMP_FLATTER"
fi

echo "=== 5. Ensuring Rust Toolchain (rustup) ==="
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version
cargo --version

echo "=== 6. Creating Python Virtual Environment (.venv) Reusing Installed CUDA Packages ==="
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip
pip install google-genai

echo "=== 7. Compiling Local Rust & C++ Lattice/Zeta Binaries ==="
rustc --edition 2021 -O smoke_a_lll.rs -o smoke_a_lll
rustc --edition 2021 -O smoke_b2_zeta.rs -o smoke_b2_zeta

echo "=== 8. Final Verification: RTX 4070 CUDA + fplll + flatter ==="
fplll --version || which fplll
if [ -x "$ROOT_DIR/bin/flatter" ]; then
  echo "flatter binary ready at: $ROOT_DIR/bin/flatter"
fi
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA still unavailable!'; print('SUCCESS! PyTorch CUDA active on:', torch.cuda.get_device_name(0))"

echo "=== Setup Complete! Ready for Phase-1A Scaled Droplet-LWE Campaign ==="
