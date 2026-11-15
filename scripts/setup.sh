#!/usr/bin/env bash
# Bootstrap the pinned CUDA/SGLang environment on a Linux NVIDIA GPU host.

set -euo pipefail

# Candidate processes use an unprivileged UID under the Landlock fallback.
# Keep setup-created runtimes traversable regardless of the caller's umask.
umask 022

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd -P)"
VENV="$REPO_ROOT/.venv"
CONFIG="$REPO_ROOT/configs/train_rl.json"
INSTALL_SYSTEM_PACKAGES=1

usage() {
  cat <<'EOF'
Usage: bash scripts/setup.sh [options]

Options:
  --venv PATH                Virtual-environment path (default: .venv)
  --config PATH              Config used for the sandbox check
  --skip-system-packages     Do not install missing host packages
  -h, --help                 Show this help

The script installs missing host tools when a supported package manager and
root/sudo are available, installs uv, builds the locked Python 3.12/CUDA 13
environment, validates CUDA and fused kernels, and tests candidate isolation.

Provider notes:
  RunPod checkouts must live under /workspace (or RL_OBF_PERSISTENT_ROOT).
  On RunPod, caches and temporary CUDA objects stay on persistent storage.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      [[ $# -ge 2 ]] || { echo "ERROR: --venv requires a path" >&2; exit 2; }
      VENV="$2"
      shift 2
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "ERROR: --config requires a path" >&2; exit 2; }
      CONFIG="$2"
      shift 2
      ;;
    --skip-system-packages)
      INSTALL_SYSTEM_PACKAGES=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$VENV" != /* ]]; then
  VENV="$REPO_ROOT/$VENV"
fi
if [[ "$CONFIG" != /* ]]; then
  CONFIG="$REPO_ROOT/$CONFIG"
fi

if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
  RUNPOD_PERSISTENT_ROOT="${RL_OBF_PERSISTENT_ROOT:-/workspace}"
  if [[ ! -d "$RUNPOD_PERSISTENT_ROOT" ]]; then
    echo "ERROR: RunPod persistent root does not exist: $RUNPOD_PERSISTENT_ROOT" >&2
    echo "       Mount storage there or set RL_OBF_PERSISTENT_ROOT." >&2
    exit 1
  fi
  RUNPOD_PERSISTENT_ROOT="$(cd "$RUNPOD_PERSISTENT_ROOT" && pwd -P)"
  case "$REPO_ROOT/" in
    "$RUNPOD_PERSISTENT_ROOT/"*) ;;
    *)
      echo "ERROR: this RunPod checkout is on ephemeral container storage:" >&2
      echo "       $REPO_ROOT" >&2
      echo "       Clone the repository under $RUNPOD_PERSISTENT_ROOT and rerun setup." >&2
      exit 1
      ;;
  esac
fi

# Provider /tmp partitions are often much smaller than persistent storage. Keep
# uv's Python installation, package cache, and CUDA build objects with the repo.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$REPO_ROOT/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$REPO_ROOT/.cache/uv-python}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$REPO_ROOT/.cache/torch-extensions}"
if [[ -n "${RL_OBF_SETUP_TMP_ROOT:-}" ]]; then
  SETUP_TMP_ROOT="$RL_OBF_SETUP_TMP_ROOT"
elif [[ -n "${RUNPOD_POD_ID:-}" ]]; then
  SETUP_TMP_ROOT="$REPO_ROOT/artifacts/setup_tmp"
else
  SYSTEM_TMP_ROOT="${TMPDIR:-/tmp}"
  SYSTEM_TMP_FREE_KB=0
  if [[ -d "$SYSTEM_TMP_ROOT" && -w "$SYSTEM_TMP_ROOT" ]]; then
    SYSTEM_TMP_FREE_KB="$(df -Pk "$SYSTEM_TMP_ROOT" | awk 'NR == 2 {print $4}')"
  fi
  if [[ "$SYSTEM_TMP_FREE_KB" -ge $((16 * 1024 * 1024)) ]]; then
    SETUP_TMP_ROOT="$SYSTEM_TMP_ROOT/rl_obfuscation_setup"
  else
    SETUP_TMP_ROOT="$REPO_ROOT/artifacts/setup_tmp"
  fi
fi
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TORCH_EXTENSIONS_DIR" \
  "$SETUP_TMP_ROOT"
SETUP_TMPDIR="$(mktemp -d "$SETUP_TMP_ROOT/setup.XXXXXX")"
cleanup_setup() {
  if [[ -n "${SETUP_TMPDIR:-}" && -d "$SETUP_TMPDIR" ]]; then
    rm -rf -- "$SETUP_TMPDIR"
  fi
}
trap cleanup_setup EXIT
export TMPDIR="$SETUP_TMPDIR"

[[ -f "$CONFIG" ]] || { echo "ERROR: config does not exist: $CONFIG" >&2; exit 1; }
[[ -f requirements-sglang.txt ]] || {
  echo "ERROR: missing requirements-sglang.txt" >&2
  exit 1
}
if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  echo "ERROR: requirements-sglang.txt targets Linux x86_64." >&2
  exit 1
fi
GLIBC_VERSION="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)"
if [[ -z "$GLIBC_VERSION" ]] || \
   [[ "$(printf '2.28\n%s\n' "$GLIBC_VERSION" | sort -V | head -n 1)" != "2.28" ]]; then
  echo "ERROR: requirements-sglang.txt requires glibc 2.28 or newer." >&2
  exit 1
fi
command -v nvidia-smi >/dev/null || {
  echo "ERROR: nvidia-smi is unavailable; an NVIDIA GPU host is required." >&2
  exit 1
}
nvidia-smi >/dev/null || { echo "ERROR: no usable NVIDIA GPU is visible." >&2; exit 1; }

run_as_root() {
  if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
    "$@"
  elif command -v sudo >/dev/null; then
    sudo "$@"
  else
    echo "ERROR: missing host packages and neither root nor sudo is available." >&2
    return 1
  fi
}

required_commands=(bzip2 curl g++ git realpath tar tmux)
missing_required_commands=()
for command in "${required_commands[@]}"; do
  command -v "$command" >/dev/null || missing_required_commands+=("$command")
done

if [[ ${#missing_required_commands[@]} -gt 0 ]]; then
  if [[ "$INSTALL_SYSTEM_PACKAGES" -eq 0 ]]; then
    echo "ERROR: missing host commands: ${missing_required_commands[*]}" >&2
    exit 1
  else
    echo "Installing required host packages for: ${missing_required_commands[*]}"
    if command -v apt-get >/dev/null; then
      run_as_root apt-get update
      run_as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y \
        build-essential bzip2 ca-certificates coreutils curl git tar tmux
    elif command -v dnf >/dev/null; then
      run_as_root dnf install -y \
        bzip2 ca-certificates coreutils curl gcc-c++ git make tar tmux
    elif command -v yum >/dev/null; then
      run_as_root yum install -y \
        bzip2 ca-certificates coreutils curl gcc-c++ git make tar tmux
    else
      echo "ERROR: unsupported package manager. Install coreutils, curl, a C++20 " \
           "compiler, git, and tmux, then rerun with --skip-system-packages." >&2
      exit 1
    fi
  fi
fi

if [[ "$INSTALL_SYSTEM_PACKAGES" -eq 1 ]] && ! command -v bwrap >/dev/null; then
  echo "Attempting to install optional Bubblewrap backend..."
  if command -v apt-get >/dev/null; then
    run_as_root apt-get update >/dev/null 2>&1 || true
    run_as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y bubblewrap || true
  elif command -v dnf >/dev/null; then
    run_as_root dnf install -y bubblewrap || true
  elif command -v yum >/dev/null; then
    run_as_root yum install -y bubblewrap || true
  fi
fi

for command in "${required_commands[@]}"; do
  command -v "$command" >/dev/null || {
    echo "ERROR: required host command is still missing: $command" >&2
    exit 1
  }
done
if ! command -v bwrap >/dev/null; then
  echo "WARNING: Bubblewrap is unavailable; setup will require the Landlock fallback."
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
command -v uv >/dev/null || { echo "ERROR: uv installation failed." >&2; exit 1; }

AVAILABLE_KB="$(df -Pk "$REPO_ROOT" | awk 'NR == 2 {print $4}')"
if [[ "$AVAILABLE_KB" -lt $((60 * 1024 * 1024)) ]]; then
  echo "WARNING: less than 60 GB is free at $REPO_ROOT."
  echo "         The environment plus all three models uses about 42 GB before runs."
fi

echo "uv cache:      $UV_CACHE_DIR"
echo "Python cache:  $UV_PYTHON_INSTALL_DIR"
echo "Build scratch: $SETUP_TMPDIR"

echo "=== Building locked CUDA/SGLang environment ==="

python_version_is_compatible() {
  "$VENV/bin/python" - <<'PY' >/dev/null 2>&1
import pathlib
import sys
import sysconfig

raise SystemExit(
    0
    if sys.version_info[:2] == (3, 12)
    and (pathlib.Path(sysconfig.get_config_var("INCLUDEPY")) / "Python.h").is_file()
    else 1
)
PY
}

python_runtime_is_candidate_searchable() {
  "$VENV/bin/python" - <<'PY' >/dev/null 2>&1
import pathlib
import stat
import sys

def candidate_searchable(path: pathlib.Path) -> bool:
    return all(
        directory.stat().st_mode & stat.S_IXOTH
        for directory in (path, *path.parents)
    )

raise SystemExit(
    0
    if all(
        candidate_searchable(pathlib.Path(value).resolve())
        for value in (sys.prefix, sys.base_prefix)
    )
    else 1
)
PY
}

path_is_inside() {
  local child parent
  child="$(realpath -m -- "$1")"
  parent="$(realpath -m -- "$2")"
  [[ "$child" == "$parent/"* ]]
}

runtime_permission_boundary() {
  local runtime_tree="$1"
  if path_is_inside "$runtime_tree" "$REPO_ROOT"; then
    printf '%s\n' "$REPO_ROOT"
    return 0
  fi
  if [[ -n "${RUNPOD_PERSISTENT_ROOT:-}" ]] \
     && path_is_inside "$runtime_tree" "$RUNPOD_PERSISTENT_ROOT"; then
    printf '%s\n' "$RUNPOD_PERSISTENT_ROOT"
    return 0
  fi
  return 1
}

validate_venv_clear_target() {
  local resolved
  if [[ -L "$VENV" ]]; then
    echo "ERROR: refusing to clear symlinked virtual environment: $VENV" >&2
    echo "       Pass the symlink target with --venv, or remove the link first." >&2
    return 1
  fi
  resolved="$(realpath -m -- "$VENV")"
  if [[ "$resolved" == "/" || "$resolved" == "$REPO_ROOT" ]]; then
    echo "ERROR: refusing unsafe virtual-environment path: $VENV" >&2
    return 1
  fi
  case "$REPO_ROOT/" in
    "$resolved/"*)
      echo "ERROR: refusing to clear repository ancestor as a venv: $VENV" >&2
      return 1
      ;;
  esac
  if [[ -e "$VENV" && ! -f "$VENV/pyvenv.cfg" ]]; then
    echo "ERROR: refusing to clear a non-venv directory: $VENV" >&2
    echo "       Choose an empty path or remove it explicitly after inspection." >&2
    return 1
  fi
}

repair_setup_owned_runtime_permissions() {
  [[ "${EUID:-$(id -u)}" -eq 0 ]] || return 0
  local runtime_tree resolved parent boundary
  for runtime_tree in "$VENV" "$UV_PYTHON_INSTALL_DIR"; do
    resolved="$(realpath -m -- "$runtime_tree")"
    boundary="$(runtime_permission_boundary "$resolved")" || continue
    chmod a+x "$boundary" 2>/dev/null || true
    parent="$(dirname "$resolved")"
    while [[ "$parent" == "$boundary" || "$parent" == "$boundary/"* ]]; do
      if [[ -d "$parent" ]]; then
        chmod a+x "$parent" 2>/dev/null || true
      fi
      [[ "$parent" == "$boundary" ]] && break
      parent="$(dirname "$parent")"
    done
    [[ -d "$resolved" ]] || continue
    find "$resolved" -type d -exec chmod a+rx {} + 2>/dev/null || true
    find "$resolved" -type f -perm -u=x -exec chmod a+rx {} + 2>/dev/null || true
    find "$resolved" -type f -exec chmod a+r {} + 2>/dev/null || true
  done
}

if [[ ! -x "$VENV/bin/python" ]] || ! python_version_is_compatible; then
  validate_venv_clear_target
  uv venv --clear --managed-python --python 3.12 "$VENV"
fi

python_version_is_compatible || {
  echo "ERROR: setup could not create a compatible Python 3.12 runtime." >&2
  exit 1
}

# Repair only setup-owned runtime trees. This handles a previous setup invoked
# with umask 077 without changing permissions on a user-supplied external venv.
repair_setup_owned_runtime_permissions

if ! python_runtime_is_candidate_searchable; then
  echo "WARNING: the Python runtime is under a private directory." >&2
  echo "         Bubblewrap must work; Landlock requires a searchable path such as /workspace." >&2
fi

echo "=== Verifying candidate sandbox before native builds ==="
"$VENV/bin/python" scripts/check_candidate_sandbox.py --config "$CONFIG"

compiler_supports_cpp20() {
  local compiler="$1"
  printf '#include <version>\n' | \
    "$compiler" -std=c++20 -x c++ -E - >/dev/null 2>&1
}

SELECTED_CXX=""
if command -v g++ >/dev/null && compiler_supports_cpp20 "$(command -v g++)"; then
  SELECTED_CXX="$(command -v g++)"
else
  TOOLCHAIN_DIR="$VENV/toolchain"
  TOOLCHAIN_CXX="$TOOLCHAIN_DIR/bin/x86_64-conda-linux-gnu-g++"
  if [[ ! -x "$TOOLCHAIN_CXX" ]] || ! compiler_supports_cpp20 "$TOOLCHAIN_CXX"; then
    MICROMAMBA_BIN="$(command -v micromamba || true)"
    if [[ -z "$MICROMAMBA_BIN" ]]; then
      MICROMAMBA_DIR="$VENV/micromamba"
      mkdir -p "$MICROMAMBA_DIR"
      echo "Installing micromamba to bootstrap GCC 11..."
      curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | \
        tar -xj -C "$MICROMAMBA_DIR" --strip-components=1 bin/micromamba
      MICROMAMBA_BIN="$MICROMAMBA_DIR/micromamba"
    fi
    "$MICROMAMBA_BIN" create --yes --prefix "$TOOLCHAIN_DIR" --channel conda-forge \
      gcc_linux-64=11.4 gxx_linux-64=11.4
  fi
  compiler_supports_cpp20 "$TOOLCHAIN_CXX" || {
    echo "ERROR: managed GCC toolchain failed its C++20 check." >&2
    exit 1
  }
  SELECTED_CXX="$TOOLCHAIN_CXX"
fi

TORCH_REQUIREMENT="$(awk '/^torch==/ { print; exit }' requirements-sglang.txt)"
CAUSAL_CONV_REQUIREMENT="$(awk '/^causal-conv1d==/ { print; exit }' requirements-sglang.txt)"
CUDA_NVCC_REQUIREMENT="$(awk '/^nvidia-cuda-nvcc==/ { print; exit }' requirements-sglang.txt)"
CUDA_CCCL_REQUIREMENT="$(awk '/^nvidia-cuda-cccl==/ { print; exit }' requirements-sglang.txt)"
CUDA_CRT_REQUIREMENT="$(awk '/^nvidia-cuda-crt==/ { print; exit }' requirements-sglang.txt)"
CUDA_NVVM_REQUIREMENT="$(awk '/^nvidia-nvvm==/ { print; exit }' requirements-sglang.txt)"
if [[ -z "$TORCH_REQUIREMENT" || -z "$CAUSAL_CONV_REQUIREMENT" || \
      -z "$CUDA_NVCC_REQUIREMENT" || -z "$CUDA_CCCL_REQUIREMENT" || \
      -z "$CUDA_CRT_REQUIREMENT" || -z "$CUDA_NVVM_REQUIREMENT" ]]; then
  echo "ERROR: requirements-sglang.txt is missing a required Torch/CUDA package." >&2
  exit 1
fi

# causal-conv1d has no wheel for every Torch/CUDA combination. Bootstrap the
# pinned Torch first so its source build can use torch.utils.cpp_extension.
uv pip install \
  --default-index https://pypi.org/simple \
  --python "$VENV/bin/python" \
  "$TORCH_REQUIREMENT" \
  "$CUDA_NVCC_REQUIREMENT" \
  "$CUDA_CCCL_REQUIREMENT" \
  "$CUDA_CRT_REQUIREMENT" \
  "$CUDA_NVVM_REQUIREMENT" \
  setuptools wheel packaging ninja

BUNDLED_CUDA_HOME="$("$VENV/bin/python" - <<'PY'
import site
from pathlib import Path

for root in site.getsitepackages():
    candidate = Path(root) / "nvidia" / "cu13"
    if (candidate / "bin" / "nvcc").is_file():
        print(candidate)
        break
PY
)"

# Always use the compiler shipped by the lock. Provider CUDA variables often
# point at an incompatible minor release even when their major version is 13.
SELECTED_NVCC="$BUNDLED_CUDA_HOME/bin/nvcc"
if [[ ! -x "$SELECTED_NVCC" ]] || \
   ! "$SELECTED_NVCC" --version 2>/dev/null | grep -q 'release 13\.0'; then
  echo "ERROR: the locked CUDA 13.0 compiler was not installed correctly." >&2
  exit 1
fi
SELECTED_CUDA_HOME="$(cd "$(dirname "$SELECTED_NVCC")/.." && pwd)"

# NVIDIA's split CUDA wheels use lib/ and ship only versioned runtime names,
# while NVCC and FlashInfer expect the conventional lib64 linker layout.
if [[ -d "$SELECTED_CUDA_HOME/lib" ]]; then
  if [[ ! -e "$SELECTED_CUDA_HOME/lib64" ]]; then
    ln -s lib "$SELECTED_CUDA_HOME/lib64"
  fi
  if [[ ! -e "$SELECTED_CUDA_HOME/lib/libcudart.so" ]]; then
    CUDART_LIBRARY="$(find "$SELECTED_CUDA_HOME/lib" -maxdepth 1 \
      -name 'libcudart.so.*' -type f | sort -V | tail -n 1)"
    if [[ -n "$CUDART_LIBRARY" ]]; then
      ln -s "$(basename "$CUDART_LIBRARY")" \
        "$SELECTED_CUDA_HOME/lib/libcudart.so"
    fi
  fi
  mkdir -p "$SELECTED_CUDA_HOME/lib/stubs"
  if [[ ! -e "$SELECTED_CUDA_HOME/lib/stubs/libcuda.so" ]]; then
    DRIVER_LIBRARY=""
    if command -v ldconfig >/dev/null; then
      DRIVER_LIBRARY="$(ldconfig -p 2>/dev/null | \
        awk '($1 == "libcuda.so" || $1 == "libcuda.so.1") && !found { found=$NF } END { print found }' || true)"
    fi
    if [[ -z "$DRIVER_LIBRARY" ]]; then
      for candidate in \
        /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
        /usr/lib64/libcuda.so.1 \
        /usr/lib/wsl/lib/libcuda.so.1; do
        if [[ -e "$candidate" ]]; then
          DRIVER_LIBRARY="$candidate"
          break
        fi
      done
    fi
    if [[ -n "$DRIVER_LIBRARY" ]]; then
      ln -s "$DRIVER_LIBRARY" "$SELECTED_CUDA_HOME/lib/stubs/libcuda.so"
    fi
  fi
fi

CUDA_TEST_DIR="$SETUP_TMPDIR/cuda-smoke"
mkdir -p "$CUDA_TEST_DIR"
printf '%s\n' \
  '#include <cuda_runtime_api.h>' \
  '#include <cuda_fp16.h>' \
  '#include <nv/target>' \
  '#if CUDART_VERSION / 1000 != __CUDACC_VER_MAJOR__' \
  '#error "CUDA compiler and runtime headers have different major versions"' \
  '#endif' \
  '#if (CUDART_VERSION % 1000) / 10 != __CUDACC_VER_MINOR__' \
  '#error "CUDA compiler and runtime headers have different minor versions"' \
  '#endif' \
  '__global__ void kernel() {}' \
  'int main() { return 0; }' \
  >"$CUDA_TEST_DIR/smoke.cu"
if ! "$SELECTED_NVCC" -ccbin "$SELECTED_CXX" -std=c++20 \
     "$CUDA_TEST_DIR/smoke.cu" -o "$CUDA_TEST_DIR/smoke"; then
  echo "ERROR: CUDA 13 compiler, headers, or linker runtime are incompatible." >&2
  echo "       NVCC: $SELECTED_NVCC; host compiler: $SELECTED_CXX" >&2
  exit 1
fi

CUDA_ARCH_CODES="$("$VENV/bin/python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to the locked PyTorch build")
probe = torch.ones(1, device="cuda")
torch.cuda.synchronize()
del probe
capabilities = sorted(
    {torch.cuda.get_device_capability(index) for index in range(torch.cuda.device_count())}
)
print(" ".join(f"{major}{minor}" for major, minor in capabilities))
PY
)"
[[ -n "$CUDA_ARCH_CODES" ]] || {
  echo "ERROR: no visible CUDA compute capabilities were detected." >&2
  exit 1
}

SUPPORTED_ARCH_CODES="$("$SELECTED_NVCC" --list-gpu-code)"
for arch_code in $CUDA_ARCH_CODES; do
  if ! grep -qx "sm_$arch_code" <<<"$SUPPORTED_ARCH_CODES"; then
    echo "ERROR: GPU compute capability sm_$arch_code is unsupported by locked CUDA 13.0." >&2
    echo "       Supported codes: $(tr '\n' ' ' <<<"$SUPPORTED_ARCH_CODES")" >&2
    exit 1
  fi
done
echo "Visible CUDA architecture(s): $(sed 's/ /, sm_/g; s/^/sm_/' <<<"$CUDA_ARCH_CODES")"

causal_kernel_works() {
  "$VENV/bin/python" - <<'PY'
import torch
from causal_conv1d import causal_conv1d_fn

for index in range(torch.cuda.device_count()):
    device = torch.device("cuda", index)
    x = torch.randn(
        1, 8, 16, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    weight = torch.randn(
        8, 3, device=device, dtype=torch.float32, requires_grad=True
    )
    output = causal_conv1d_fn(x, weight, activation="silu")
    output.float().sum().backward()
    torch.cuda.synchronize(device)
    if output.shape != x.shape or x.grad is None or weight.grad is None:
        raise SystemExit(f"causal-conv1d probe failed on CUDA device {index}")
PY
}

causal_kernel_version_matches() {
  "$VENV/bin/python" - "$CAUSAL_CONV_REQUIREMENT" <<'PY' >/dev/null 2>&1
import importlib.metadata
import sys

requirement = sys.argv[1]
expected = requirement.split("==", 1)[1]
raise SystemExit(
    0 if importlib.metadata.version("causal-conv1d") == expected else 1
)
PY
}

if causal_kernel_version_matches && causal_kernel_works >/dev/null 2>&1; then
  echo "causal-conv1d CUDA kernel is already usable; skipping its source build."
else
  MIN_BUILD_FREE_GB="${RL_OBF_MIN_BUILD_FREE_GB:-8}"
  CAUSAL_BUILD_JOBS="${RL_OBF_CAUSAL_BUILD_JOBS:-1}"
  NVCC_BUILD_THREADS="${RL_OBF_NVCC_THREADS:-1}"
  for value_name in MIN_BUILD_FREE_GB CAUSAL_BUILD_JOBS NVCC_BUILD_THREADS; do
    value="${!value_name}"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
      echo "ERROR: $value_name must be a positive integer, got: $value" >&2
      exit 1
    fi
  done
  for build_path in "$SETUP_TMPDIR" "$UV_CACHE_DIR" "$(dirname "$VENV")"; do
    BUILD_FREE_KB="$(df -Pk "$build_path" | awk 'NR == 2 {print $4}')"
    if [[ "$BUILD_FREE_KB" -lt $((MIN_BUILD_FREE_GB * 1024 * 1024)) ]]; then
      echo "ERROR: causal-conv1d needs at least ${MIN_BUILD_FREE_GB} GB free on:" >&2
      echo "       $build_path" >&2
      echo "       Free space, resize the volume, or lower RL_OBF_MIN_BUILD_FREE_GB." >&2
      exit 1
    fi
  done

  # causal-conv1d 1.7 hardcodes many unrelated CUDA targets. Torch honors
  # PYTORCH_NVCC, so this wrapper replaces only its -gencode arguments with the
  # capabilities visible on this host and caps NVCC's internal worker count.
  NVCC_WRAPPER="$SETUP_TMPDIR/nvcc-visible-architectures"
  cat >"$NVCC_WRAPPER" <<'NVCC_WRAPPER_EOF'
#!/usr/bin/env bash
set -euo pipefail
: "${RL_OBF_REAL_NVCC:?}"
: "${RL_OBF_CUDA_ARCH_CODES:?}"
: "${RL_OBF_NVCC_THREADS:?}"
args=()
saw_gencode=0
saw_threads=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -gencode|--generate-code)
      [[ $# -ge 2 ]] || { echo "missing value after $1" >&2; exit 2; }
      saw_gencode=1
      shift 2
      ;;
    -gencode=*|--generate-code=*)
      saw_gencode=1
      shift
      ;;
    --threads)
      [[ $# -ge 2 ]] || { echo "missing value after --threads" >&2; exit 2; }
      saw_threads=1
      shift 2
      ;;
    --threads=*)
      saw_threads=1
      shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done
if [[ "$saw_gencode" -eq 1 ]]; then
  for arch_code in $RL_OBF_CUDA_ARCH_CODES; do
    args+=(-gencode "arch=compute_${arch_code},code=sm_${arch_code}")
  done
fi
if [[ "$saw_threads" -eq 1 ]]; then
  args+=(--threads "$RL_OBF_NVCC_THREADS")
fi
exec "$RL_OBF_REAL_NVCC" "${args[@]}"
NVCC_WRAPPER_EOF
  chmod 700 "$NVCC_WRAPPER"

  echo "Building causal-conv1d for $CUDA_ARCH_CODES with $CAUSAL_BUILD_JOBS job(s)..."
  echo "The first native build usually takes 5-10 minutes; compiler activity may be quiet."
  # A failed uv source build can retain several GB of partial CUDA objects.
  uv pip uninstall --python "$VENV/bin/python" causal-conv1d >/dev/null 2>&1 || true
  uv cache clean causal-conv1d >/dev/null 2>&1 || true
  RL_OBF_REAL_NVCC="$SELECTED_NVCC" \
  RL_OBF_CUDA_ARCH_CODES="$CUDA_ARCH_CODES" \
  RL_OBF_NVCC_THREADS="$NVCC_BUILD_THREADS" \
  MAX_JOBS="$CAUSAL_BUILD_JOBS" \
  PYTORCH_NVCC="$NVCC_WRAPPER" \
  CAUSAL_CONV1D_FORCE_BUILD=TRUE \
  CUDA_HOME="$SELECTED_CUDA_HOME" \
  CUDACXX="$SELECTED_NVCC" \
  CXX="$SELECTED_CXX" \
  NVCC_CCBIN="$SELECTED_CXX" \
  uv pip install \
    --no-cache \
    --default-index https://pypi.org/simple \
    --python "$VENV/bin/python" \
    --no-build-isolation-package causal-conv1d \
    "$CAUSAL_CONV_REQUIREMENT"

  causal_kernel_works || {
    echo "ERROR: causal-conv1d installed but its CUDA forward/backward probe failed." >&2
    exit 1
  }
fi

SGLANG_BUILD_RUST_EXTS=none uv pip sync \
  --strict \
  --default-index https://pypi.org/simple \
  --python "$VENV/bin/python" requirements-sglang.txt

if ! "$SELECTED_NVCC" -ccbin "$SELECTED_CXX" -std=c++20 \
     "$CUDA_TEST_DIR/smoke.cu" -o "$CUDA_TEST_DIR/smoke-after-sync"; then
  echo "ERROR: the final dependency sync changed the validated CUDA toolchain." >&2
  exit 1
fi

"$VENV/bin/python" - \
  "$VENV/.sglang-toolchain.json" \
  "$SELECTED_CUDA_HOME" \
  "$SELECTED_NVCC" \
  "$SELECTED_CXX" \
  "$CUDA_ARCH_CODES" <<'PY'
import json
import sys
from pathlib import Path

state_path, cuda_home, nvcc, compiler, cuda_arches = sys.argv[1:]
Path(state_path).write_text(
    json.dumps(
        {
            "CUDA_HOME": cuda_home,
            "CUDACXX": nvcc,
            "NVCC_CCBIN": compiler,
            "validated_cuda_arches": cuda_arches.split(),
        },
        indent=2,
    )
    + "\n"
)
PY

echo "SGLang environment ready: $VENV"
echo "CUDA compiler: $SELECTED_NVCC"
echo "NVCC host compiler: $SELECTED_CXX"

echo "=== Verifying Python packages and CUDA ==="
uv pip check --python "$VENV/bin/python"
"$VENV/bin/python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to PyTorch")

import fla  # noqa: F401, E402
import sglang  # noqa: F401, E402

print(
    "CUDA verification passed:",
    torch.cuda.get_device_name(0),
    f"torch={torch.__version__}",
    f"cuda={torch.version.cuda}",
)
print("SGLang and fused Qwen kernels import successfully")
PY
causal_kernel_works

VRAM_MB="$("$VENV/bin/python" - <<'PY'
import torch

print(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
PY
)"
echo "GPU 0 VRAM: ${VRAM_MB} MB"
if [[ "$VRAM_MB" -lt 70000 ]]; then
  echo "WARNING: the default colocated trainer/SGLang settings were tested on 80 GB GPUs."
  echo "         On smaller GPUs, use separate train/inference GPUs or tune memory/batch settings."
fi

cat <<EOF

Setup complete.
  Activate: source "$VENV/bin/activate"
  Download: python scripts/download_models.py --model-key qwen3.5-4b
  Train:    python scripts/train/train_mbpp_honeypot.py -o run.name=my-run

Keep the repository under persistent storage (for RunPod, /workspace).
EOF
