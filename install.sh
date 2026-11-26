#!/bin/bash
# =============================================================================
# FlexKV One-Click Install Script
# =============================================================================
# Usage:
#   bash install.sh [OPTIONS]
#
# Options:
#   --venv PATH       Specify virtual environment path (default: ./venv)
#   --no-venv         Skip virtual environment creation, install directly
#   --release         Build in release mode (with Cython compilation)
#   --debug           Build in debug mode (default, no Cython)
#   --enable-metrics  Enable Prometheus monitoring support
#   --enable-p2p      Enable distributed P2P/Redis support (default: enabled)
#   --disable-p2p     Disable distributed P2P/Redis support
#   --mooncake-version VER  Mooncake release tag to build from source (default: latest main branch)
#   --enable-gds      Enable GDS support
#   --enable-cfs      Enable CFS support
#   --skip-deps       Skip system dependency installation
#   --clean           Clean all build artifacts and exit
#   -h, --help        Show this help message
# =============================================================================
set -e

# ======================== Default Configuration ========================
VENV_PATH="./venv"
USE_VENV=1
BUILD_TYPE="debug"
ENABLE_METRICS=0
ENABLE_P2P=1
ENABLE_GDS=0
ENABLE_CFS=0
SKIP_DEPS=0
CLEAN_ONLY=0
MOONCAKE_VERSION=""

# Use sudo only if not running as root
if [ "$(id -u)" -eq 0 ]; then
    SUDO=""
else
    SUDO="sudo"
fi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ======================== Helper Functions ========================
info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
success() { echo -e "${GREEN}[OK]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

usage() {
    head -n 17 "$0" | tail -n 14 | sed 's/^# \?//'
    exit 0
}

# ======================== Parse Arguments ========================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv)
            VENV_PATH="$2"
            USE_VENV=1
            shift 2
            ;;
        --no-venv)
            USE_VENV=0
            shift
            ;;
        --release)
            BUILD_TYPE="release"
            shift
            ;;
        --debug)
            BUILD_TYPE="debug"
            shift
            ;;
        --enable-metrics)
            ENABLE_METRICS=1
            shift
            ;;
        --enable-p2p)
            ENABLE_P2P=1
            shift
            ;;
        --disable-p2p)
            ENABLE_P2P=0
            shift
            ;;
        --mooncake-version)
            MOONCAKE_VERSION="$2"
            shift 2
            ;;
        --enable-gds)
            ENABLE_GDS=1
            shift
            ;;
        --enable-cfs)
            ENABLE_CFS=1
            shift
            ;;
        --skip-deps)
            SKIP_DEPS=1
            shift
            ;;
        --clean)
            CLEAN_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            warn "Unknown option: $1"
            shift
            ;;
    esac
done

# ======================== Project Root ========================
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"
info "Project root: $PROJECT_ROOT"

# ======================== Clean Mode ========================
if [ "$CLEAN_ONLY" -eq 1 ]; then
    info "Cleaning all build artifacts..."
    bash build.sh --clean
    if [ -d "$VENV_PATH" ]; then
        rm -rf "$VENV_PATH"
        info "Removed virtual environment: $VENV_PATH"
    fi
    success "Clean completed."
    exit 0
fi

# ======================== Step 1: Check System Dependencies ========================
info "============================================"
info "Step 1: Checking system dependencies"
info "============================================"

check_command() {
    if command -v "$1" &>/dev/null; then
        success "$1 found: $(command -v "$1")"
        return 0
    else
        warn "$1 not found"
        return 1
    fi
}

MISSING_CMDS=()
MISSING_PKGS=()

# Check essential commands
check_command python3 || MISSING_CMDS+=("python3")
check_command cmake   || { MISSING_CMDS+=("cmake"); MISSING_PKGS+=("cmake"); }
check_command git     || { MISSING_CMDS+=("git"); MISSING_PKGS+=("git"); }
check_command gcc     || { MISSING_CMDS+=("gcc"); MISSING_PKGS+=("build-essential"); }
check_command g++     || { MISSING_CMDS+=("g++"); MISSING_PKGS+=("build-essential"); }

# Check python3-venv availability (test with a real temporary venv to catch missing ensurepip)
if [ "$USE_VENV" -eq 1 ]; then
    _VENV_TEST_DIR=$(mktemp -d)
    if ! python3 -m venv "$_VENV_TEST_DIR/test_venv" &>/dev/null 2>&1; then
        rm -rf "$_VENV_TEST_DIR"
        warn "python3-venv not available (ensurepip missing)"
        PY_MINOR=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        MISSING_PKGS+=("python3.${PY_MINOR#3.}-venv" "python3-venv" "python3-full")
    else
        rm -rf "$_VENV_TEST_DIR"
    fi
fi

# Check for liburing-dev (required by setup.py: -luring)
if ! dpkg -s liburing-dev &>/dev/null 2>&1 && ! rpm -q liburing-devel &>/dev/null 2>&1; then
    if [ -f /etc/debian_version ]; then
        warn "liburing-dev not found"
        MISSING_PKGS+=("liburing-dev")
    elif [ -f /etc/redhat-release ]; then
        warn "liburing-devel not found"
        MISSING_PKGS+=("liburing-devel")
    fi
fi

# Check for hiredis if P2P enabled
if [ "$ENABLE_P2P" -eq 1 ]; then
    if ! dpkg -s libhiredis-dev &>/dev/null 2>&1 && ! rpm -q hiredis-devel &>/dev/null 2>&1; then
        if [ -f /etc/debian_version ]; then
            MISSING_PKGS+=("libhiredis-dev")
        elif [ -f /etc/redhat-release ]; then
            MISSING_PKGS+=("hiredis-devel")
        fi
    fi
fi

# Install missing packages
if [ ${#MISSING_PKGS[@]} -gt 0 ] && [ "$SKIP_DEPS" -eq 0 ]; then
    # Deduplicate
    UNIQUE_PKGS=($(echo "${MISSING_PKGS[@]}" | tr ' ' '\n' | sort -u | tr '\n' ' '))
    info "Installing missing packages: ${UNIQUE_PKGS[*]}"

    if command -v apt-get &>/dev/null; then
        $SUDO apt-get update -qq
        $SUDO apt-get install -y -qq "${UNIQUE_PKGS[@]}"
    elif command -v yum &>/dev/null; then
        $SUDO yum install -y "${UNIQUE_PKGS[@]}"
    elif command -v dnf &>/dev/null; then
        $SUDO dnf install -y "${UNIQUE_PKGS[@]}"
    else
        error "Cannot auto-install packages. Please manually install: ${UNIQUE_PKGS[*]}"
    fi
    success "System packages installed."
elif [ ${#MISSING_PKGS[@]} -gt 0 ] && [ "$SKIP_DEPS" -eq 1 ]; then
    warn "Skipping dependency installation (--skip-deps). Missing: ${MISSING_PKGS[*]}"
fi

# Final check for critical commands
for cmd in python3 cmake git gcc g++; do
    command -v "$cmd" &>/dev/null || error "$cmd is still not available. Please install it manually."
done

# Check the GPU compiler required by the installed PyTorch build.
if python3 -c "import torch; raise SystemExit(0 if torch.version.hip else 1)"; then
    check_command hipcc || error "ROCm PyTorch requires hipcc to build FlexKV."
else
    if ! command -v nvcc &>/dev/null; then
        warn "nvcc not found. CUDA toolkit is required for CUDA PyTorch builds."
        warn "Install CUDA or use a ROCm PyTorch environment with hipcc."
    fi
fi

success "System dependencies check passed."

# ======================== Step 2: Setup Python Virtual Environment ========================
info "============================================"
info "Step 2: Setting up Python environment"
info "============================================"

if [ "$USE_VENV" -eq 1 ]; then
    if [ -d "$VENV_PATH" ] && [ -f "$VENV_PATH/bin/activate" ]; then
        info "Using existing virtual environment: $VENV_PATH"
    else
        info "Creating virtual environment at: $VENV_PATH"
        python3 -m venv "$VENV_PATH"
        success "Virtual environment created."
    fi

    # Activate virtual environment
    source "$VENV_PATH/bin/activate"
    success "Virtual environment activated: $(which python3)"

    # Upgrade pip
    info "Upgrading pip..."
    pip install --upgrade pip -q
else
    warn "Skipping virtual environment (--no-venv). Installing to system Python."
    warn "If you encounter 'externally-managed-environment' error, use --venv instead."
fi

# Install Python build dependencies
info "Installing Python build dependencies..."
pip install -q setuptools wheel
if [ "$BUILD_TYPE" = "release" ]; then
    pip install -q "Cython>=3.0.10"
fi

# A GPU extension must be built against the caller's matching PyTorch variant.
# Do not silently install a CUDA wheel in a ROCm environment.
if ! python3 -c "import torch" &>/dev/null 2>&1; then
    error "PyTorch is not installed. Install a matching CUDA or ROCm PyTorch build before running install.sh."
fi
success "Python environment ready."

# ======================== Step 3: Initialize Git Submodules ========================
info "============================================"
info "Step 3: Initializing git submodules"
info "============================================"

if [ "$ENABLE_METRICS" -eq 1 ]; then
    info "Metrics enabled: initializing all submodules (including prometheus-cpp)..."
    git submodule update --init --recursive
else
    info "Metrics disabled: initializing required xxHash and spdlog submodules..."
    git submodule update --init --recursive third_party/xxHash third_party/spdlog
fi
success "Git submodules initialized."

# ======================== Step 4: Build C++ Libraries ========================
info "============================================"
info "Step 4: Building C++ libraries (CMake)"
info "============================================"

mkdir -p build
cd build

CMAKE_ARGS=""
if [ "$ENABLE_METRICS" -eq 0 ]; then
    CMAKE_ARGS="-DFLEXKV_ENABLE_MONITORING=OFF"
fi

info "Running CMake configuration..."
cmake .. $CMAKE_ARGS

info "Building C++ libraries..."
cmake --build . -j"$(nproc)"

BUILD_LIB_PATH="$(pwd)/lib"
cd "$PROJECT_ROOT"

# Set LD_LIBRARY_PATH
export LD_LIBRARY_PATH="$BUILD_LIB_PATH:$LD_LIBRARY_PATH"

# Copy shared libraries to package directory
info "Copying shared libraries to package directory..."
PACKAGE_LIB_DIR="flexkv/lib"
mkdir -p "$PACKAGE_LIB_DIR"
if [ -d "$BUILD_LIB_PATH" ]; then
    for lib_file in "$BUILD_LIB_PATH"/*.so*; do
        if [ -f "$lib_file" ]; then
            cp "$lib_file" "$PACKAGE_LIB_DIR/"
        fi
    done
fi
success "C++ libraries built successfully."

# ======================== Step 4.5: Install Python Runtime Dependencies ========================
info "============================================"
info "Step 4.5: Installing Python runtime dependencies"
info "============================================"

# Core runtime dependencies (always needed)
RUNTIME_DEPS="numpy pyzmq psutil pyyaml expiring-dict"

# Additional dependencies for P2P/distributed mode
if [ "$ENABLE_P2P" -eq 1 ]; then
    RUNTIME_DEPS="$RUNTIME_DEPS redis"
    info "mooncake-transfer-engine will be built from source in Step 4.6"
fi

info "Installing runtime dependencies: $RUNTIME_DEPS"
pip install -q $RUNTIME_DEPS
success "Python runtime dependencies installed."

# ======================== Step 4.6: Build Mooncake from Source ========================
if [ "$ENABLE_P2P" -eq 1 ]; then
    info "============================================"
    info "Step 4.6: Building mooncake-transfer-engine from source"
    info "============================================"
    if [ -n "$MOONCAKE_VERSION" ]; then
        info "Target version: $MOONCAKE_VERSION"
    else
        info "Target version: latest (main branch)"
    fi

    MOONCAKE_BUILD_DIR="${PROJECT_ROOT}/.mooncake-build"

    # Clone or update mooncake source
    if [ -d "$MOONCAKE_BUILD_DIR" ] && [ -d "$MOONCAKE_BUILD_DIR/.git" ]; then
        info "Found existing mooncake source at $MOONCAKE_BUILD_DIR, updating..."
        cd "$MOONCAKE_BUILD_DIR"
        git fetch --tags
    else
        info "Cloning mooncake source to $MOONCAKE_BUILD_DIR..."
        rm -rf "$MOONCAKE_BUILD_DIR"
        git clone --recurse-submodules https://github.com/kvcache-ai/Mooncake.git "$MOONCAKE_BUILD_DIR"
        cd "$MOONCAKE_BUILD_DIR"
    fi

    # Checkout target version if specified
    if [ -n "$MOONCAKE_VERSION" ]; then
        info "Checking out $MOONCAKE_VERSION..."
        git checkout "$MOONCAKE_VERSION"
    else
        info "Using latest main branch..."
        git checkout main 2>/dev/null || git checkout master 2>/dev/null || true
        git pull --ff-only 2>/dev/null || true
    fi
    git submodule sync --recursive
    git submodule update --init --recursive

    # Install mooncake system dependencies
    if [ "$SKIP_DEPS" -eq 0 ]; then
        info "Installing mooncake system dependencies..."
        $SUDO bash -x dependencies.sh -y
    else
        warn "Skipping mooncake dependency installation (--skip-deps)"
    fi

    # Configure: only build transfer-engine with Redis support
    info "Configuring mooncake-transfer-engine with Redis metadata backend support..."
    mkdir -p build && cd build

    # Detect CUDA stubs path
    CUDA_STUBS_PATH=""
    if [ -d "/usr/local/cuda/lib64/stubs" ]; then
        CUDA_STUBS_PATH="/usr/local/cuda/lib64/stubs"
    elif [ -n "$CUDA_HOME" ] && [ -d "$CUDA_HOME/lib64/stubs" ]; then
        CUDA_STUBS_PATH="$CUDA_HOME/lib64/stubs"
    fi

    CMAKE_EXTRA_FLAGS=""
    if [ -n "$CUDA_STUBS_PATH" ]; then
        CMAKE_EXTRA_FLAGS="-DCMAKE_EXE_LINKER_FLAGS=-L${CUDA_STUBS_PATH}"
    fi

    cmake -G Ninja .. \
        -DWITH_TE=ON \
        -DUSE_REDIS=ON \
        -DUSE_HTTP=ON \
        -DUSE_ETCD=OFF \
        -DUSE_CUDA=ON \
        -DWITH_STORE=OFF \
        -DWITH_STORE_RUST=OFF \
        -DWITH_P2P_STORE=OFF \
        -DWITH_EP=OFF \
        -DWITH_METRICS=OFF \
        -DBUILD_UNIT_TESTS=OFF \
        -DBUILD_EXAMPLES=ON \
        -DCMAKE_BUILD_TYPE=Release \
        $CMAKE_EXTRA_FLAGS

    # Build
    info "Building mooncake-transfer-engine (this may take a while)..."
    if [ -n "$CUDA_STUBS_PATH" ]; then
        export LD_LIBRARY_PATH="${CUDA_STUBS_PATH}:$LD_LIBRARY_PATH"
        export LIBRARY_PATH="${CUDA_STUBS_PATH}:$LIBRARY_PATH"
    fi
    cmake --build . -j"$(nproc)"
    $SUDO cmake --install .

    # Build and install Python wheel
    info "Building mooncake-transfer-engine Python wheel..."
    cd "$MOONCAKE_BUILD_DIR"

    # Uninstall any existing mooncake pip package
    pip uninstall -y mooncake-transfer-engine mooncake-transfer-engine-cuda13 2>/dev/null || true

    # Detect if CUDA 13 build
    CUDA_MAJOR_VERSION=""
    if command -v nvcc &>/dev/null; then
        CUDA_MAJOR_VERSION=$(nvcc --version | grep -oP 'release \K[0-9]+')
    elif [ -n "$CUDA_HOME" ] && [ -f "$CUDA_HOME/bin/nvcc" ]; then
        CUDA_MAJOR_VERSION=$("$CUDA_HOME/bin/nvcc" --version | grep -oP 'release \K[0-9]+')
    fi

    MOONCAKE_BUILD_ENV=""
    if [ -n "$CUDA_MAJOR_VERSION" ] && [ "$CUDA_MAJOR_VERSION" -ge 13 ] 2>/dev/null; then
        MOONCAKE_BUILD_ENV="CU13_BUILD=1"
    fi

    eval $MOONCAKE_BUILD_ENV OUTPUT_DIR=dist ./scripts/build_wheel.sh

    # build_wheel.sh outputs wheel to mooncake-wheel/dist/
    MOONCAKE_WHEEL=$(ls mooncake-wheel/dist/*.whl 2>/dev/null | head -n 1)
    if [ -z "$MOONCAKE_WHEEL" ]; then
        error "mooncake-transfer-engine wheel not found in mooncake-wheel/dist/"
    fi
    pip install "$MOONCAKE_WHEEL"

    cd "$PROJECT_ROOT"
    success "mooncake-transfer-engine built from source with Redis support!"

    # Verify Redis metadata backend support
    info "Verifying mooncake Redis metadata backend support..."
    python3 -c "
from mooncake import engine
e = engine.TransferEngine()
print('mooncake-transfer-engine loaded successfully (built from source with Redis support)')
" && success "mooncake verification passed!" || warn "mooncake verification had warnings, see above."
fi

# ======================== Step 5: Install Python Package ========================
info "============================================"
info "Step 5: Installing FlexKV Python package"
info "============================================"

# Set environment variables for build
export FLEXKV_ENABLE_METRICS="$ENABLE_METRICS"
export FLEXKV_ENABLE_P2P="$ENABLE_P2P"
export FLEXKV_ENABLE_GDS="$ENABLE_GDS"
export FLEXKV_ENABLE_CFS="$ENABLE_CFS"

if [ "$BUILD_TYPE" = "debug" ]; then
    export FLEXKV_DEBUG=1
    info "Installing in debug mode (editable, no Cython)..."
    pip install -v --no-build-isolation -e .
elif [ "$BUILD_TYPE" = "release" ]; then
    export FLEXKV_DEBUG=0
    info "Building release wheel..."
    (
        mkdir -p dist
        wheel_dir=$(mktemp -d dist/.flexkv-wheel.XXXXXXXX)
        trap 'rm -rf -- "$wheel_dir"' EXIT
        SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(date -u +%s)}" \
            python3 setup.py bdist_wheel -v --dist-dir "$wheel_dir"
        set -- "$wheel_dir"/flexkv-*.whl
        [ "$#" -eq 1 ] && [ -f "$1" ] || error "Expected exactly one newly built FlexKV wheel"
        mv -- "$1" "dist/${1##*/}"
        python3 -m pip install "dist/${1##*/}"
    )
fi
success "FlexKV Python package installed."

# ======================== Step 6: Verify Installation ========================
info "============================================"
info "Step 6: Verifying installation"
info "============================================"

python3 -c "
import flexkv
print('FlexKV imported successfully')
try:
    print(f'Version: {flexkv.__version__}')
except AttributeError:
    pass
try:
    from flexkv import c_ext
    print('C extension loaded successfully')
except ImportError as e:
    print(f'Warning: C extension not loaded: {e}')
" && success "FlexKV installation verified!" || warn "Verification had warnings, see above."

# ======================== Summary ========================
echo ""
info "============================================"
success "FlexKV installation completed!"
info "============================================"
echo ""
info "Build type:       $BUILD_TYPE"
info "Metrics:          $([ $ENABLE_METRICS -eq 1 ] && echo 'Enabled' || echo 'Disabled')"
info "P2P/Redis:        $([ $ENABLE_P2P -eq 1 ] && echo 'Enabled' || echo 'Disabled')"
if [ "$ENABLE_P2P" -eq 1 ]; then
    if [ -n "$MOONCAKE_VERSION" ]; then
        info "Mooncake:         Built from source ($MOONCAKE_VERSION) with Redis metadata backend"
    else
        info "Mooncake:         Built from source (latest) with Redis metadata backend"
    fi
fi
info "GDS:              $([ $ENABLE_GDS -eq 1 ] && echo 'Enabled' || echo 'Disabled')"
info "CFS:              $([ $ENABLE_CFS -eq 1 ] && echo 'Enabled' || echo 'Disabled')"

if [ "$USE_VENV" -eq 1 ]; then
    VENV_ABS_PATH="$(cd "$VENV_PATH" && pwd)"
    echo ""
    info "Virtual environment: $VENV_ABS_PATH"
    info "To activate it in a new terminal, run:"
    echo ""
    echo "    source $VENV_ABS_PATH/bin/activate"
    echo ""
fi
