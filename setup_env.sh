export PROJECT_ROOT=/home/wzc/nas/home/projects
export DGGT_ROOT="$PROJECT_ROOT/dggt"
export DGGT_RUNTIME="$PROJECT_ROOT/.dggt_runtime"

export CONDA_PKGS_DIRS="$DGGT_RUNTIME/cache/conda"
export HF_HOME="$DGGT_RUNTIME/cache/huggingface"
export TORCH_HOME="$DGGT_RUNTIME/cache/torch"
export TORCH_EXTENSIONS_DIR="$DGGT_RUNTIME/cache/torch_extensions"
export PIP_CACHE_DIR="$DGGT_RUNTIME/cache/pip"
export XDG_CACHE_HOME="$DGGT_RUNTIME/cache/xdg"
export CUDA_CACHE_PATH="$DGGT_RUNTIME/cache/cuda"

export TMPDIR="$DGGT_RUNTIME/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

export PYTHONNOUSERSITE=1
export PIP_NO_CACHE_DIR=1

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++

export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p "$CONDA_PKGS_DIRS" \
         "$HF_HOME" \
         "$TORCH_HOME" \
         "$TORCH_EXTENSIONS_DIR" \
         "$PIP_CACHE_DIR" \
         "$XDG_CACHE_HOME" \
         "$CUDA_CACHE_PATH" \
         "$TMPDIR"
