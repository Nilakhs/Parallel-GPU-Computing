#!/bin/bash
# ==============================================================================
# Lab 6 Evaluation: Memory Optimization in CUDA
# Execution Script for Linux / Google Colab / WSL
# Hardware Target: NVIDIA GPU (Compute Capability 12.0 / RTX 5060 Ti)
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"
cd "$BASE_DIR"

echo "=============================================================================="
echo "EXPERIMENT 6: CUDA MEMORY OPTIMIZATION REPRODUCIBILITY HARNESS (LINUX)"
echo "=============================================================================="

# Step 1: Check GPU Status
echo ""
echo "[Step 1/5] Checking GPU status via nvidia-smi..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "[WARNING] nvidia-smi not found. Ensure an NVIDIA GPU and driver are available."
fi

# Step 2: Check NVCC Compiler
echo ""
echo "[Step 2/5] Checking CUDA compiler (nvcc)..."
if command -v nvcc &> /dev/null; then
    nvcc --version
else
    echo "[ERROR] nvcc compiler not found in PATH."
    echo "Please install the NVIDIA CUDA Toolkit or load the CUDA environment module."
    exit 1
fi

# Step 3: Compile CUDA Source Code
echo ""
echo "[Step 3/5] Compiling src/exp6.cu..."
# Default architecture is sm_120 (RTX 50-series); fallback to native or user-defined arch if needed
NVCC_FLAGS="-O2"
if nvcc --help | grep -q "sm_120"; then
    NVCC_FLAGS="-arch=sm_120 -O2"
else
    echo "[INFO] sm_120 not supported by this nvcc version. Using default or native target."
fi

echo "Compilation command: nvcc $NVCC_FLAGS -o exp6 src/exp6.cu"
nvcc $NVCC_FLAGS -o exp6 src/exp6.cu
echo "[SUCCESS] Compilation completed: exp6 generated."

# Step 4: Run the Executable
echo ""
echo "[Step 4/5] Executing exp6 (Transpose N=4096, MatMul N=1024)..."
echo "------------------------------------------------------------------------------"
./exp6
echo "------------------------------------------------------------------------------"

# Step 5: Regenerate Visualization Graphs
echo ""
echo "[Step 5/5] Regenerating visualization figures..."
if command -v python3 &> /dev/null; then
    python3 scripts/plot_results.py
elif command -v python &> /dev/null; then
    python scripts/plot_results.py
else
    echo "[INFO] Python environment not detected. Preserving verified figures in graphs/."
fi

echo ""
echo "=============================================================================="
echo "Experiment 6 execution completed successfully!"
echo "=============================================================================="
