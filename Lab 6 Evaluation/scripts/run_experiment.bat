@echo off
REM ==============================================================================
REM Lab 6 Evaluation: Memory Optimization in CUDA
REM Execution Script for Windows (Developer Command Prompt / cmd.exe)
REM Hardware Target: NVIDIA GeForce RTX 5060 Ti (Compute Capability 12.0)
REM ==============================================================================

setlocal enabledelayedexpansion

echo ==============================================================================
echo EXPERIMENT 6: CUDA MEMORY OPTIMIZATION REPRODUCIBILITY HARNESS
echo ==============================================================================

REM Step 1: Toolchain and Environment Checks
echo.
echo [Step 1/5] Checking GPU status via nvidia-smi...
where nvidia-smi >nul 2>nul
if %errorlevel% neq 0 (
    echo [WARNING] nvidia-smi not found in PATH. Ensure NVIDIA display drivers are installed.
) else (
    nvidia-smi
)

echo.
echo [Step 2/5] Checking CUDA compiler (nvcc)...
where nvcc >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] nvcc not found in PATH!
    echo Please run this script from a Visual Studio x64 Developer Command Prompt
    echo or ensure the CUDA Toolkit bin directory is in your system PATH.
    pause
    exit /b 1
) else (
    nvcc --version
)

REM Step 2: Navigate to Lab 6 Evaluation Directory
cd /d "%~dp0\.."
echo.
echo Current Working Directory: %CD%

REM Step 3: Compile CUDA Source Code
echo.
echo [Step 3/5] Compiling src\exp6.cu with -arch=sm_120 -O2...
nvcc -arch=sm_120 -O2 -o exp6.exe src\exp6.cu
if %errorlevel% neq 0 (
    echo [ERROR] Compilation failed!
    echo Note: If your GPU is not Compute Capability 12.0, modify -arch=sm_XX
    echo (e.g. -arch=sm_86 for RTX 30-series, -arch=sm_89 for RTX 40-series).
    pause
    exit /b %errorlevel%
)
echo [SUCCESS] Compilation completed: exp6.exe generated.

REM Step 4: Run the Benchmark
echo.
echo [Step 4/5] Running exp6.exe (Default: Transpose N=4096, MatMul N=1024)...
echo ------------------------------------------------------------------------------
exp6.exe
echo ------------------------------------------------------------------------------

REM Step 5: Regenerate Visualization Graphs
echo.
echo [Step 5/5] Checking Python environment for graph generation...
where py >nul 2>nul
if %errorlevel% equ 0 (
    echo Regenerating graphs using python (py scripts\plot_results.py)...
    py scripts\plot_results.py
) else (
    where python >nul 2>nul
    if %errorlevel% equ 0 (
        echo Regenerating graphs using python scripts\plot_results.py...
        python scripts\plot_results.py
    ) else (
        echo [INFO] Python not found. Preserving existing verified figures in graphs\.
    )
)

echo.
echo ==============================================================================
echo Experiment 6 reproduction run completed successfully!
echo ==============================================================================
pause
