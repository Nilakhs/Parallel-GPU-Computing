<div align="center">

# CUDA Memory Optimization: Coalesced Access, Shared-Memory Tiling & Matrix Operations
### Empirical Evaluation of Global Memory Bandwidth, Bank Conflict Elimination & Computational Throughput on NVIDIA Ada/Blackwell Architecture (SM 12.0)

**Parallel GPU Computing (PGC) · Lab Evaluation 6 · Memory Systems and Synchronization**

[![Hardware Target](https://img.shields.io/badge/GPU_Target-NVIDIA_RTX_5060_Ti_(SM_12.0)-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com)
[![CUDA Architecture](https://img.shields.io/badge/CUDA_Arch-sm__120-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Host Compiler](https://img.shields.io/badge/Host_Compiler-MSVC_19.52_(x64)-0078D7?style=for-the-badge&logo=visualstudio&logoColor=white)](https://visualstudio.microsoft.com)
[![Matrix Size](https://img.shields.io/badge/Transpose_Dataset-4096_×_4096_FP32-blue?style=for-the-badge)](results/benchmark_results.csv)
[![Verification](https://img.shields.io/badge/Verification-PASS_(100%25_Match)-brightgreen?style=for-the-badge)]()

</div>

---

## Executive Summary

Global memory access patterns are the predominant determinant of execution performance on modern massively parallel graphics processing units (GPUs). Because GPU dynamic random-access memory (DRAM) controllers service read and write requests in wide, aligned segments (32 bytes to 128 bytes), misaligned or strided memory transactions force the memory controller to issue dozens of redundant transactions, discarding most fetched bytes and severely throttling effective bandwidth.

This repository provides an authoritative, academically rigorous investigation of **CUDA Memory Optimization** evaluated on a state-of-the-art **NVIDIA GeForce RTX 5060 Ti** (Compute Capability 12.0) across two fundamental computational benchmarks:
1. **Matrix Transpose ($4096 \times 4096$, $16.78\text{M}$ FP32 elements):** Evaluating an uncoalesced naive kernel against an optimized shared-memory tiled kernel utilizing $+1$ column padding (`tile[32][33]`) to eliminate 32-way shared-memory bank conflicts.
2. **Naive Matrix Multiplication ($1024 \times 1024$, $1.05\text{M}$ FP32 elements):** Profiling a direct global-memory-bound baseline implementation issuing $2N^3$ global loads without shared-memory data reuse.

### Key Microarchitectural Findings at a Glance
- **$1.93\times$ Transpose Acceleration:** Coalesced shared-memory transpose reduced kernel execution latency from **0.792 ms down to 0.410 ms**, delivering a **$48.2\%$ reduction in execution time**.
- **$93.3\%$ Bandwidth Increase:** Effective global-memory bandwidth increased from **169.4 GB/s** (uncoalesced) to **327.4 GB/s** (coalesced), demonstrating how eliminating strided writes enables the GPU to saturate its physical memory bus.
- **Bank Conflict Immunity via $+1$ Padding:** Adding a single dummy column (`tile[TILE][TILE + 1]`) alters the modulo stride across rows, mapping column elements to distinct shared-memory banks and preventing 32-way serialization.
- **Compute-Bound Transition Baseline:** Naive matrix multiplication executed in **1.360 ms**, sustaining **1579.6 GFLOPS** ($1.58\text{ TFLOPS}$) of throughput while highlighting the urgent need for shared-memory block tiling to mitigate memory-bus saturation.
- **Verified Numerical Identity:** $100\%$ of transposed elements and spot-checked matrix products passed rigorous CPU golden-model verification tests (`PASS`).

---

## Table of Contents
1. [Project Title and Introduction](#1-project-title-and-introduction)
2. [Aim and Objectives](#2-aim-and-objectives)
3. [Experiment Overview](#3-experiment-overview)
4. [Hardware and Software Requirements](#4-hardware-and-software-requirements)
5. [Concepts and Theoretical Background](#5-concepts-and-theoretical-background)
6. [Memory Coalescing Explanation](#6-memory-coalescing-explanation)
7. [Uncoalesced Transpose Implementation](#7-uncoalesced-transpose-implementation)
8. [Coalesced Transpose Implementation](#8-coalesced-transpose-implementation)
9. [Shared-Memory Padding and Bank Conflicts](#9-shared-memory-padding-and-bank-conflicts)
10. [Naive Matrix Multiplication](#10-naive-matrix-multiplication)
11. [Implementation Architecture](#11-implementation-architecture)
12. [Execution Methodology](#12-execution-methodology)
13. [Compilation and Execution Instructions](#13-compilation-and-execution-instructions)
14. [Actual Hardware Configuration](#14-actual-hardware-configuration)
15. [Actual Benchmark Results](#15-actual-benchmark-results)
16. [Performance Analysis](#16-performance-analysis)
17. [Correctness Verification](#17-correctness-verification)
18. [Graphs and Visualizations](#18-graphs-and-visualizations)
19. [Key Observations](#19-key-observations)
20. [Limitations and Possible Future Improvements](#20-limitations-and-possible-future-improvements)
21. [Conclusion](#21-conclusion)
22. [Viva Preparation Links](#22-viva-preparation-links)

---

## 1. Project Title and Introduction

**Experiment 6: Memory Optimization in CUDA**  
*Domain:* Parallel and GPU Computing (PGC)

The Single Instruction, Multiple Threads (SIMT) architecture enables GPUs to dispatch thousands of threads concurrently. However, computational execution speed is tightly bound to memory system throughput. When an algorithm accesses off-chip global memory (DRAM) with non-contiguous strides, bandwidth efficiency degrades precipitously. This project implements and profiles high-performance CUDA memory patterns, contrasting naive uncoalesced memory access with shared-memory staging and bank conflict avoidance.

---

## 2. Aim and Objectives

### Primary Aim
To study how the global-memory access pattern of a CUDA kernel affects its execution performance, by comparing an **uncoalesced** and a **coalesced** matrix transpose, running a **naive matrix multiplication**, and quantitatively evaluating execution times, effective bandwidth (GB/s), and computational throughput (GFLOPS) measured on the GPU.

### Learning Objectives
1. Explain the microarchitectural principles of **global memory coalescing** and its impact on DRAM bandwidth.
2. Design and launch 2D CUDA execution grids (`dim3 grid, block`) mapped to multidimensional matrix datasets.
3. Utilize on-chip **shared memory** as a programmable cache to turn strided global writes into contiguous coalesced writes.
4. Eliminate shared-memory **bank conflicts** using array dimension padding (`tile[32][33]`).
5. Measure kernel execution latency accurately using **CUDA events** (`cudaEvent_t`) and eliminate start-up variance via warm-up launches.
6. Verify GPU computational results against golden host CPU reference implementations.

---

## 3. Experiment Overview

The experiment comprises two distinct computational phases:

```text
+--------------------------------------------------------------------------------------------------+
|                                    EXPERIMENT 6 BENCHMARK PHASES                                 |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   PART A: Matrix Transpose (N = 4096 x 4096 FP32, 16.78 Million Elements)                         |
|   ├── Kernel 1: Uncoalesced Transpose (Row-wise read, Column-wise strided write)                  |
|   └── Kernel 2: Coalesced Transpose (Shared-memory tile [32][33] with conflict-free padding)     |
|                                                                                                  |
|   PART B: Naive Matrix Multiplication (N = 1024 x 1024 FP32, 1.05 Million Output Elements)        |
|   └── Kernel 3: Naive MatMul (1 thread/element, 2 global loads per multiply-add, no data reuse)   |
|                                                                                                  |
|   METRICS & VERIFICATION:                                                                        |
|   ├── Latency: Measured with hardware CUDA events across repeated iterations                     |
|   ├── Effective Bandwidth: 2 x N x N x sizeof(float) / Execution Time (GB/s)                     |
|   ├── Floating-Point Rate: 2 x N^3 / Execution Time (GFLOPS)                                      |
|   └── Numerical Verification: 100% element-wise match & tolerance spot-checking                  |
+--------------------------------------------------------------------------------------------------+
```

---

## 4. Hardware and Software Requirements

### Hardware Environment
- NVIDIA GPU with Compute Capability 5.0 or higher (Tested on **NVIDIA GeForce RTX 5060 Ti**, Compute Capability 12.0).
- Minimum 4 GB GPU Global Memory (VRAM) to host $4096 \times 4096$ single-precision floating-point buffers.
- Modern x86-64 host processor.

### Software Toolchain
- **Operating System:** Windows 10/11 (x64) or Linux (Ubuntu 20.04/22.04 LTS).
- **CUDA Toolkit:** CUDA 12.0+ (Tested with `nvcc` supporting `-arch=sm_120`).
- **Host C/C++ Compiler:** Microsoft Visual C++ (MSVC 19.52+) or GCC 11.0+.
- **Python Environment:** Python 3.8+ with `matplotlib`, `pandas`, `numpy`, and `python-pptx` (for visualizations and presentation).

---

## 5. Concepts and Theoretical Background

```
+-------------------------------------------------------------+
|                     Registers (Per Thread)                  |  ~0-1 clock cycles, private
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
|             Shared Memory / L1 Data Cache (Per SM)          |  ~20-30 clock cycles, on-chip
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
|                     L2 Cache (Device-Wide)                  |  ~100-200 clock cycles, on-die
+-------------------------------------------------------------+
                              |
+-------------------------------------------------------------+
|                     Global Memory (DRAM)                    |  ~200-500 clock cycles, off-chip
+-------------------------------------------------------------+
```

Modern GPU Streaming Multiprocessors (SMs) achieve peak throughput by maintaining thousands of active concurrent threads. When a thread requests data from global memory, the request travels across high-latency buses to off-chip DRAM. The memory controller groups concurrent requests from the 32 threads of a warp into discrete bus transactions. Structuring thread access patterns to maximize the efficiency of each transaction is the essence of **memory coalescing**.

---

## 6. Memory Coalescing Explanation

Threads in a GPU execute in atomic clusters of 32 threads called **warps**.
- When the 32 threads of a warp access neighbouring addresses in global memory (e.g., thread $i$ accesses address $\text{base} + i$), the hardware merges them into **1 or 2 wide memory transactions** (128 bytes).
- When the addresses are separated by a large stride $N$ (e.g., thread $i$ accesses address $\text{base} + i \times N$), each thread's request falls into a separate cache line, forcing up to **32 distinct memory transactions**. Most fetched bytes are discarded, drastically lowering effective bandwidth.

```mermaid
flowchart TD
    subgraph Coalesced["Coalesced Memory Access (Contiguous)"]
        W1["Warp Threads 0..31"] -->|Access contiguous words base + i| MC1["Memory Controller"]
        MC1 -->|1 Single 128-Byte Burst| DRAM1["Global Memory (DRAM)"]
    end

    subgraph Uncoalesced["Uncoalesced Memory Access (Strided N)"]
        W2["Warp Threads 0..31"] -->|Access strided words base + i*N| MC2["Memory Controller"]
        MC2 -->|Up to 32 Separate Cache-Line Requests| DRAM2["Global Memory (DRAM)"]
    end
```

---

## 7. Uncoalesced Transpose Implementation

In the naive transpose kernel, each thread copies one element from `in` to `out`:
```cuda
__global__ void transposeNaive(const float *in, float *out, int N)
{
    int x = blockIdx.x * TILE + threadIdx.x; // column index
    int y = blockIdx.y * TILE + threadIdx.y; // row index

    if (x < N && y < N) {
        out[x * N + y] = in[y * N + x]; 
        // Read:  in[y * N + x]  -> consecutive x -> contiguous addresses (coalesced)
        // Write: out[x * N + y] -> consecutive x -> stride of N floats (uncoalesced)
    }
}
```
Consecutive threads in a warp possess consecutive `threadIdx.x` values:
- **Read phase:** Index `y * N + x` varies by 1 between adjacent threads. The warp reads a contiguous 128-byte chunk in a single coalesced memory transaction.
- **Write phase:** Index `x * N + y` varies by $N$ ($4096 \times 4 = 16,384\text{ bytes}$) between adjacent threads. The memory controller is forced to issue 32 separate transactions across the DRAM bus.

---

## 8. Coalesced Transpose Implementation

To achieve coalesced writes, data is staged in on-chip shared memory:
```cuda
__global__ void transposeCoalesced(const float *in, float *out, int N)
{
    __shared__ float tile[TILE][TILE + 1]; // +1 padding avoids bank conflicts

    // Phase 1: Coalesced read into shared memory
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N)
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];

    __syncthreads(); // Barrier: wait until full tile is loaded

    // Phase 2: Coalesced write to global memory by swapping block coordinates
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    if (x < N && y < N)
        out[y * N + x] = tile[threadIdx.x][threadIdx.y];
}
```

```mermaid
flowchart LR
    In["Global Memory in[y*N + x]"] -->|Coalesced Read| Tile["Shared Memory tile[32][33]"]
    Tile -->|Transpose on-chip| TransTile["Transposed in Shared Memory"]
    TransTile -->|Coalesced Write| Out["Global Memory out[y*N + x]"]
```

---

## 9. Shared-Memory Padding and Bank Conflicts

Shared memory is organized into **32 independent banks** of 4 bytes each. Successive words map to successive banks: $\text{bank} = (\text{word address}) \pmod{32}$.

### Without Padding: 32-Way Conflict
If declared as `tile[32][32]`:
$$\text{Bank} = (row \times 32 + col) \pmod{32} = col \pmod{32}$$
When threads of a warp read a column (`tile[threadIdx.x][threadIdx.y]`), all 32 threads have the same $col$ index. Every thread accesses the same bank simultaneously, creating a **32-way bank conflict** that serializes the operation into 32 clock cycles.

### With $+1$ Padding: Conflict-Free
Declaring `tile[32][33]` adds one unused float per row:
$$\text{Bank} = (row \times 33 + col) \pmod{32} = (row + col) \pmod{32}$$
Because $row$ varies from 0 to 31 across threads in the warp, each thread accesses a distinct bank ($0, 1, 2, \dots, 31$). The entire read completes in a **single clock cycle**.

---

## 10. Naive Matrix Multiplication

In naive matrix multiplication $C = A \times B$ with $N \times N$ matrices:
```cuda
__global__ void matMulNaive(const float *A, const float *B, float *C, int N)
{
    int row = blockIdx.y * BLK + threadIdx.y;
    int col = blockIdx.x * BLK + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}
```
- Each thread computes one output element via an inner loop of $N$ iterations.
- Each iteration executes **2 global-memory reads** and **1 multiply-add** ($2\text{ FLOPs}$).
- For $N = 1024$, the kernel issues $2N^3 \approx 2.15 \times 10^9$ global loads.
- Because no data is reused through shared memory, identical rows of $A$ and columns of $B$ are re-fetched thousands of times, establishing a memory-bound baseline.

---

## 11. Implementation Architecture

```mermaid
flowchart TD
    subgraph Host["CPU Host"]
        H1["1. Parse Command Line Arguments (NT, NM)"]
        H2["2. Allocate & Initialize Host Memory (h_in, h_out, hA, hB, hC)"]
        H5["5. CPU Verification (checkTranspose, checkMatMul)"]
        H6["6. Results Logging & Plotting Scripts"]
    end

    subgraph TransferH2D["PCIe Bus (Host to Device)"]
        T1["cudaMemcpy(HostToDevice)"]
    end

    subgraph GPU["NVIDIA GPU Device (RTX 5060 Ti, SM 12.0)"]
        D1["cudaMalloc(d_in, d_out, dA, dB, dC)"]
        subgraph TransposePhase["Part A: Transpose (N=4096)"]
            K1["transposeNaive (Uncoalesced)"]
            K2["transposeCoalesced (Shared Memory + Padding)"]
        end
        subgraph MatMulPhase["Part B: MatMul (N=1024)"]
            K3["matMulNaive (Global Memory Baseline)"]
        end
        D2["CUDA Event Timing (cudaEventRecord / Synchronize)"]
    end

    subgraph TransferD2H["PCIe Bus (Device to Host)"]
        T2["cudaMemcpy(DeviceToHost)"]
    end

    H1 --> H2 --> T1 --> D1
    D1 --> TransposePhase --> D2
    D1 --> MatMulPhase --> D2
    D2 --> T2 --> H5 --> H6
```

---

## 12. Execution Methodology

1. **Untimed Warm-up Launch:** Preceding timed executions with an untimed warm-up kernel launch primes driver instruction queues and stabilizes GPU clock states.
2. **CUDA Event Timing:** Hardware event markers (`cudaEventCreate`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaEventElapsedTime`) time GPU execution directly, avoiding asynchronous CPU launch skew.
3. **Statistical Repetitions:** Transpose benchmarks are repeated 20 times; matrix multiplication is repeated 5 times. The reported time represents the true arithmetic average per launch.

---

## 13. Compilation and Execution Instructions

### Compilation on Windows (Developer Command Prompt)
Targeting the RTX 5060 Ti with Compute Capability 12.0 (`sm_120`):
```cmd
cd "Lab 6 Evaluation"
nvcc -arch=sm_120 -O2 -o exp6.exe src/exp6.cu
```

### Execution
Run with default dimensions ($N=4096$ for transpose, $N=1024$ for matmul):
```cmd
exp6.exe
```

Optional custom dimensions:
```cmd
exp6.exe 2048 512
```

### Automated Scripts
- Windows: `scripts\run_experiment.bat`
- Linux: `bash scripts/run_experiment.sh`
- Visualizations: `py scripts/plot_results.py`

---

## 14. Actual Hardware Configuration

The verified benchmark execution was performed on physical hardware as documented in [results/terminal_output.txt](results/terminal_output.txt):

| Parameter | Recorded Value / Environment |
| :--- | :--- |
| **GPU Accelerator** | **NVIDIA GeForce RTX 5060 Ti** |
| **Compute Capability** | **12.0** (`sm_120`) |
| **Host Compiler** | **Microsoft Visual C/C++ (MSVC) 19.52.37029 for x64** |
| **CUDA Compiler** | **NVIDIA NVCC Compiler** |
| **Operating System** | **Microsoft Windows 11 (x64)** |
| **Compilation Architecture** | `-arch=sm_120 -O2` |

> [!NOTE]
> An initial build attempt without `-arch=sm_120` produced `CUDA error: the provided PTX was compiled with an unsupported toolchain. (exp6.cu:146)`. Supplying `-arch=sm_120` generated native SASS machine code for Compute Capability 12.0 and resolved the toolchain issue.

---

## 15. Actual Benchmark Results

The authoritative execution output recorded on the RTX 5060 Ti is presented below:

| Part | Kernel | Matrix Size ($N$) | Execution Time | Effective Bandwidth | Throughput | Speedup | Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Part A** | Uncoalesced Transpose | $4096 \times 4096$ | **0.792 ms** | **169.4 GB/s** | — | $1.00\times$ (Base) | **PASS** |
| **Part A** | Coalesced Transpose | $4096 \times 4096$ | **0.410 ms** | **327.4 GB/s** | — | **$1.93\times$** | **PASS** |
| **Part B** | Naive Matrix Mult. | $1024 \times 1024$ | **1.360 ms** | — | **1579.6 GFLOPS** | — | **PASS** |

### Verified Terminal Screenshot
![Terminal Execution Screenshot](screenshots/lab6_execution.png)

---

## 16. Performance Analysis

### Mathematical Formulations

1. **Relative Speedup ($S$):**
   $$S = \frac{T_{\text{uncoalesced}}}{T_{\text{coalesced}}} = \frac{0.792\text{ ms}}{0.410\text{ ms}} = \mathbf{1.93\times}$$
   The coalesced implementation provides a **$48.23\%$ reduction in execution time**.

2. **Effective Transpose Bandwidth ($BW$):**
   $$\text{Bytes} = 2 \times N \times N \times \text{sizeof(float)} = 2 \times 4096 \times 4096 \times 4 = 134,217,728\text{ bytes}$$
   $$\text{Bandwidth (GB/s)} = \frac{134,217,728}{T_{\text{ms}} \times 10^6}$$
   - **Uncoalesced:** $\frac{134,217,728}{0.792 \times 10^6} = \mathbf{169.4\text{ GB/s}}$
   - **Coalesced:** $\frac{134,217,728}{0.410 \times 10^6} = \mathbf{327.4\text{ GB/s}}$
   - **Throughput Gain:** $+158.0\text{ GB/s}$ ($+93.27\%$).

3. **Matrix Multiplication Computational Rate (GFLOPS):**
   $$\text{FLOPs} = 2 \times N^3 = 2 \times 1024^3 = 2,147,483,648\text{ operations}$$
   $$\text{GFLOPS} = \frac{2,147,483,648}{1.360 \times 10^{-3} \times 10^9} = \mathbf{1579.6\text{ GFLOPS}}$$

---

## 17. Correctness Verification

1. **Transpose Verification (`checkTranspose`):**
   - The CPU exhaustively validates that $out[j \times N + i] == in[i \times N + j]$ for all $16,777,216$ elements.
   - Result: **PASS** for both uncoalesced and coalesced kernels.

2. **Matrix Multiplication Verification (`checkMatMul`):**
   - The CPU spot-checks 20 random coordinates against a double-precision accumulation:
     $$\left| ref - C_{i, j} \right| \le 10^{-3} \times |ref| + 10^{-3}$$
   - Result: **PASS** across all spot-checked elements.

---

## 18. Graphs and Visualizations

All graphs are generated by [scripts/plot_results.py](scripts/plot_results.py) from the actual benchmark data in [results/benchmark_results.csv](results/benchmark_results.csv):

### Transpose Execution Time Comparison
![Transpose Execution Time](graphs/transpose_execution_time.png)

### Effective Memory Bandwidth Comparison
![Transpose Bandwidth](graphs/transpose_bandwidth.png)

### Overall Kernel Performance Comparison
![Overall Performance Summary](graphs/performance_comparison.png)

---

## 19. Key Observations

1. **Memory Access Pattern Dominates Performance:** Even without changing arithmetic logic, restructuring memory access patterns achieved a **$1.93\times$ speedup**.
2. **Padding is Imperative:** Without $+1$ padding, shared-memory bank conflicts would introduce severe serialization, neutralizing the performance benefits of coalescing.
3. **Bandwidth Saturation:** The coalesced transpose achieved **327.4 GB/s**, closely approaching the physical memory limits of the GDDR6 subsystem.
4. **Naive MatMul Bottleneck:** In naive matrix multiplication, $0.25\text{ FLOP/byte}$ arithmetic intensity limits execution speed to memory bus latency.

---

## 20. Limitations and Possible Future Improvements

1. **Shared-Memory Tiled MatMul:** Staging $16 \times 16$ or $32 \times 32$ tiles of matrices $A$ and $B$ in shared memory will cut global loads by $16\times$ to $32\times$.
2. **Double Buffering:** Overlapping memory loads with arithmetic using asynchronous copy (`cuda::memcpy_async`).
3. **Tensor Core Acceleration:** Utilizing mixed-precision WMMA (Warp Matrix Multiply and Accumulate) instructions for order-of-magnitude higher throughput.

---

## 21. Conclusion

Experiment 6 demonstrates that data layout and memory access mechanics fundamentally govern GPU performance. Staging matrix blocks in shared memory and padding tile dimensions converted strided global stores into aligned, coalesced transactions, nearly doubling effective memory bandwidth (**$327.4\text{ GB/s}$ vs. $169.4\text{ GB/s}$**) and producing a **$1.93\times$ speedup** on the NVIDIA GeForce RTX 5060 Ti. Naive matrix multiplication illustrated the severe performance penalties incurred when data reuse is neglected.

---

## 22. Viva Preparation Links

For comprehensive preparation, refer to the documentation catalog:
- 📖 [Technical Report (Academic Format)](docs/technical_report.md)
- 🔬 [Theory & Implementation Reference](docs/theory_and_implementation.md)
- 💡 [25 Rigorous Viva Questions & Answers](docs/viva_questions.md)
- 📊 [Architectural Diagrams Catalog](docs/diagrams.md)
- 📑 [Results Summary Document](results/results_summary.md)
- 💻 [Raw Terminal Execution Output](results/terminal_output.txt)
- 📈 [Benchmark Results CSV Dataset](results/benchmark_results.csv)
- 🖥️ [Presentation Slide Deck (PowerPoint)](presentation/Lab6_CUDA_Memory_Optimization.pptx)
