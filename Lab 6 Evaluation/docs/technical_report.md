# Technical Report: CUDA Memory Optimization Analysis
## Empirical Evaluation of Global Memory Coalescing, Shared-Memory Tiling, Bank Conflict Padding, and Matrix Multiplication
**Course:** Parallel GPU Computing (PGC) · **Evaluation:** Lab 6 Evaluation  
**Author / Student:** Nilaksha Nath (`01fe24bci087`)  
**Hardware Platform:** NVIDIA GeForce RTX 5060 Ti (Compute Capability 12.0 / `sm_120`)  
**Host Toolchain:** MSVC 19.52.37029 (x64) · NVIDIA CUDA Toolkit (`nvcc`) · Microsoft Windows 11  

---

## 1. Abstract
Global memory bandwidth is frequently the primary performance bottleneck in modern GPU computing. Because GPU memory controllers service memory requests in wide, aligned segments (32 to 128 bytes), the spatial distribution of addresses requested by the 32 threads of a warp directly governs memory throughput. When threads access non-contiguous memory locations (strided access), memory bandwidth efficiency drops precipitously due to bus serialization and wasted byte transfers.

This report presents an empirical and theoretical investigation into GPU memory optimization techniques on next-generation **NVIDIA GeForce RTX 5060 Ti** hardware (Compute Capability 12.0). We evaluate two fundamental computational workloads:
1. **Matrix Transpose ($4096 \times 4096$ FP32):** Comparing a naive uncoalesced implementation against an optimized shared-memory tiled implementation incorporating $+1$ padding (`tile[32][33]`) to avoid shared-memory bank conflicts.
2. **Naive Matrix Multiplication ($1024 \times 1024$ FP32):** Evaluating the baseline performance of global-memory-bound matrix multiplication lacking data reuse.

Empirical profiling using hardware CUDA events confirms that coalesced transpose reduces execution latency from **0.792 ms to 0.410 ms**, achieving a **$1.93\times$ speedup** and elevating effective memory bandwidth from **169.4 GB/s to 327.4 GB/s ($+93.3\%$)**. Naive matrix multiplication executed in **1.360 ms**, yielding a computational throughput of **1579.6 GFLOPS**. All computations passed rigorous numerical verification against host CPU reference implementations.

---

## 2. Introduction
Modern NVIDIA Graphics Processing Units (GPUs) employ the Single Instruction, Multiple Threads (SIMT) architecture to achieve massive parallelism. Threads are scheduled, issued, and executed in lockstep clusters of 32 threads known as **warps**. While modern GPUs provide teraflops of peak computational capability, memory operations take hundreds of clock cycles if not properly structured.

Memory optimization in CUDA centers on three primary strategies:
- **Global Memory Coalescing:** Structuring data layouts and thread indexing so that adjacent threads in a warp access consecutive memory words, enabling the memory controller to combine 32 individual thread requests into a minimum number of DRAM transactions.
- **Shared Memory Utilization:** Staging frequently accessed data in user-managed, on-chip shared memory, which offers an order of magnitude higher bandwidth and lower latency than global DRAM.
- **Bank Conflict Avoidance:** Ensuring concurrent shared-memory accesses across the 32 threads of a warp map to distinct internal memory banks, avoiding hardware serialization.

---

## 3. Problem Statement
Given an $N \times N$ matrix, transposing the matrix requires mapping element $(row, col)$ to $(col, row)$. In linear row-major memory:
$$\text{Index}(row, col) = row \times N + col$$

If a 2D thread block reads row-wise ($in[y \times N + x]$), adjacent threads possess adjacent $x$ coordinates, generating a coalesced read. However, writing to $out[x \times N + y]$ forces adjacent threads to write to destinations separated by $N \times \text{sizeof(float)}$ bytes. For $N = 4096$, this $16\text{ KB}$ stride scatters writes across separate memory transactions, severely degrading memory bandwidth. 

The objective is to eliminate this memory inefficiency using shared-memory tiling with bank-conflict-free padding, quantify the speedup on NVIDIA GeForce RTX 5060 Ti hardware, and evaluate naive matrix multiplication as a global-memory-bound baseline.

---

## 4. Objectives
1. **Implementation:** Develop three CUDA kernels in `exp6.cu`:
   - `transposeNaive`: Baseline uncoalesced transpose.
   - `transposeCoalesced`: Shared-memory tiled transpose with $+1$ column padding.
   - `matMulNaive`: Direct global-memory matrix multiplication.
2. **Microarchitectural Optimization:** Demonstrate how shared-memory buffering converts strided global writes into contiguous coalesced writes.
3. **Bank Conflict Elimination:** Explain the mathematical necessity of `tile[TILE][TILE + 1]` padding.
4. **Asynchronous Profiling:** Measure execution times accurately on the GPU using hardware CUDA events (`cudaEventRecord`, `cudaEventSynchronize`, `cudaEventElapsedTime`) across multiple repetitions following an untimed warm-up launch.
5. **Quantitative Evaluation:** Calculate and analyze execution latency (ms), effective bandwidth (GB/s), floating-point throughput (GFLOPS), and relative speedup.
6. **Correctness Verification:** Verify transpose and matrix multiplication results against host CPU golden models.

---

## 5. Hardware and Software Environment

All experimental measurements reported herein were captured on physical hardware as documented in the execution transcripts:

| Component / Layer | Specification / Version |
| :--- | :--- |
| **GPU Model** | **NVIDIA GeForce RTX 5060 Ti** |
| **Compute Capability** | **12.0** (`sm_120`) |
| **Host Operating System** | **Microsoft Windows 11 (x64)** |
| **Host Compiler** | **Microsoft C/C++ Optimizing Compiler 19.52.37029 (MSVC for x64)** |
| **CUDA Compiler** | **NVIDIA CUDA Compiler (`nvcc`)** |
| **Compilation Flags** | `nvcc -arch=sm_120 -O2 -o exp6.exe src/exp6.cu` |
| **Timing Mechanism** | **CUDA Hardware Events (`cudaEvent_t`)** |

> [!NOTE]
> During initial compilation with `nvcc -O2 -o exp6.exe exp6.cu`, the runtime failed with `CUDA error: the provided PTX was compiled with an unsupported toolchain. (exp6.cu:146)`. Explicitly supplying `-arch=sm_120` compiled native machine SASS targeting Compute Capability 12.0, successfully resolving the toolchain compatibility issue.

---

## 6. Theoretical Background

### 6.1 Warp-Level Memory Coalescing
When threads in a warp issue a load or store instruction to global memory, the memory interface analyzes the requested address range. 
- If the addresses fall within an aligned 32-byte or 128-byte segment, the hardware merges the 32 individual accesses into **1 or 2 memory transactions**.
- If threads request scattered addresses with large strides, each thread's access falls into a distinct cache line, forcing up to **32 independent memory transactions**. Under this condition, the GPU transfers 32 times more data over the bus than the kernel actually uses, causing severe bandwidth throttling.

### 6.2 Shared Memory Architecture and Bank Conflicts
On-chip shared memory is partitioned into **32 equally sized memory banks** (each 4 bytes wide). Successive 32-bit words are assigned to successive banks:
$$\text{Bank Index} = \left(\frac{\text{Byte Address}}{4}\right) \pmod{32}$$

- **Zero-Conflict Access:** When all 32 threads in a warp access words in distinct banks (or broadcast the same word), the request completes in a single clock cycle.
- **Bank Conflict:** If two or more threads access different addresses within the same bank, the hardware serializes the requests. An $n$-way bank conflict reduces shared-memory throughput by a factor of $n$.

### 6.3 Shared-Memory Padding Technique
In a $32 \times 32$ floating-point array without padding:
$$\text{Address}(row, col) = row \times 32 + col \implies \text{Bank} = (row \times 32 + col) \pmod{32} = col \pmod{32}$$
Reading a column where all threads have the same $col$ causes all 32 threads to access bank $col$, triggering a catastrophic **32-way bank conflict**.

By allocating an extra column (`tile[32][33]`):
$$\text{Address}(row, col) = row \times 33 + col \implies \text{Bank} = (row \times 33 + col) \pmod{32} = (row + col) \pmod{32}$$
Since $row$ varies from 0 to 31 across threads in a warp, each thread accesses a distinct bank ($0, 1, 2, \dots, 31$), eliminating bank conflicts entirely.

---

## 7. Kernel Design & Implementation

### 7.1 Kernel 1: Uncoalesced Matrix Transpose
Each thread is assigned one element:
```cuda
__global__ void transposeNaive(const float *in, float *out, int N)
{
    int x = blockIdx.x * TILE + threadIdx.x; // column index
    int y = blockIdx.y * TILE + threadIdx.y; // row index

    if (x < N && y < N) {
        out[x * N + y] = in[y * N + x]; 
        // Read:  in[y * N + x]  -> threadIdx.x varies -> contiguous addresses (coalesced)
        // Write: out[x * N + y] -> threadIdx.x varies -> stride = N (uncoalesced)
    }
}
```

### 7.2 Kernel 2: Coalesced Matrix Transpose with Shared Memory & Padding
```cuda
__global__ void transposeCoalesced(const float *in, float *out, int N)
{
    __shared__ float tile[TILE][TILE + 1]; // +1 padding eliminates bank conflicts

    // Coalesced global read into shared memory
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    }

    __syncthreads(); // Block-wide barrier synchronization

    // Transpose block coordinates for output placement
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    if (x < N && y < N) {
        out[y * N + x] = tile[threadIdx.x][threadIdx.y]; // Coalesced global write
    }
}
```

### 7.3 Kernel 3: Naive Matrix Multiplication
```cuda
__global__ void matMulNaive(const float *A, const float *B, float *C, int N)
{
    int row = blockIdx.y * BLK + threadIdx.y;
    int col = blockIdx.x * BLK + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
```

---

## 8. Experimental Methodology

1. **Hardware Warm-up:** An untimed warm-up launch was performed prior to recording events to prime driver queues, activate GPU power states, and eliminate cold-start overhead.
2. **CUDA Event Timing:** Hardware timestamps were captured using `cudaEventRecord(start)` and `cudaEventRecord(stop)`. Synchronization was enforced via `cudaDeviceSynchronize()` and `cudaEventSynchronize(stop)` before calling `cudaEventElapsedTime()`.
3. **Statistical Averaging:** Transpose kernels were timed across 20 consecutive repetitions; matrix multiplication was timed across 5 repetitions. Average per-launch time was computed.

---

## 9. Empirical Results

The authoritative experimental measurements recorded on the RTX 5060 Ti are summarized below:

| Part | Kernel | Matrix Size ($N$) | Execution Time (ms) | Effective Bandwidth (GB/s) | Throughput (GFLOPS) | Speedup ($S$) | Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Part A** | Uncoalesced Transpose | $4096 \times 4096$ | **0.792 ms** | **169.4 GB/s** | — | $1.00\times$ (Ref) | **PASS** |
| **Part A** | Coalesced Transpose | $4096 \times 4096$ | **0.410 ms** | **327.4 GB/s** | — | **$1.93\times$** | **PASS** |
| **Part B** | Naive Matrix Mult. | $1024 \times 1024$ | **1.360 ms** | — | **1579.6 GFLOPS** | — | **PASS** |

---

## 10. Performance Calculations

### 10.1 Speedup Calculation
$$\text{Speedup} = \frac{T_{\text{uncoalesced}}}{T_{\text{coalesced}}} = \frac{0.792\text{ ms}}{0.410\text{ ms}} = 1.9317\times \approx \mathbf{1.93\times}$$

### 10.2 Effective Bandwidth Calculation
For $N = 4096$, each element of the $4096 \times 4096$ matrix ($16,777,216$ floats) is read once and written once:
$$\text{Data Volume} = 2 \times 4096 \times 4096 \times 4\text{ bytes} = 134,217,728\text{ bytes}$$
Using standard decimal gigabytes ($1\text{ GB} = 10^9\text{ bytes}$):
$$\text{Bandwidth} = \frac{134,217,728\text{ bytes}}{T_{\text{seconds}} \times 10^9} = \frac{134,217,728}{T_{\text{ms}} \times 10^6}\text{ GB/s}$$
- **Uncoalesced:** $\frac{134,217,728}{0.792 \times 10^6} \approx \mathbf{169.4\text{ GB/s}}$
- **Coalesced:** $\frac{134,217,728}{0.410 \times 10^6} \approx \mathbf{327.4\text{ GB/s}}$

### 10.3 Matrix Multiplication GFLOPS Calculation
For $N = 1024$, the total floating-point operations performed are:
$$\text{FLOPs} = 2 \times N^3 = 2 \times 1024^3 = 2,147,483,648\text{ operations}$$
$$\text{GFLOPS} = \frac{2,147,483,648}{T_{\text{seconds}} \times 10^9} = \frac{2,147,483,648}{1.360 \times 10^{-3} \times 10^9} \approx \mathbf{1579.6\text{ GFLOPS}}$$

---

## 11. Analysis and Discussion

### 11.1 The Transpose Performance Acceleration ($1.93\times$)
The empirical speedup of $1.93\times$ demonstrates that coalesced global memory access almost doubles the sustained memory throughput (from 169.4 GB/s to 327.4 GB/s).
- In the uncoalesced kernel, while reads are aligned, every write transaction suffers from a 16 KB stride across warp lanes. The memory controller is forced to issue multiple narrow transactions to write back a single warp's data.
- In the coalesced kernel, the transposition is handled entirely within on-chip shared memory. Because shared memory is extremely fast (clocked near SM core frequency), the cost of writing into shared memory and synchronizing with `__syncthreads()` is dwarfed by the massive efficiency gain of converting strided global stores into contiguous 128-byte write bursts.

### 11.2 Naive Matrix Multiplication as a Baseline
In `matMulNaive`, each of the $1,048,576$ threads executes $N = 1024$ loop iterations. Each iteration performs 2 global memory loads for only 1 multiply-accumulate operation (2 FLOPs).
Across the entire grid, the kernel issues:
$$\text{Global Loads} = 2 \times N^3 = 2 \times 1024^3 \approx 2.15 \times 10^9\text{ loads}$$
Because no data is reused across threads in a block via shared memory, identical rows of matrix $A$ and columns of matrix $B$ are re-fetched from high-latency global memory hundreds of times. Although modern L2 caches on the RTX 5060 Ti absorb a significant fraction of redundant traffic (delivering 1579.6 GFLOPS), the algorithm remains strictly memory-bandwidth bound.

---

## 12. Correctness Verification
- **Matrix Transpose:** Evaluated by `checkTranspose()` checking $out[j \times N + i] == in[i \times N + j]$ across all $16,777,216$ elements. Both uncoalesced and coalesced kernels achieved $100\%$ numerical identity (`PASS`).
- **Matrix Multiplication:** Spot-checked by `checkMatMul()` comparing 20 randomly sampled output coordinates against a double-precision CPU accumulation with relative tolerance $\epsilon = 10^{-3} \times |ref| + 10^{-3}$. All points matched within tolerance (`PASS`).

---

## 13. Limitations & Future Work
1. **Matrix Multiplication Tiling:** The current implementation benchmarks naive matrix multiplication. Future evaluations should implement shared-memory block tiling ($16 \times 16$ and $32 \times 32$ tiles) to elevate arithmetic intensity by $16\times$ to $32\times$.
2. **Double Buffering:** Overlapping shared-memory tile loads with computation using CUDA asynchronous copy operations (`cuda::memcpy_async`) to further hide memory latency.
3. **Register-Level Tiling:** Staging multiple output elements per thread in register files to maximize compute-to-memory ratios.

---

## 14. Conclusion
This laboratory investigation confirms the paramount importance of global memory coalescing and shared-memory bank conflict elimination on modern NVIDIA GPU architectures. On the NVIDIA GeForce RTX 5060 Ti:
- Staging data in a padded shared-memory tile converted strided global stores into coalesced transactions, yielding a **$1.93\times$ speedup** and nearly doubling effective memory bandwidth (**$327.4\text{ GB/s}$ vs. $169.4\text{ GB/s}$**).
- Adding $+1$ padding to shared memory tiles proved essential in eliminating 32-way bank conflicts during column-wise reads.
- Naive matrix multiplication underscored the severe memory bandwidth bottlenecks that arise when data reuse through shared memory is omitted.

---

## 15. References
1. NVIDIA Corporation. *CUDA C++ Programming Guide*, Version 12.x / 13.x.
2. NVIDIA Corporation. *CUDA C++ Best Practices Guide: Coalesced Access to Global Memory*.
3. Harris, Mark. *Optimizing Parallel Reduction in CUDA*, NVIDIA Developer Technology.
4. Ruetsch, Greg, and Micikevicius, Paulius. *Optimizing Matrix Transpose in CUDA*, NVIDIA Developer Zone.
5. Parallel GPU Computing (PGC) Course Manual, *Experiment 6: Memory Optimization in CUDA*, 2026.
