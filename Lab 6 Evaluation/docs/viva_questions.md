# Viva Voce Preparation Guide: CUDA Memory Optimization
## Course: Parallel GPU Computing (PGC) | Lab 6 Evaluation

This guide contains 25 concise, high-yield questions and straightforward answers designed for laboratory viva examinations, technical interviews, and conceptual assessments on CUDA memory architecture, memory coalescing, shared-memory tiling, and performance evaluation.

---

### Q1: What is a warp in NVIDIA CUDA architecture?
**Answer:**  
A warp is the fundamental atomic execution unit of an NVIDIA GPU, consisting of **32 parallel threads**. All 32 threads in a warp are scheduled together and execute the same instruction simultaneously in lockstep under the SIMT (Single Instruction, Multiple Threads) model.

---

### Q2: What is memory coalescing?
**Answer:**  
Memory coalescing is a hardware mechanism where concurrent global-memory requests from the 32 threads of a warp are combined into a minimum number of wide memory transactions (typically 32, 64, or 128 bytes) when the accessed addresses are contiguous and aligned.

---

### Q3: Why is coalesced memory access faster than uncoalesced access?
**Answer:**  
Coalesced access maximizes the ratio of useful data bytes transferred to total bytes fetched from DRAM. A coalesced request requires only 1 or 2 memory transactions, fully utilizing bus width. Uncoalesced or scattered requests force up to 32 separate transactions, transferring mostly wasted bytes and saturating the memory bus with redundant traffic.

---

### Q4: In the uncoalesced matrix transpose kernel, which operation is strided: the read or the write?
**Answer:**  
**The write operation is strided.**  
- Threads in a warp read consecutive row elements: `in[y * N + x]`, where `x` changes with `threadIdx.x` (stride = 1, coalesced read).
- Threads write column elements: `out[x * N + y]`, where `x` changes with `threadIdx.x` causing a stride of `N` floats between adjacent threads (strided, uncoalesced write).

---

### Q5: Why do we use shared memory in the coalesced transpose kernel?
**Answer:**  
Shared memory is on-chip, user-managed cache with extremely low latency (~20–30 cycles) and massive aggregate bandwidth. We use it as an intermediate staging buffer to absorb the transpose index transformation ($x \leftrightarrow y$) on-chip, allowing both the global memory read and global memory write to remain contiguous and coalesced.

---

### Q6: Why is `__syncthreads()` required in the coalesced transpose kernel?
**Answer:**  
`__syncthreads()` is a block-level barrier synchronization. It guarantees that all threads in the block have finished loading their respective elements into the shared-memory tile before any thread begins reading transposed elements out of the tile. Without it, a **Read-After-Write (RAW) race condition** occurs, leading to corrupted output.

---

### Q7: What is a shared-memory bank conflict?
**Answer:**  
Shared memory is split into **32 independent memory banks** (each 4 bytes wide). A bank conflict occurs when two or more threads in the same warp attempt to access different memory addresses that map to the same bank in the same clock cycle. The hardware must serialize these conflicting accesses, degrading throughput.

---

### Q8: Why is the shared-memory tile padded with $+1$ (declared as `tile[TILE][TILE + 1]`)?
**Answer:**  
Without padding, `tile[32][32]` causes elements in the same column to share the same bank index: `(row * 32 + col) % 32 = col`. When threads read down a column, all 32 threads access the exact same bank simultaneously, causing a **32-way bank conflict**.  
Declaring `tile[32][33]` shifts the bank alignment of successive rows by 1 (`(row * 33 + col) % 32 = (row + col) % 32`), ensuring all 32 threads in a column read access 32 distinct banks with **zero bank conflicts**.

---

### Q9: What is a CUDA event, and why is it used for timing?
**Answer:**  
A CUDA event (`cudaEvent_t`) is a synchronization and timing marker recorded directly in the GPU command stream. It provides hardware-accurate GPU execution timestamps without being affected by CPU-GPU asynchronous launch latency or OS thread-scheduling delays.

---

### Q10: Why is GPU timing asynchronous by default?
**Answer:**  
When host code launches a CUDA kernel (`kernel<<<grid, block>>>()`), the call returns control to the CPU immediately without waiting for the GPU to finish executing. Therefore, standard CPU timers (like `clock()` or `std::chrono`) will only measure the non-blocking launch overhead unless explicit synchronization (`cudaDeviceSynchronize()`) is enforced.

---

### Q11: Why are warm-up iterations used before recording performance benchmarks?
**Answer:**  
The first kernel launch on a GPU incurs one-time driver initialization costs, context creation, memory allocation overheads, and dynamic GPU clock ramp-up. An untimed warm-up launch ensures that caches are primed and GPU clocks have reached steady performance states before timing begins.

---

### Q12: How does naive matrix multiplication work in CUDA?
**Answer:**  
In `matMulNaive`, each CUDA thread is assigned to compute exactly one element of the output matrix $C[row][col]$. The thread runs a loop of $N$ iterations, computing the inner product:
$$\sum_{k=0}^{N-1} A[row][k] \times B[k][col]$$
Each iteration performs 2 global memory loads and 1 multiply-add operation.

---

### Q13: Why is naive matrix multiplication inefficient?
**Answer:**  
Naive matrix multiplication lacks data reuse. For an $N \times N$ matrix, each thread independently reads rows of $A$ and columns of $B$ directly from global memory. The entire grid issues $2N^3$ global loads for only $2N^3$ arithmetic operations (arithmetic intensity = $0.25\text{ FLOP/byte}$), making the kernel heavily memory-bandwidth bound.

---

### Q14: What is effective memory bandwidth, and how is it calculated for matrix transpose?
**Answer:**  
Effective memory bandwidth measures the rate at which useful application data is moved between GPU global memory and the SMs. For an $N \times N$ float transpose:
$$\text{Data Volume} = 2 \times N \times N \times 4\text{ bytes (1 read + 1 write)}$$
$$\text{Bandwidth (GB/s)} = \frac{2 \times N \times N \times 4}{\text{Execution Time (s)} \times 10^9}$$

---

### Q15: What is GFLOPS, and how is it calculated for matrix multiplication?
**Answer:**  
GFLOPS stands for **Giga (Billion) Floating-Point Operations Per Second**, measuring computational throughput. For an $N \times N$ matrix multiplication, each output element requires $N$ multiplications and $N$ additions ($2N^3$ total FLOPs):
$$\text{GFLOPS} = \frac{2 \times N^3}{\text{Execution Time (s)} \times 10^9}$$

---

### Q16: What does the $1.93\times$ speedup observed in this experiment mean?
**Answer:**  
The $1.93\times$ speedup ($0.792\text{ ms} / 0.410\text{ ms}$) means that the coalesced transpose kernel executes almost twice as fast as the uncoalesced kernel on the RTX 5060 Ti. This demonstrates that eliminating strided global-memory writes and avoiding shared-memory bank conflicts nearly doubles effective memory throughput (from 169.4 GB/s to 327.4 GB/s).

---

### Q17: How are correctness checks performed in this experiment?
**Answer:**  
- **Transpose Check (`checkTranspose`):** Systematically iterates over all $4096 \times 4096$ ($16.78\text{M}$) elements on the CPU to verify that `out[j * N + i] == in[i * N + j]`.
- **Matrix Multiplication Check (`checkMatMul`):** Spot-checks 20 random $(i, j)$ coordinates against a high-precision double-precision CPU dot-product calculation with a tolerance check: $|ref - C| \le 10^{-3} \times |ref| + 10^{-3}$.

---

### Q18: Why can measured performance differ across different GPU models?
**Answer:**  
Performance depends on:
1. Physical memory bus width (e.g., 128-bit vs. 256-bit vs. 384-bit).
2. Memory technology and clock speeds (GDDR6 vs. GDDR6X vs. HBM3).
3. Number of Streaming Multiprocessors (SMs) and core clock frequencies.
4. L2 cache capacity (e.g., Ada Lovelace and Blackwell architectures have much larger L2 caches that absorb memory traffic).

---

### Q19: How would shared-memory tiling improve matrix multiplication performance?
**Answer:**  
Shared-memory tiling divides matrices $A$ and $B$ into square tiles of dimension $B \times B$ (e.g., $16 \times 16$ or $32 \times 32$). Threads collaboratively load a tile into shared memory once, synchronize, and then reuse each loaded element $B$ times from shared memory. This cuts global-memory traffic by a factor of $B$, transforming a memory-bound kernel into a compute-bound kernel.

---

### Q20: Why was the `-arch=sm_120` compiler option used in this run?
**Answer:**  
The target GPU is an **NVIDIA GeForce RTX 5060 Ti** with **Compute Capability 12.0** (Blackwell architecture). When compiled without `-arch`, `nvcc` defaulted to an older virtual PTX architecture which the driver's JIT compiler could not run (`unsupported toolchain error`). Explicitly specifying `-arch=sm_120` directed `nvcc` to generate native machine code (SASS) directly for SM 12.0, resolving the toolchain incompatibility.

---

### Q21: What is the difference between shared memory and L1 cache in CUDA?
**Answer:**  
Both reside physically on-chip on the Streaming Multiprocessor and have similar speed (~20–30 cycles). However, **L1 cache is hardware-managed and transparent to the programmer**, while **shared memory is user-managed and explicitly programmable** via `__shared__` variables and block synchronization.

---

### Q22: What happens if you remove the `__syncthreads()` call in the coalesced transpose kernel?
**Answer:**  
The kernel will suffer from a race condition. Because thread execution order within a block is non-deterministic across warps, warps writing transposed values to global memory may read tile elements before other warps have finished loading input data into the tile, causing intermittent verification failures (`FAIL`).

---

### Q23: Why do we use a 2D grid and 2D thread block (`dim3`) for matrix kernels?
**Answer:**  
Matrices are two-dimensional data structures. Using `dim3 block(TILE, TILE)` and `dim3 grid(...)` provides a natural mapping between thread indices (`threadIdx.x`, `threadIdx.y`) and matrix coordinates (`row`, `col`), simplifying index arithmetic and making spatial memory access patterns intuitive.

---

### Q24: What is the maximum number of threads in a thread block for Compute Capability 12.0?
**Answer:**  
The maximum number of threads per block across all modern NVIDIA architectures (from Fermi through Blackwell) is **1024 threads**. In our transpose kernel, a $32 \times 32$ block equals exactly 1024 threads ($32 \times 32 = 1024$), maximizing block-level parallelism.

---

### Q25: What is the key takeaway of Experiment 6?
**Answer:**  
Algorithmic FLOP count does not determine GPU performance alone; **memory access patterns dictate throughput**. Transforming strided global-memory transactions into coalesced accesses via shared-memory staging and eliminating bank conflicts can double application performance without modifying the underlying mathematical operation.
