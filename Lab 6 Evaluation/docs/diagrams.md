# Technical Architecture Diagrams Catalog: CUDA Memory Optimization

This document contains formal architectural, memory subsystem, and execution flow diagrams for **Experiment 6: Memory Optimization in CUDA** evaluated on the NVIDIA GeForce RTX 5060 Ti (Compute Capability 12.0).

---

## Diagram 1 — Overall Experiment Workflow
The end-to-end execution flow of the benchmarking harness from host memory initialization through GPU kernel execution, hardware event timing, CPU verification, and visualization export.

```mermaid
flowchart TD
    subgraph HostInit["Host Initialization (CPU)"]
        H1["1. Parse Command Line Arguments (NT=4096, NM=1024)"]
        H2["2. Query GPU Device Properties (cudaGetDeviceProperties)"]
        H3["3. Allocate Host Buffers (h_in, h_out, hA, hB, hC)"]
        H4["4. Populate Deterministic Input Matrices"]
    end

    subgraph MemoryH2D["PCIe Host-to-Device Memory Transfer"]
        T1["cudaMalloc(d_in, d_out, dA, dB, dC)"]
        T2["cudaMemcpy(HostToDevice: h_in -> d_in, hA -> dA, hB -> dB)"]
    end

    subgraph GPUExec["GPU Kernel Execution (RTX 5060 Ti, SM 12.0)"]
        subgraph PartA["Part A: Matrix Transpose (4096 x 4096)"]
            K1["Warm-up Transpose Launch (Untimed)"]
            K2["CUDA Event Start (cudaEventRecord)"]
            K3["Kernel 1: transposeNaive (Uncoalesced, 20 Reps)"]
            K4["Kernel 2: transposeCoalesced (Shared Memory + Padding, 20 Reps)"]
            K5["CUDA Event Stop & Synchronize (cudaEventSynchronize)"]
        end

        subgraph PartB["Part B: Naive Matrix Multiplication (1024 x 1024)"]
            M1["Warm-up MatMul Launch (Untimed)"]
            M2["CUDA Event Start (cudaEventRecord)"]
            M3["Kernel 3: matMulNaive (Global Memory, 5 Reps)"]
            M4["CUDA Event Stop & Synchronize (cudaEventSynchronize)"]
        end
    end

    subgraph MemoryD2H["PCIe Device-to-Host Memory Transfer"]
        T3["cudaMemcpy(DeviceToHost: d_out -> h_out, dC -> hC)"]
    end

    subgraph Verification["Validation & Statistical Analysis"]
        V1["checkTranspose(): 100% Verification of 16.78M Elements"]
        V2["checkMatMul(): 20 Spot-Checks vs Double Precision Reference"]
        V3["Compute Metrics: Bandwidth (GB/s), GFLOPS, Speedup"]
    end

    subgraph ArtifactExport["Artifact Generation"]
        A1["Export benchmark_results.csv"]
        A2["Generate terminal_output.txt"]
        A3["Matplotlib Visualization Scripts (graphs/)"]
    end

    H1 --> H2 --> H3 --> H4
    H4 --> T1 --> T2
    T2 --> K1 --> K2 --> K3 --> K4 --> K5
    K5 --> M1 --> M2 --> M3 --> M4
    M4 --> T3
    T3 --> V1 --> V2 --> V3
    V3 --> A1 --> A2 --> A3
```

---

## Diagram 2 — Uncoalesced vs. Coalesced Global Memory Access Patterns
Comparison of warp-level memory transaction mechanisms between naive strided writes and shared-memory staged coalesced writes.

```mermaid
flowchart TD
    subgraph UncoalescedPattern["Uncoalesced Transpose Write Pattern"]
        direction TB
        WarpU["Warp 0 (Threads 0 to 31)"]
        WriteU["Write: out[x * N + y]"]
        StrideU["Stride between adjacent threads = N * 4 bytes = 16,384 bytes"]
        MemCtrlU["GPU Memory Controller"]
        DRAMU["32 Distinct 32B/128B DRAM Transactions (Severe Bus Thrashing, 169.4 GB/s)"]
        
        WarpU --> WriteU --> StrideU --> MemCtrlU --> DRAMU
    end

    subgraph CoalescedPattern["Coalesced Transpose Write Pattern (via Shared Memory)"]
        direction TB
        WarpC["Warp 0 (Threads 0 to 31)"]
        StageC["Transpose handled on-chip inside tile[32][33]"]
        WriteC["Write: out[y * N + x] (Adjacent threads write adjacent memory words)"]
        MemCtrlC["GPU Memory Controller"]
        DRAMC["1 Single 128B DRAM Transaction Burst (Peak Bus Utilization, 327.4 GB/s)"]
        
        WarpC --> StageC --> WriteC --> MemCtrlC --> DRAMC
    end
```

---

## Diagram 3 — Shared Memory Tiling & Bank Conflict Elimination
Illustrating the microarchitectural bank allocation of a $32 \times 32$ tile without padding (causing a 32-way bank conflict on column reads) versus with $+1$ column padding (`tile[32][33]`) achieving conflict-free single-cycle throughput.

```mermaid
flowchart LR
    subgraph WithoutPadding["Unpadded Tile: tile[32][32] (32-Way Conflict)"]
        direction TB
        U0["Row 0: Elements (0,0)..(0,31) -> Banks 0..31"]
        U1["Row 1: Elements (1,0)..(1,31) -> Banks 0..31"]
        U2["Row 2: Elements (2,0)..(2,31) -> Banks 0..31"]
        UCol["Column Read tile[x][0]:<br/>Threads 0..31 all access Bank 0!<br/><b>Serialized into 32 Clock Cycles</b>"]
        U0 --> UCol
        U1 --> UCol
        U2 --> UCol
    end

    subgraph WithPadding["Padded Tile: tile[32][33] (Zero Conflict)"]
        direction TB
        P0["Row 0: Elements (0,0)..(0,31) -> Banks 0..31 (Stride +1)"]
        P1["Row 1: Elements (1,0)..(1,31) -> Banks 1..0 (Rotated by 1)"]
        P2["Row 2: Elements (2,0)..(2,31) -> Banks 2..1 (Rotated by 2)"]
        PCol["Column Read tile[x][0]:<br/>Thread i accesses Bank (i % 32)<br/><b>Executed in 1 Single Clock Cycle</b>"]
        P0 --> PCol
        P1 --> PCol
        P2 --> PCol
    end
```

---

## Diagram 4 — Naive Matrix Multiplication Execution & Memory Traffic Flow
Each thread independently loops $N$ times to compute one dot-product, generating severe redundant global memory traffic.

```mermaid
flowchart TD
    subgraph ThreadWorkload["Thread (row, col) Workload"]
        T["Thread (row, col)"]
        Loop["Inner Loop: for k = 0 to N-1 (N = 1024)"]
        ReadA["Load A[row][k] from Global Memory"]
        ReadB["Load B[k][col] from Global Memory"]
        FMA["sum += A[row][k] * B[k][col] (1 Multiply-Add)"]
        StoreC["Store C[row][col] = sum"]
        
        T --> Loop
        Loop --> ReadA
        Loop --> ReadB
        ReadA --> FMA
        ReadB --> FMA
        FMA --> Loop
        Loop -->|After N iterations| StoreC
    end

    subgraph MemoryTraffic["Global Memory Traffic Analysis"]
        direction TB
        N2["Grid size: 1,048,576 Threads (N = 1024)"]
        TotalLoads["Total Global Loads: 2 * N^3 = 2,147,483,648 Loads"]
        DataVolume["Data Volume: 8.59 GB transferred from DRAM"]
        ComputeRate["Theoretical FLOPs: 2.15 GFLOP (1579.6 GFLOPS measured)"]
        Intensity["Arithmetic Intensity = 0.25 FLOP/byte (Strictly Memory-Bound)"]
        
        N2 --> TotalLoads --> DataVolume --> ComputeRate --> Intensity
    end
```
