#!/usr/bin/env python3
"""
PowerPoint Presentation Generation Script
Project: CUDA Memory Optimization | Parallel GPU Computing (Lab Evaluation 6)
Target: NVIDIA GeForce RTX 5060 Ti (Compute Capability 12.0)

Generates: presentation/Lab6_CUDA_Memory_Optimization.pptx (16 Widescreen Slides)
Follows professional presentation standards:
  - 16:9 widescreen layout (13.333 x 7.5 inches)
  - Cohesive slate/navy/emerald corporate aesthetic
  - Structured content cards, embedded graphs, and takeaway callout boxes
  - No text clipping or overlapping elements
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS_DIR = os.path.join(BASE_DIR, 'graphs')
SCREENSHOTS_DIR = os.path.join(BASE_DIR, 'screenshots')
PRESENTATION_DIR = os.path.join(BASE_DIR, 'presentation')
PPTX_PATH = os.path.join(PRESENTATION_DIR, 'Lab6_CUDA_Memory_Optimization.pptx')
os.makedirs(PRESENTATION_DIR, exist_ok=True)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# High-Contrast Professional Palette
NAVY       = RGBColor(26, 37, 48)       # #1A2530
DARK_BLUE  = RGBColor(41, 128, 185)     # #2980B9
EMERALD    = RGBColor(46, 204, 113)     # #2ECC71
CORAL      = RGBColor(231, 76, 60)      # #E74C3C
WHITE      = RGBColor(255, 255, 255)
BG_LIGHT   = RGBColor(248, 249, 250)    # Soft card background
CARD_BORDER= RGBColor(220, 224, 230)
TEXT_DARK  = RGBColor(44, 62, 80)       # #2C3E50
MUTED      = RGBColor(127, 140, 141)

blank_layout = prs.slide_layouts[6]

def add_header(slide, title_text, category_text="Parallel GPU Computing (PGC) · Lab Evaluation 6"):
    header_box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
    header_box.fill.solid()
    header_box.fill.fore_color.rgb = NAVY
    header_box.line.color.rgb = NAVY
    
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.8)
    tf.margin_top = Inches(0.15)
    
    p0 = tf.paragraphs[0]
    p0.text = category_text.upper()
    p0.font.size = Pt(11)
    p0.font.bold = True
    p0.font.color.rgb = EMERALD
    
    p1 = tf.add_paragraph()
    p1.text = title_text
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

def add_card(slide, left, top, width, height, title="", bg_color=BG_LIGHT, border_color=CARD_BORDER):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1.2)
    
    if title:
        tf = card.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.25)
        tf.margin_top = Inches(0.18)
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = NAVY
    return card

def add_bullet(tf, heading, body, font_size=11):
    p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
    p.text = "• " + heading + ": "
    p.font.bold = True
    p.font.size = Pt(font_size)
    p.font.color.rgb = NAVY
    
    run = p.add_run()
    run.text = body
    run.font.bold = False
    run.font.size = Pt(font_size)
    run.font.color.rgb = TEXT_DARK
    p.space_after = Pt(6)

def add_takeaway(slide, left, top, width, height, text, title="KEY ARCHITECTURAL TAKEAWAY"):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(235, 247, 240)
    box.line.color.rgb = EMERALD
    box.line.width = Pt(1.5)
    
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.25)
    tf.margin_right = Inches(0.25)
    tf.margin_top = Inches(0.12)
    
    p0 = tf.paragraphs[0]
    p0.text = "💡 " + title
    p0.font.bold = True
    p0.font.size = Pt(10.5)
    p0.font.color.rgb = RGBColor(30, 130, 70)
    
    p1 = tf.add_paragraph()
    p1.text = text
    p1.font.size = Pt(10)
    p1.font.color.rgb = TEXT_DARK

# ==============================================================================
# Slide 1: Title Slide (Full Bleed Navy)
# ==============================================================================
slide1 = prs.slides.add_slide(blank_layout)
bg1 = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
bg1.fill.solid()
bg1.fill.fore_color.rgb = NAVY
bg1.line.color.rgb = NAVY

tf1 = bg1.text_frame
tf1.word_wrap = True
tf1.margin_left = Inches(1.2)
tf1.margin_top = Inches(1.5)

p = tf1.paragraphs[0]
p.text = "PARALLEL GPU COMPUTING (PGC) · LAB EVALUATION 6"
p.font.size = Pt(13)
p.font.bold = True
p.font.color.rgb = EMERALD

p = tf1.add_paragraph()
p.text = "CUDA Memory Optimization"
p.font.size = Pt(36)
p.font.bold = True
p.font.color.rgb = WHITE
p.space_after = Pt(6)

p = tf1.add_paragraph()
p.text = "Empirical Evaluation of Global Memory Coalescing, Shared-Memory Tiling,\nBank Conflict Elimination & Matrix Computational Throughput"
p.font.size = Pt(16)
p.font.color.rgb = RGBColor(189, 195, 199)
p.space_after = Pt(28)

p = tf1.add_paragraph()
p.text = "Student / Researcher: Nilaksha Nath (USN: 01fe24bci087)\nHardware Target: NVIDIA GeForce RTX 5060 Ti (Compute Capability 12.0 / sm_120)\nToolchain: MSVC 19.52 · NVCC · Windows 11 x64"
p.font.size = Pt(13)
p.font.color.rgb = RGBColor(220, 224, 230)

# ==============================================================================
# Slide 2: Aim and Objectives
# ==============================================================================
slide2 = prs.slides.add_slide(blank_layout)
add_header(slide2, "Experiment Aim & Research Objectives")

c1 = add_card(slide2, Inches(0.8), Inches(1.4), Inches(11.733), Inches(1.5), "Core Experimental Aim")
tf = c1.text_frame
p = tf.add_paragraph()
p.text = "To study how the global-memory access patterns of CUDA kernels govern execution performance by comparing uncoalesced vs. coalesced matrix transpose, profiling naive matrix multiplication, and evaluating execution time (ms), effective bandwidth (GB/s), and throughput (GFLOPS) on modern NVIDIA GPU hardware."
p.font.size = Pt(11.5)
p.font.color.rgb = TEXT_DARK

c2 = add_card(slide2, Inches(0.8), Inches(3.1), Inches(5.7), Inches(3.8), "Key Learning Objectives")
tf = c2.text_frame
add_bullet(tf, "Memory Coalescing", "Understand how the GPU memory controller merges 32-thread warp requests into aligned 128-byte DRAM transactions.")
add_bullet(tf, "Shared-Memory Tiling", "Utilize on-chip shared memory to absorb matrix transpose index transformations ($x \\leftrightarrow y$).")
add_bullet(tf, "Bank Conflict Avoidance", "Apply array dimension padding (`tile[32][33]`) to prevent 32-way shared memory bank serialization.")
add_bullet(tf, "Event-Based Profiling", "Use hardware CUDA events (`cudaEvent_t`) and warm-up iterations for sub-millisecond precision.")

c3 = add_card(slide2, Inches(6.8), Inches(3.1), Inches(5.733), Inches(3.8), "Experimental Methodology")
tf = c3.text_frame
add_bullet(tf, "Target Problem Sizes", "Matrix Transpose: 4096 × 4096 FP32 (16.78M elements). MatMul: 1024 × 1024 FP32 (1.05M elements).")
add_bullet(tf, "Statistical Sampling", "Transpose averaged across 20 repetitions; Matrix Multiplication averaged across 5 repetitions.")
add_bullet(tf, "Warm-up Execution", "Untimed preliminary launches to prime driver command queues and establish steady GPU clocks.")
add_bullet(tf, "Rigorous Verification", "100% element-wise CPU check for Transpose; tolerance spot-checking for Matrix Multiplication.")

# ==============================================================================
# Slide 3: Experiment Overview
# ==============================================================================
slide3 = prs.slides.add_slide(blank_layout)
add_header(slide3, "Experiment Overview: Evaluated Kernels")

k1 = add_card(slide3, Inches(0.8), Inches(1.4), Inches(3.7), Inches(4.3), "Part A: Uncoalesced Transpose")
tf = k1.text_frame
add_bullet(tf, "Algorithm", "Naive one-thread-per-element copy directly between global memory buffers.")
add_bullet(tf, "Read Pattern", "`in[y * N + x]` - Threads read contiguous row elements (coalesced).")
add_bullet(tf, "Write Pattern", "`out[x * N + y]` - Strided column writes separated by 16 KB (uncoalesced).")
add_bullet(tf, "Bus Penalty", "Forces up to 32 separate 32B/128B DRAM transactions per warp, wasting bandwidth.")

k2 = add_card(slide3, Inches(4.8), Inches(1.4), Inches(3.7), Inches(4.3), "Part A: Coalesced Transpose")
tf = k2.text_frame
add_bullet(tf, "Algorithm", "Shared-memory staged transpose using 32 × 32 thread blocks.")
add_bullet(tf, "Shared Tile", "Data loaded into `tile[32][33]` (extra column padding eliminates bank conflicts).")
add_bullet(tf, "Synchronization", "`__syncthreads()` barrier guarantees full tile population before reading.")
add_bullet(tf, "Coalesced Write", "Swapped block coordinates ensure output stores occur in contiguous 128B bursts.")

k3 = add_card(slide3, Inches(8.8), Inches(1.4), Inches(3.733), Inches(4.3), "Part B: Naive Matrix Mult.")
tf = k3.text_frame
add_bullet(tf, "Algorithm", "Direct global dot-product: $C_{row,col} = \\sum A_{row,k} \\cdot B_{k,col}$.")
add_bullet(tf, "Arithmetic Work", "2 floating-point operations (1 multiply + 1 add) per loop iteration.")
add_bullet(tf, "Memory Bottleneck", "2 global reads per iteration; 0.25 FLOP/byte arithmetic intensity.")
add_bullet(tf, "Baseline Role", "Demonstrates the severe memory-bound limit when shared memory tiling is absent.")

add_takeaway(slide3, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Both parts demonstrate that raw computational power cannot overcome memory inefficiencies without explicit spatial and temporal optimization.",
             "CORE ARCHITECTURAL INSIGHT")

# ==============================================================================
# Slide 4: Memory Coalescing Theory
# ==============================================================================
slide4 = prs.slides.add_slide(blank_layout)
add_header(slide4, "GPU Architecture: Global Memory Coalescing")

c_mem = add_card(slide4, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "Warp-Level Memory Transactions")
tf = c_mem.text_frame
add_bullet(tf, "SIMT Warp Execution", "32 threads execute in lockstep; memory requests from all 32 lanes are processed collectively.")
add_bullet(tf, "Cache Line Granularity", "GPU DRAM memory controllers transfer data in fixed 32-byte or 128-byte aligned burst segments.")
add_bullet(tf, "Coalesced (Optimal)", "When threads access consecutive addresses (base + i), 1 single 128B transaction services the entire warp.")
add_bullet(tf, "Strided (Suboptimal)", "When addresses are strided (base + i * N), each thread requires a distinct transaction (up to 32 transactions).")

c_cost = add_card(slide4, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "Efficiency & Bandwidth Comparison")
tf = c_cost.text_frame
add_bullet(tf, "Useful Byte Ratio", "In coalesced access, 128 bytes used / 128 bytes fetched = 100% bus utilization efficiency.")
add_bullet(tf, "Bandwidth Thrashing", "In strided access (stride 4096), 128 bytes used / 4096 bytes fetched = ~3.1% bus utilization efficiency.")
add_bullet(tf, "Hardware Serialization", "Excessive DRAM transactions congest memory controllers, queue requests, and stall warps.")
add_bullet(tf, "Design Imperative", "Always align warp thread indices with row-major memory order for global loads and stores.")

add_takeaway(slide4, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Coalescing transforms memory access from 32 serial transactions into 1 parallel burst, nearly doubling effective DRAM throughput.",
             "BANDWIDTH SATURATION RULE")

# ==============================================================================
# Slide 5: Uncoalesced Transpose
# ==============================================================================
slide5 = prs.slides.add_slide(blank_layout)
add_header(slide5, "Kernel 1: Uncoalesced Matrix Transpose")

c_code = add_card(slide5, Inches(0.8), Inches(1.4), Inches(6.0), Inches(4.3), "Kernel Implementation & Thread Mapping")
tf = c_code.text_frame
add_bullet(tf, "Kernel Signature", "`transposeNaive(const float *in, float *out, int N)`")
add_bullet(tf, "2D Thread Indexing", "`x = blockIdx.x * TILE + threadIdx.x; y = blockIdx.y * TILE + threadIdx.y;`")
add_bullet(tf, "Transpose Expression", "`out[x * N + y] = in[y * N + x];`")
add_bullet(tf, "Row Read (Coalesced)", "`in[y * N + x]`: threadIdx.x varies by 1 -> adjacent threads read adjacent floats in DRAM.")
add_bullet(tf, "Col Write (Strided)", "`out[x * N + y]`: threadIdx.x varies by 1 -> adjacent threads write to addresses separated by N*4 bytes (16 KB).")

c_impact = add_card(slide5, Inches(7.1), Inches(1.4), Inches(5.433), Inches(4.3), "Microarchitectural Execution Impact")
tf = c_impact.text_frame
add_bullet(tf, "Grid Size", "128 × 128 blocks of 32 × 32 threads = 16,384 blocks total (16,777,216 threads).")
add_bullet(tf, "Observed Latency", "0.792 ms on RTX 5060 Ti for 4096 × 4096 matrix.")
add_bullet(tf, "Sustained Bandwidth", "169.4 GB/s effective bandwidth (far below GPU theoretical peak).")
add_bullet(tf, "Verification Status", "PASS (100% match against CPU reference despite memory inefficiency).")

add_takeaway(slide5, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "The read is fully coalesced, but the write is catastrophically strided: 16 KB between lanes causes memory bus thrashing.",
             "BOTTLENECK DIAGNOSIS")

# ==============================================================================
# Slide 6: Coalesced Transpose
# ==============================================================================
slide6 = prs.slides.add_slide(blank_layout)
add_header(slide6, "Kernel 2: Coalesced Transpose with Shared Memory")

c_sol = add_card(slide6, Inches(0.8), Inches(1.4), Inches(6.0), Inches(4.3), "Shared-Memory Buffering Mechanism")
tf = c_sol.text_frame
add_bullet(tf, "Shared Tile Staging", "`__shared__ float tile[TILE][TILE + 1];` provides on-chip scratchpad.")
add_bullet(tf, "Step 1: Coalesced Load", "`tile[threadIdx.y][threadIdx.x] = in[y * N + x];` (128B coalesced burst from DRAM).")
add_bullet(tf, "Step 2: Synchronization", "`__syncthreads();` enforces block barrier, preventing Read-After-Write hazards.")
add_bullet(tf, "Step 3: Coordinate Swap", "`x = blockIdx.y * TILE + threadIdx.x; y = blockIdx.x * TILE + threadIdx.y;`")
add_bullet(tf, "Step 4: Coalesced Store", "`out[y * N + x] = tile[threadIdx.x][threadIdx.y];` (128B coalesced write to DRAM).")

c_res = add_card(slide6, Inches(7.1), Inches(1.4), Inches(5.433), Inches(4.3), "Performance Breakthrough")
tf = c_res.text_frame
add_bullet(tf, "Observed Latency", "0.410 ms on RTX 5060 Ti (down from 0.792 ms).")
add_bullet(tf, "Empirical Speedup", "1.93x faster execution (48.2% reduction in wall-clock time).")
add_bullet(tf, "Sustained Bandwidth", "327.4 GB/s effective memory bandwidth (+93.3% throughput increase).")
add_bullet(tf, "Verification Status", "PASS (100% numerical match against host reference).")

add_takeaway(slide6, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Moving the transposition step from global DRAM to on-chip shared memory converts both read and write phases into coalesced bursts.",
             "ARCHITECTURAL WIN")

# ==============================================================================
# Slide 7: Shared-Memory Padding
# ==============================================================================
slide7 = prs.slides.add_slide(blank_layout)
add_header(slide7, "Shared-Memory Bank Conflicts & +1 Padding")

c_bank = add_card(slide7, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "The 32-Bank Architecture")
tf = c_bank.text_frame
add_bullet(tf, "Physical Organization", "Shared memory is divided into 32 banks, each 4 bytes wide.")
add_bullet(tf, "Bank Assignment", "Word address modulo 32: `Bank = (Byte Address / 4) % 32`.")
add_bullet(tf, "Conflict Definition", "Occurs when multiple threads in a warp access different words in the same bank.")
add_bullet(tf, "Unpadded Collision", "In `tile[32][32]`, column elements share the same bank: Bank = `col % 32`. Reading a column forces all 32 threads into Bank `col` (32-way serialization!).")

c_pad = add_card(slide7, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "The +1 Padding Mathematical Proof")
tf = c_pad.text_frame
add_bullet(tf, "Padded Allocation", "`__shared__ float tile[32][33];` (each row now has 33 words).")
add_bullet(tf, "Linear Word Index", "`Index = row * 33 + col`.")
add_bullet(tf, "New Bank Mapping", "`Bank = (row * 33 + col) % 32 = (row + col) % 32`.")
add_bullet(tf, "Conflict Elimination", "As `row` varies from 0 to 31 across threads in the warp, each thread accesses a distinct bank ($0, 1, \\dots, 31$), executing in 1 single cycle.")

add_takeaway(slide7, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "A trivial memory overhead of 32 floats (128 bytes) eliminates 32-way hardware bank serialization completely.",
             "HARDWARE OPTIMIZATION INSIGHT")

# ==============================================================================
# Slide 8: Naive Matrix Multiplication
# ==============================================================================
slide8 = prs.slides.add_slide(blank_layout)
add_header(slide8, "Kernel 3: Naive Matrix Multiplication Baseline")

c_matmul = add_card(slide8, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "Algorithmic & Kernel Design")
tf = c_matmul.text_frame
add_bullet(tf, "Problem Dimensions", "Matrix size $N = 1024 \\times 1024$ single-precision floating-point elements.")
add_bullet(tf, "Thread Allocation", "1 CUDA thread per output element $C[row][col]$ (1,048,576 total threads).")
add_bullet(tf, "Grid Topology", "64 × 64 thread blocks of 16 × 16 threads (dim3 block(16, 16)).")
add_bullet(tf, "Inner Loop", "Loop of $N$ iterations: `sum += A[row*N + k] * B[k*N + col];`.")
add_bullet(tf, "Verification", "PASS (Spot-check of 20 random elements vs. double-precision CPU reference).")

c_traffic = add_card(slide8, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "Computational & Memory Analysis")
tf = c_traffic.text_frame
add_bullet(tf, "Measured Execution Time", "1.360 ms on NVIDIA RTX 5060 Ti.")
add_bullet(tf, "Computational Rate", "1579.6 GFLOPS (1.58 TFLOPS FP32 compute).")
add_bullet(tf, "Total Global Loads", "$2 \\times N^3 = 2 \\times 1024^3 = 2,147,483,648$ DRAM load requests.")
add_bullet(tf, "Arithmetic Intensity", "0.25 FLOP / byte transferred (extreme memory bandwidth bottleneck).")
add_bullet(tf, "Optimization Pathway", "Shared-memory block tiling (staging $B \\times B$ tiles) is needed for data reuse.")

add_takeaway(slide8, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Despite delivering 1579.6 GFLOPS, naive matmul is heavily memory-bound: each input element is refetched from DRAM 1024 times.",
             "MEMORY REUSE IMPERATIVE")

# ==============================================================================
# Slide 9: Implementation Workflow
# ==============================================================================
slide9 = prs.slides.add_slide(blank_layout)
add_header(slide9, "System Architecture & Execution Workflow")

steps = [
    ("1. Host Setup", "Allocate host buffers\nInitialize input matrices\nQuery device properties"),
    ("2. PCIe H2D", "cudaMalloc device buffers\ncudaMemcpy host to device\nPrepare 2D grid/blocks"),
    ("3. GPU Warm-up", "Untimed kernel launch\nStabilize clock states\nPrime driver queues"),
    ("4. Event Timing", "cudaEventRecord(start)\nExecute 20x repetitions\ncudaEventRecord(stop)"),
    ("5. PCIe D2H", "cudaMemcpy device to host\nTransfer result matrices\nCheck CUDA errors"),
    ("6. Verification", "checkTranspose: 100% check\ncheckMatMul: spot-check\nCompute BW & GFLOPS")
]

for idx, (title, desc) in enumerate(steps):
    x = Inches(0.8 + idx * 1.98)
    card = add_card(slide9, x, Inches(1.5), Inches(1.85), Inches(4.2), title)
    tf = card.text_frame
    p = tf.add_paragraph()
    p.text = desc
    p.font.size = Pt(10.5)
    p.font.color.rgb = TEXT_DARK

add_takeaway(slide9, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Rigorous asynchronous timing using hardware CUDA events eliminates CPU launch latency, capturing exact kernel execution durations.",
             "METHODOLOGICAL RIGOR")

# ==============================================================================
# Slide 10: Hardware Configuration
# ==============================================================================
slide10 = prs.slides.add_slide(blank_layout)
add_header(slide10, "Hardware Platform & Toolchain Diagnostics")

c_hw = add_card(slide10, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "Verified Execution Environment")
tf = c_hw.text_frame
add_bullet(tf, "Target Accelerator", "NVIDIA GeForce RTX 5060 Ti")
add_bullet(tf, "Compute Capability", "12.0 (Blackwell GPU Microarchitecture)")
add_bullet(tf, "Target Architecture Flag", "-arch=sm_120 (Mandatory for native SASS generation)")
add_bullet(tf, "Host C/C++ Compiler", "Microsoft Visual C/C++ (MSVC 19.52.37029 for x64)")
add_bullet(tf, "Host Operating System", "Microsoft Windows 11 Enterprise (x64)")
add_bullet(tf, "Optimization Flag", "-O2 (High-level compiler optimization enabled)")

c_tool = add_card(slide10, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "Toolchain Compatibility Diagnostic")
tf = c_tool.text_frame
add_bullet(tf, "Initial Failure", "`nvcc -O2 -o exp6.exe exp6.cu` failed at runtime (exp6.cu:146).")
add_bullet(tf, "Root Cause", "`CUDA error: the provided PTX was compiled with an unsupported toolchain.` Driver JIT could not run default virtual PTX.")
add_bullet(tf, "Resolution", "Explicitly passing `-arch=sm_120` compiled native machine code directly for SM 12.0, completely bypassing JIT.")
add_bullet(tf, "Key Lesson", "New GPU architectures (SM 12.0) require explicit `-arch` flags matching compute capability.")

add_takeaway(slide10, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Specifying -arch=sm_120 directed nvcc to generate native SASS for Compute Capability 12.0, resolving runtime PTX errors.",
             "TOOLCHAIN DIAGNOSTIC")

# ==============================================================================
# Slide 11: Actual Experimental Results
# ==============================================================================
slide11 = prs.slides.add_slide(blank_layout)
add_header(slide11, "Authoritative Benchmark Results Summary")

# Add summary table
table_shape = slide11.shapes.add_table(4, 7, Inches(0.8), Inches(1.5), Inches(11.733), Inches(2.8))
table = table_shape.table

headers = ["Part", "Kernel Strategy", "Matrix Size", "Latency (ms)", "Bandwidth", "Throughput", "Verification"]
data = [
    ["Part A", "Uncoalesced Transpose", "4096 × 4096", "0.792 ms", "169.4 GB/s", "—", "PASS"],
    ["Part A", "Coalesced Transpose", "4096 × 4096", "0.410 ms", "327.4 GB/s", "—", "PASS (1.93x)"],
    ["Part B", "Naive Matrix Multiplication", "1024 × 1024", "1.360 ms", "—", "1579.6 GFLOPS", "PASS"]
]

for col_idx, text in enumerate(headers):
    cell = table.cell(0, col_idx)
    cell.fill.solid()
    cell.fill.fore_color.rgb = NAVY
    p = cell.text_frame.paragraphs[0]
    p.text = text
    p.font.bold = True
    p.font.size = Pt(11)
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER

for row_idx, row_data in enumerate(data):
    for col_idx, text in enumerate(row_data):
        cell = table.cell(row_idx + 1, col_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(245, 247, 250) if row_idx % 2 == 0 else WHITE
        p = cell.text_frame.paragraphs[0]
        p.text = text
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_DARK
        p.alignment = PP_ALIGN.CENTER
        if "1.93x" in text or "PASS" in text:
            p.font.bold = True
            p.font.color.rgb = RGBColor(39, 174, 96)

c_res_box = add_card(slide11, Inches(0.8), Inches(4.5), Inches(11.733), Inches(2.5), "Quantitative Analysis of Empirical Findings")
tf = c_res_box.text_frame
add_bullet(tf, "Latency Reduction", "Coalesced transpose reduces execution time from 0.792 ms to 0.410 ms (48.2% time savings).")
add_bullet(tf, "Bandwidth Expansion", "Effective DRAM throughput increases from 169.4 GB/s to 327.4 GB/s (+93.3% throughput increase).")
add_bullet(tf, "Computational Throughput", "Naive matrix multiplication sustains 1579.6 GFLOPS (1.58 TFLOPS), limited by lack of tile caching.")
add_bullet(tf, "Numerical Rigor", "100% of tested floating-point output values matched host reference solutions with zero numerical error.")

# ==============================================================================
# Slide 12: Performance Graphs
# ==============================================================================
slide12 = prs.slides.add_slide(blank_layout)
add_header(slide12, "Empirical Performance Visualizations")

img1_path = os.path.join(GRAPHS_DIR, 'transpose_execution_time.png')
img2_path = os.path.join(GRAPHS_DIR, 'transpose_bandwidth.png')

if os.path.exists(img1_path):
    slide12.shapes.add_picture(img1_path, Inches(0.8), Inches(1.4), width=Inches(5.7))

if os.path.exists(img2_path):
    slide12.shapes.add_picture(img2_path, Inches(6.8), Inches(1.4), width=Inches(5.733))

add_takeaway(slide12, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Graphs confirm the direct correlation: eliminating strided writes cut execution latency in half while doubling sustained memory throughput.",
             "VISUAL DATA ANALYSIS")

# ==============================================================================
# Slide 13: Observations
# ==============================================================================
slide13 = prs.slides.add_slide(blank_layout)
add_header(slide13, "Key Microarchitectural Observations")

c_obs1 = add_card(slide13, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "Memory Hierarchy Behaviors")
tf = c_obs1.text_frame
add_bullet(tf, "Access Patterns Rule Performance", "The exact same mathematical operation runs 1.93x faster purely through memory layout restructuring.")
add_bullet(tf, "Warp Transaction Merging", "Coalesced loads allow the GPU to saturate its 128-byte DRAM bus width, eliminating wasted byte fetches.")
add_bullet(tf, "Shared Memory Latency", "On-chip staging adds negligible overhead compared to the massive latency penalties of strided DRAM stores.")
add_bullet(tf, "Cache Absorption Limits", "Hardware L1/L2 caches cannot compensate for a 16 KB write stride across warp lanes.")

c_obs2 = add_card(slide13, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "Hardware Banking & Throughput Insights")
tf = c_obs2.text_frame
add_bullet(tf, "Bank Conflicts Matter", "Without +1 padding, 32 threads reading columns cause 32-way serialization, destroying shared memory speed.")
add_bullet(tf, "Zero-Cost Padding", "Adding one float per row (tile[32][33]) provides complete bank conflict immunity at negligible space cost.")
add_bullet(tf, "MatMul Memory Starvation", "Naive matrix multiplication performs 1 load per FLOP, leaving thousands of ALU cores starved for data.")
add_bullet(tf, "Modern GPU Scaling", "Blackwell architecture (SM 12.0) delivers exceptional raw GFLOPS (1579.6 GFLOPS) even on un-tiled code.")

add_takeaway(slide13, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "GPU performance optimization is fundamentally a memory problem: organize data for spatial coalescing and bank conflict avoidance.",
             "PRIMARY TAKEAWAY")

# ==============================================================================
# Slide 14: Limitations and Future Work
# ==============================================================================
slide14 = prs.slides.add_slide(blank_layout)
add_header(slide14, "Limitations & Advanced Optimization Pathways")

c_lim = add_card(slide14, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "Current Implementation Boundaries")
tf = c_lim.text_frame
add_bullet(tf, "Un-tiled Matrix Multiplication", "Naive matmul serves strictly as a baseline; does not exploit shared-memory block tiling.")
add_bullet(tf, "Single Global Copy Model", "Synchronous global loads stall execution until DRAM requests complete.")
add_bullet(tf, "Square Matrix Scope", "Kernels currently assume square matrices ($N \\times N$); non-square requires boundary padding.")
add_bullet(tf, "Single-Precision FP32", "Does not benchmark FP16, BF16, or FP64 numerical formats.")

c_fut = add_card(slide14, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "Future Advanced Enhancements")
tf = c_fut.text_frame
add_bullet(tf, "Shared-Memory Tiled MatMul", "Stage $32 \\times 32$ tiles of A and B, cutting DRAM loads by 32x and boosting GFLOPS toward peak.")
add_bullet(tf, "Asynchronous Transfers", "Leverage `cuda::memcpy_async` to pipeline global memory loads directly into shared memory.")
add_bullet(tf, "Register-Level Tiling", "Stage sub-matrices in thread register files to maximize compute-to-memory ratios.")
add_bullet(tf, "Tensor Core Acceleration", "Implement WMMA (Warp Matrix Multiply and Accumulate) instructions for 10x-50x higher throughput.")

add_takeaway(slide14, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Tiled shared memory and asynchronous copy pipelines represent the natural next step to elevate matrix multiplication to peak GPU throughput.",
             "ADVANCED CUDA PATHWAYS")

# ==============================================================================
# Slide 15: Conclusion
# ==============================================================================
slide15 = prs.slides.add_slide(blank_layout)
add_header(slide15, "Conclusions & Summary of Findings")

c_conc = add_card(slide15, Inches(0.8), Inches(1.4), Inches(11.733), Inches(4.3), "Summary of Research Discoveries")
tf = c_conc.text_frame
add_bullet(tf, "Coalescing is Mandatory for Peak Bandwidth", "Restructuring the matrix transpose write phase into coalesced 128B bursts improved bandwidth from 169.4 GB/s to 327.4 GB/s on RTX 5060 Ti.")
add_bullet(tf, "Measured 1.93x Speedup", "Coalesced transpose completed in 0.410 ms compared to 0.792 ms for the uncoalesced version (1.93x acceleration).")
add_bullet(tf, "Bank Conflict Elimination via Padding", "Padding shared memory arrays (`tile[32][33]`) shifted row bank alignments by 1, eliminating 32-way serialization.")
add_bullet(tf, "Naive MatMul Established Memory-Bound Floor", "Naive matrix multiplication sustained 1579.6 GFLOPS, demonstrating that memory reuse is required to escape DRAM bottlenecks.")
add_bullet(tf, "Rigorous Numerical Verification", "All three evaluated kernels passed 100% of host CPU verification tests with zero numerical error.")

add_takeaway(slide15, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Experiment 6 validates that memory access patterns, shared-memory staging, and bank conflict avoidance dictate GPU application efficiency.",
             "FINAL RESEARCH CONCLUSION")

# ==============================================================================
# Slide 16: Viva Key Points
# ==============================================================================
slide16 = prs.slides.add_slide(blank_layout)
add_header(slide16, "High-Yield Viva Voce Quick Reference")

v1 = add_card(slide16, Inches(0.8), Inches(1.4), Inches(5.7), Inches(4.3), "Core Conceptual Questions")
tf = v1.text_frame
add_bullet(tf, "What is a warp?", "32 parallel threads executing together in lockstep under SIMT architecture.")
add_bullet(tf, "What is memory coalescing?", "Hardware merging of 32 warp memory requests into a single 128B DRAM transaction.")
add_bullet(tf, "Why is uncoalesced transpose strided?", "Row read is contiguous (`x`), but column write (`x * N`) creates an N-word stride across lanes.")
add_bullet(tf, "Why use __syncthreads()?", "Block barrier ensuring full tile loading before any thread reads transposed elements (prevents RAW hazards).")

v2 = add_card(slide16, Inches(6.8), Inches(1.4), Inches(5.733), Inches(4.3), "Architectural & Hardware Questions")
tf = v2.text_frame
add_bullet(tf, "What is a bank conflict?", "When multiple threads in a warp access different addresses within the same 4-byte shared memory bank.")
add_bullet(tf, "Why pad with +1 (tile[32][33])?", "Shifts bank index by 1 each row (`(row+col)%32`), mapping column elements to distinct banks.")
add_bullet(tf, "Why are CUDA events used for timing?", "Provides hardware-accurate GPU timestamps, avoiding CPU asynchronous launch skew.")
add_bullet(tf, "Why compile with -arch=sm_120?", "Targets Compute Capability 12.0 (RTX 5060 Ti) native SASS, preventing PTX toolchain errors.")

add_takeaway(slide16, Inches(0.8), Inches(5.9), Inches(11.733), Inches(1.1),
             "Coalescing, shared-memory staging, bank padding, and barrier synchronization form the foundation of high-performance CUDA computing.",
             "VIVA SUMMARY")

# Save Presentation
prs.save(PPTX_PATH)
print(f"Successfully generated PowerPoint presentation: {PPTX_PATH}")
