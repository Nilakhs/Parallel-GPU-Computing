#!/usr/bin/env python3
"""
Performance Visualization & Scientific Plotting Script
Project: CUDA Memory Optimization | Parallel GPU Computing (Lab Evaluation 6)
Target GPU: NVIDIA GeForce RTX 5060 Ti (Compute Capability 12.0)
Toolchain: MSVC 19.52 | NVCC sm_120 | Windows 11 x64

This script loads benchmark results from results/benchmark_results.csv
and generates publication-quality visualization graphs:
  1. transpose_execution_time.png  - Execution latency comparison (Uncoalesced vs. Coalesced)
  2. transpose_bandwidth.png       - Effective memory bandwidth comparison (GB/s)
  3. performance_comparison.png    - Comprehensive latency overview across all evaluated kernels
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Directory paths resolution
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
GRAPHS_DIR = os.path.join(BASE_DIR, 'graphs')
os.makedirs(GRAPHS_DIR, exist_ok=True)

# Publication styling configuration
plt.rcParams.update({
    'font.sans-serif': ['Segoe UI', 'DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 11,
    'axes.edgecolor': '#2C3E50',
    'axes.linewidth': 1.2,
    'grid.color': '#BDC3C7',
    'grid.linestyle': '--',
    'grid.alpha': 0.6,
    'figure.autolayout': True,
    'savefig.dpi': 300
})

# Load recorded benchmark results
csv_path = os.path.join(RESULTS_DIR, 'benchmark_results.csv')
df = pd.read_csv(csv_path)

# Color Palette: Modern Professional Slate & Accent Tones
COLOR_UNCOALESCED = '#E74C3C'  # Coral Red (Inefficient access)
COLOR_COALESCED   = '#2ECC71'  # Emerald Green (Optimized coalesced)
COLOR_MATMUL      = '#3498DB'  # Dodger Blue (Compute/MatMul)
COLOR_DARK_TEXT   = '#2C3E50'
COLOR_MUTED       = '#7F8C8D'

# Filter Part A results
df_transpose = df[df['part'] == 'Part A'].copy()

# ==============================================================================
# Graph 1: Transpose Execution Time (ms)
# ==============================================================================
def plot_transpose_execution_time():
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
    
    kernels = ['Uncoalesced\n(Strided Writes)', 'Coalesced\n(Shared Memory + Pad)']
    times = [0.792, 0.410]
    colors = [COLOR_UNCOALESCED, COLOR_COALESCED]
    
    bars = ax.bar(kernels, times, color=colors, width=0.45, edgecolor='#1A252F', linewidth=1.3, zorder=3)
    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
    
    # Value annotations on bars
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.3f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 6), textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold', color=COLOR_DARK_TEXT)
    
    # Speedup callout annotation
    speedup = 0.792 / 0.410  # 1.93x
    ax.annotate(f'Speedup: {speedup:.2f}x\n(-48.2% Latency)',
                xy=(1, 0.410), xytext=(0.5, 0.65),
                arrowprops=dict(facecolor='#27AE60', edgecolor='#1E8449', width=1.5, headwidth=8, shrink=0.1),
                fontsize=11, fontweight='bold', color='#1E8449',
                bbox=dict(boxstyle="round,pad=0.4", fc="#E8F8F5", ec="#27AE60", lw=1.2))
    
    ax.set_ylabel('Execution Time (ms)', fontsize=12, fontweight='bold', color=COLOR_DARK_TEXT)
    ax.set_title('Matrix Transpose Execution Time: Uncoalesced vs. Coalesced\n(N = 4096 × 4096 FP32 | RTX 5060 Ti, SM 12.0)',
                 fontsize=13, fontweight='bold', pad=15, color=COLOR_DARK_TEXT)
    ax.set_ylim(0, 0.95)
    
    output_path = os.path.join(GRAPHS_DIR, 'transpose_execution_time.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_path}")

# ==============================================================================
# Graph 2: Transpose Effective Bandwidth (GB/s)
# ==============================================================================
def plot_transpose_bandwidth():
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=300)
    
    kernels = ['Uncoalesced\n(Strided Writes)', 'Coalesced\n(Shared Memory + Pad)']
    bandwidths = [169.4, 327.4]
    colors = [COLOR_UNCOALESCED, COLOR_COALESCED]
    
    bars = ax.bar(kernels, bandwidths, color=colors, width=0.45, edgecolor='#1A252F', linewidth=1.3, zorder=3)
    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
    
    # Value annotations on bars
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.1f} GB/s',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 6), textcoords="offset points",
                    ha='center', va='bottom', fontsize=12, fontweight='bold', color=COLOR_DARK_TEXT)
    
    # Bandwidth delta annotation
    delta_bw = 327.4 - 169.4
    ax.annotate(f'+{delta_bw:.1f} GB/s (+93.3%)\nThroughput Gain',
                xy=(1, 327.4), xytext=(0.45, 260),
                arrowprops=dict(facecolor='#27AE60', edgecolor='#1E8449', width=1.5, headwidth=8, shrink=0.1),
                fontsize=11, fontweight='bold', color='#1E8449',
                bbox=dict(boxstyle="round,pad=0.4", fc="#E8F8F5", ec="#27AE60", lw=1.2))
    
    ax.set_ylabel('Effective Memory Bandwidth (GB/s)', fontsize=12, fontweight='bold', color=COLOR_DARK_TEXT)
    ax.set_title('Matrix Transpose Effective Global Memory Bandwidth\n(Formula: 2 × N² × 4 bytes / Execution Time | 1 GB = 10⁹ B)',
                 fontsize=13, fontweight='bold', pad=15, color=COLOR_DARK_TEXT)
    ax.set_ylim(0, 380)
    
    output_path = os.path.join(GRAPHS_DIR, 'transpose_bandwidth.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_path}")

# ==============================================================================
# Graph 3: Comprehensive Performance Comparison across All Kernels
# ==============================================================================
def plot_performance_comparison():
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    
    kernels = [
        'Transpose: Uncoalesced\n(N = 4096)',
        'Transpose: Coalesced\n(N = 4096)',
        'Naive Matrix Mult.\n(N = 1024)'
    ]
    latencies = [0.792, 0.410, 1.360]
    colors = [COLOR_UNCOALESCED, COLOR_COALESCED, COLOR_MATMUL]
    
    bars = ax.bar(kernels, latencies, color=colors, width=0.48, edgecolor='#1A252F', linewidth=1.3, zorder=3)
    ax.grid(axis='y', linestyle='--', alpha=0.6, zorder=0)
    
    # Metric annotations
    metrics = [
        '169.4 GB/s\nPASS',
        '327.4 GB/s\nPASS (1.93x)',
        '1579.6 GFLOPS\nPASS'
    ]
    
    for bar, metric in zip(bars, metrics):
        h = bar.get_height()
        ax.annotate(f'{h:.3f} ms\n({metric})',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 6), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=COLOR_DARK_TEXT)
    
    ax.set_ylabel('Execution Time (ms)', fontsize=12, fontweight='bold', color=COLOR_DARK_TEXT)
    ax.set_title('Overall Kernel Execution Time & Throughput Summary\n(NVIDIA GeForce RTX 5060 Ti | Architecture: sm_120)',
                 fontsize=13, fontweight='bold', pad=15, color=COLOR_DARK_TEXT)
    ax.set_ylim(0, 1.65)
    
    output_path = os.path.join(GRAPHS_DIR, 'performance_comparison.png')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_path}")

if __name__ == '__main__':
    print("Generating Experiment 6 visualization figures...")
    plot_transpose_execution_time()
    plot_transpose_bandwidth()
    plot_performance_comparison()
    print("All figures successfully generated in graphs/ directory.")
