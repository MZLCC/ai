import torch
import time
import numpy as np

# Set up CPU and GPU devices
cpu_device = torch.device("cpu")
gpu_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

if gpu_device.type == "mps":
    print("MPS (GPU) device is available. Benchmarking on both CPU and GPU.")
else:
    print("MPS (GPU) device not found. Benchmarking on CPU only.")

# Define the matrix size for the benchmark
matrix_size = 8192
print(f"\nBenchmarking matrix multiplication ({matrix_size}x{matrix_size}) on CPU and GPU...")

# --- CPU Benchmark ---
print("\n--- Running on CPU ---")
a_cpu = torch.randn(matrix_size, matrix_size, device=cpu_device)
b_cpu = torch.randn(matrix_size, matrix_size, device=cpu_device)

# Warm-up the CPU
for _ in range(3):
    torch.matmul(a_cpu, b_cpu)

# Time the matrix multiplication
num_runs_cpu = 5
start_time_cpu = time.time()
for _ in range(num_runs_cpu):
    torch.matmul(a_cpu, b_cpu)
end_time_cpu = time.time()
duration_cpu = end_time_cpu - start_time_cpu

# Calculate CPU TFLOPS
num_operations = num_runs_cpu * 2 * matrix_size**3
tflops_cpu = (num_operations / duration_cpu) / 1e12

print(f"CPU benchmark completed in {duration_cpu:.2f} seconds.")
print(f"Estimated CPU performance: {tflops_cpu:.2f} TFLOPS")


# --- GPU Benchmark ---
if gpu_device.type == "mps":
    print("\n--- Running on GPU (MPS) ---")
    a_gpu = torch.randn(matrix_size, matrix_size, device=gpu_device)
    b_gpu = torch.randn(matrix_size, matrix_size, device=gpu_device)

    # Warm-up the GPU
    for _ in range(5):
        torch.matmul(a_gpu, b_gpu)

    # Synchronize before starting the timer to ensure all operations are complete
    torch.mps.synchronize()
    start_time_gpu = time.time()
    num_runs_gpu = 5
    for _ in range(num_runs_gpu):
        torch.matmul(a_gpu, b_gpu)
    torch.mps.synchronize() # Wait for GPU operations to finish before stopping timer
    end_time_gpu = time.time()
    duration_gpu = end_time_gpu - start_time_gpu

    # Calculate GPU TFLOPS
    num_operations = num_runs_gpu * 2 * matrix_size**3
    tflops_gpu = (num_operations / duration_gpu) / 1e12
    
    print(f"GPU benchmark completed in {duration_gpu:.2f} seconds.")
    print(f"Estimated GPU performance: {tflops_gpu:.2f} TFLOPS")

    # --- Comparison ---
    print("\n--- Performance Comparison ---")
    speed_factor = duration_cpu / duration_gpu
    print(f"The GPU is approximately {speed_factor:.2f}x faster than the CPU for this task.")
    
# Clean up tensors
del a_cpu, b_cpu
if gpu_device.type == "mps":
    del a_gpu, b_gpu
    torch.mps.empty_cache()
