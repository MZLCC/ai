import torch
import time

def benchmark_mps(size, dtype=torch.float32, iterations=3):
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS device not available.")
    
    a = torch.randn(size, size, dtype=dtype, device='mps').contiguous()
    b = torch.randn(size, size, dtype=dtype, device='mps').contiguous()
    
    # 预热
    for _ in range(3):
        c = torch.matmul(a, b)
    torch.mps.synchronize()
    
    # 基准测试
    torch.mps.synchronize()
    start_time = time.perf_counter()
    
    for _ in range(iterations):
        c = torch.matmul(a, b)
    
    torch.mps.synchronize()
    end_time = time.perf_counter()
    
    # 计算时间和性能
    elapsed_sec = end_time - start_time
    elapsed_ms = elapsed_sec * 1000  # 转换为毫秒
    flops = 2 * size ** 3 * iterations
    tflops = flops / (elapsed_sec * 1e12)  # 保持使用秒计算TFLOPS
    
    return tflops, elapsed_ms

def benchmark_cpu(size, dtype=torch.float32, iterations=3):
    # 在CPU上创建张量
    a = torch.randn(size, size, dtype=dtype, device='cpu').contiguous()
    b = torch.randn(size, size, dtype=dtype, device='cpu').contiguous()

    # 预热
    for _ in range(3):
        c = torch.matmul(a, b)

    # 基准测试
    start_time = time.perf_counter()

    for _ in range(iterations):
        c = torch.matmul(a, b)

    end_time = time.perf_counter()

    # 计算时间和性能
    elapsed_sec = end_time - start_time
    elapsed_ms = elapsed_sec * 1000  # 转换为毫秒
    flops = 2 * size ** 3 * iterations
    tflops = flops / (elapsed_sec * 1e12)  # 保持使用秒计算TFLOPS

    return tflops, elapsed_ms

def benchmark_cuda(size, dtype=torch.float32, iterations=3):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not available.")

    # 在CUDA设备上创建张量
    a = torch.randn(size, size, dtype=dtype, device='cuda').contiguous()
    b = torch.randn(size, size, dtype=dtype, device='cuda').contiguous()

    # 预热
    for _ in range(3):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()

    # 基准测试
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for _ in range(iterations):
        c = torch.matmul(a, b)

    torch.cuda.synchronize()
    end_time = time.perf_counter()

    # 计算时间和性能
    elapsed_sec = end_time - start_time
    elapsed_ms = elapsed_sec * 1000  # 转换为毫秒
    flops = 2 * size ** 3 * iterations
    tflops = flops / (elapsed_sec * 1e12)  # 保持使用秒计算TFLOPS

    return tflops, elapsed_ms

def benchmark_tpu(size, dtype=torch.float32, iterations=3):
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
    except ImportError:
        raise RuntimeError("PyTorch XLA not installed. Please install with: pip install torch-xla")

    # 检查TPU是否可用
    devices = xm.get_xla_supported_devices()
    if not devices or 'tpu' not in str(devices):
        raise RuntimeError("TPU device not available.")

    # 在TPU上创建张量
    device = xm.xla_device()
    a = torch.randn(size, size, dtype=dtype, device=device).contiguous()
    b = torch.randn(size, size, dtype=dtype, device=device).contiguous()

    # 预热
    for _ in range(3):
        c = torch.matmul(a, b)
    xm.mark_step()

    # 基准测试
    xm.mark_step()
    start_time = time.perf_counter()

    for _ in range(iterations):
        c = torch.matmul(a, b)

    xm.mark_step()
    end_time = time.perf_counter()

    # 计算时间和性能
    elapsed_sec = end_time - start_time
    elapsed_ms = elapsed_sec * 1000  # 转换为毫秒
    flops = 2 * size ** 3 * iterations
    tflops = flops / (elapsed_sec * 1e12)  # 保持使用秒计算TFLOPS

    return tflops, elapsed_ms

def main():
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    
    # 检查TPU可用性
    try:
        import torch_xla.core.xla_model as xm
        devices = xm.get_xla_supported_devices()
        tpu_available = devices and 'tpu' in str(devices)
        print(f"TPU available: {tpu_available}")
        if tpu_available:
            print(f"TPU devices: {devices}")
    except ImportError:
        print("TPU available: False (torch-xla not installed)")
        tpu_available = False

    print()

    size = 8192  # 只测试8192x8192矩阵

    # 测试CPU性能
    print("Testing on: CPU")
    try:
        tflops, elapsed_ms = benchmark_cpu(size)
        print(f"Matrix {size}x{size}: {tflops:.2f} TFLOPS | Time: {elapsed_ms:.2f}ms")
    except Exception as e:
        print(f"Size {size} error: {str(e)}")

    print()  # 空行分隔

    # 测试CUDA性能
    if torch.cuda.is_available():
        print("Testing on: CUDA device")
        try:
            tflops, elapsed_ms = benchmark_cuda(size)
            print(f"Matrix {size}x{size}: {tflops:.2f} TFLOPS | Time: {elapsed_ms:.2f}ms")
        except RuntimeError as e:
            print(f"Size {size} failed: {e}")
        except Exception as e:
            print(f"Size {size} error: {str(e)}")
        print()  # 空行分隔

    # 测试TPU性能
    if tpu_available:
        print("Testing on: TPU device")
        try:
            tflops, elapsed_ms = benchmark_tpu(size)
            print(f"Matrix {size}x{size}: {tflops:.2f} TFLOPS | Time: {elapsed_ms:.2f}ms")
        except RuntimeError as e:
            print(f"Size {size} failed: {e}")
        except Exception as e:
            print(f"Size {size} error: {str(e)}")
        print()  # 空行分隔

    # 测试MPS性能
    if torch.backends.mps.is_available():
        print("Testing on: macOS MPS device")
        try:
            tflops, elapsed_ms = benchmark_mps(size)
            print(f"Matrix {size}x{size}: {tflops:.2f} TFLOPS | Time: {elapsed_ms:.2f}ms")
        except RuntimeError as e:
            print(f"Size {size} failed: {e}")
        except Exception as e:
            print(f"Size {size} error: {str(e)}")
    else:
        print("MPS is not available on this device.")

if __name__ == "__main__":
    main()