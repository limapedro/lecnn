"""Measure the ROCm (hipBLASLt via torch) GEMM ceiling on this GPU — the target
our Vulkan/ROCm kernels chase. Run: python benchmarks/rocm_ceiling.py"""
import torch, time, sys

print("torch", torch.__version__, "device:", torch.cuda.get_device_name(0), flush=True)
for dt, name in [(torch.float16, "fp16"), (torch.float32, "fp32")]:
    for n in [2048, 8192]:
        a = torch.randn(n, n, device="cuda", dtype=dt)
        b = torch.randn(n, n, device="cuda", dtype=dt)
        for _ in range(3):
            c = a @ b
        torch.cuda.synchronize()
        it = 10 if n == 2048 else 3
        t0 = time.perf_counter()
        for _ in range(it):
            c = a @ b
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / it * 1000
        print(f"{name} GEMM {n}^3: {ms:.2f} ms  {2*n**3/ms/1e9:.1f} TFLOPS", flush=True)
        del a, b, c
print("done", flush=True)
