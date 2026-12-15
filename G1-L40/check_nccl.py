"""只做 GPU 绑定与 NCCL 合成数据通信检查，不导入训练器。"""
import os
from datetime import timedelta

index = int(os.environ["LOCAL_RANK"])
gpu_ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[index]

import torch
import torch.distributed as dist


if __name__ == "__main__":
    device = torch.device("cuda:0")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        x = torch.tensor([index + 1], device=device)
        dist.all_reduce(x)
        expected = len(gpu_ids) * (len(gpu_ids)+1) // 2
        if x.item() != expected:
            raise RuntimeError("NCCL sum mismatch")
        print(f"NCCL OK gpu={gpu_ids[index]} rank={index} sum={expected}", flush=True)
        # Zero-filled FP32 payload. The isolated collective cannot measure training FPS.
        payload = torch.zeros(16 * 1024**2, device=device)
        for _ in range(4):
            dist.all_reduce(payload)
        dist.barrier()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(20):
            dist.all_reduce(payload)
        stop.record()
        stop.synchronize()
        ms = torch.tensor([start.elapsed_time(stop) / 20], device=device)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        if index == 0:
            rate = payload.numel() * payload.element_size() / ms.item() / 1e6
            print(f"NCCL 64 MiB x20, ranks={len(gpu_ids)}, slowest mean={ms.item():.3f} ms, "
                  f"algorithm bandwidth={rate:.2f} GB/s", flush=True)
    finally:
        dist.destroy_process_group()
