"""Smoke test device binding and one NCCL sum per GPU, with no training."""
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
    finally:
        dist.destroy_process_group()
