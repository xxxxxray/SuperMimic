"""在各张卡上捕获两次标量归约并验证通信图释放。不导入训练器。"""
from datetime import timedelta
import os
from types import SimpleNamespace


def main():
    index = int(os.environ["LOCAL_RANK"])
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(ids) != int(os.environ["WORLD_SIZE"]) or len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("每个进程需唯一绑定一张卡")
    os.environ["CUDA_VISIBLE_DEVICES"] = ids[index]
    import torch
    import torch.distributed as dist
    from ddp_cleanup_g1 import finish_distributed

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=75))
    runner = SimpleNamespace(cfg=SimpleNamespace(world_size=len(ids), rank=index), device=device)
    stream = torch.cuda.Stream()
    expected = sum(range(1, len(ids)+1))

    def capture():
        buf = torch.full((1,), float(index + 1), device=device)
        for _ in range(4):
            dist.all_reduce(buf)
            buf.fill_(index + 1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dist.all_reduce(buf)
        graph.replay()
        if buf.item() != expected:
            raise RuntimeError("捕获的归约结果错误")
        update = SimpleNamespace(_graph=graph, _inputs=buf, _outputs={}, _identity=[])
        return SimpleNamespace(_captured_update=update)

    with torch.cuda.stream(stream):
        runner.world_model_learner = capture()
        runner.policy_learner = capture()
        dist.barrier()
    finish_distributed(runner)
    if dist.is_initialized():
        raise RuntimeError("进程组仍处于初始化状态")
    print(f"PASS rank={index} sum={expected} graphs=2", flush=True)


if __name__ == "__main__":
    main()
