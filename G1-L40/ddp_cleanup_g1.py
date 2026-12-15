"""Release the pinned runner's captured collectives after its final update."""


def finish_distributed(runner, torch_api=None):
    """Normal completion only. Each rank releases its local graphs before NCCL."""
    if runner.cfg.world_size <= 1:
        return
    if torch_api is None:
        import torch as torch_api

    def log(message):
        print(f"[分布式收尾] rank={runner.cfg.rank} {message}", flush=True)

    dist = torch_api.distributed
    if not dist.is_available() or not dist.is_initialized():
        log("进程组未初始化，跳过清理")
        return

    log("训练循环及环境清理已返回")
    if str(runner.device).split(":")[0] == "cuda" and torch_api.cuda.is_available():
        log("开始同步本卡 CUDA 工作")
        torch_api.cuda.synchronize(runner.device)
        log("本卡 CUDA 同步完成")
        # Camtrixxx a6ae3e2 captures all_reduce in both update graphs. The
        # runner stays live while rank zero waits for independent evaluations.
        # Drop the graphs explicitly, in reverse capture order on every rank.
        for name, label in (("policy_learner", "策略与价值网络"), ("world_model_learner", "世界模型")):
            update = getattr(getattr(runner, name, None), "_captured_update", None)
            graph = getattr(update, "_graph", None)
            if graph is None:
                log(f"{label}未捕获 CUDA 图")
                continue
            log(f"开始释放{label} CUDA 图")
            graph.reset()
            update._graph = None
            update._inputs = None
            update._outputs = {}
            update._identity = []
            del graph
            log(f"{label} CUDA 图已释放")
    else:
        log("当前设备无可用 CUDA，跳过图清理")

    # The runner's last publish already synchronized all ranks. No extra
    # collective here, and no swallowing errors if a teardown step fails.
    log("开始销毁进程组")
    dist.destroy_process_group()
    log("进程组已销毁")
