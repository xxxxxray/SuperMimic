# SuperMimic 宇树 G1 训练指南

本仓库使用 `SuperMimic-GenCoord-G1` 任务训练宇树 G1 在平地上跟踪全身参考动作。仿真模型有 29 个可控关节，每帧本体观测为 93 维。训练时交替更新世界模型、策略网络和价值网络。

[开训前验收报告](docs/开训前验收报告.md) · [当前进度](docs/项目进度.md) · [论文与实现对照](docs/算法对照.md) · [环境与预检](docs/环境与预检.md) · [数据验收](docs/数据验收.md)

2026 年 12 月 16 日，已准备 40 段 LAFAN1 和 129,543 段 BONES-SEED。服务器只运行中文看板与 TensorBoard，尚未训练。后续只考虑宇树 G1。

**等待用户明确下达“开始训练”指令。** 安装、转换数据、预检和打开看板均不会训练。准备阶段没有训练好的策略。下文的轮次、批量和录像频率是可修改的实验起点。

## 论文怎样训练

[SuperMimic 论文](https://arxiv.org/abs/2610.28480)的图 2 和附录 D 说明了同一轮中的三个步骤。

1. 在 MuJoCo Warp 里并行运行当前策略。仿真以 5 ms 步长推进，每 4 步发一次控制指令，即 50 Hz。保存真实执行的动作、状态、随机化参数和终止标记。参考动作来自重定向数据，训练不需要实体机器人采集。
2. 从回放缓存抽取连续 8 步，用记录下来的动作训练世界模型预测下一状态。摩擦、关节零偏和质心扰动作为模型条件。计算跟踪奖励时关注根部和身体的位置、朝向与速度，同时约束动作变化和关节越界。
3. 更新策略时暂时冻结世界模型的参数，保留对动作和状态的梯度。用世界模型向前预测 32 步，通过时间反向传播改进策略。价值网络估计 32 步之后的回报。仿真、世界模型和策略在整个训练中交替更新。

策略读取 10 帧本体观测与 10 帧参考目标，产生相对默认姿态的关节目标。目标编码器输出 32 维潜变量。主任务需要动作参考，按速度指令行走另需训练命令接口，见论文附录 G。

| 论文 v1 表 A.5 | 设置 |
| --- | --- |
| 每卡并行仿真 | 4,096 个环境，每环境缓存 1,000 步 |
| 世界模型 | 每次 10 批，每批 2,048 个 8 步窗口 |
| 策略与价值网络 | 4,096 条 32 步预测轨迹，折扣 0.99，GAE 系数 0.95 |
| 学习率 | 单卡 0.0002，双卡约 0.000283，前 25 万轮余弦衰减至初值的 3% |
| 主实验 | 32 万轮，多卡平均梯度，评估间隔 4,000 轮 |

[作者实验](https://supermimic.github.io/)用 H100 80 GB。单卡 3 小时是超过 SONIC 的时间点，仍有 25 段失败。双卡 9.8 小时在 129,514 段训练动作上零失败。它衡量训练库覆盖率，不能保证新动作、L40 训练时间或实体机器人表现。论文没有规定最低显存。

## 实现与硬件

[作者开源版](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b)有两种 G1 表示。该版训练入口按单设备创建环境。此处固定使用[第三方多卡复现](https://github.com/Camtrixxx/SuperMimic/tree/a6ae3e2fb5231b0f1b99eb8d70c4cb1e2b8ba6c5)及其锁定的 [MJLab](https://github.com/HybridRobotics/mjlab_research/tree/dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)，另加训练录像和中文监控。复现版使用 Muon 与 Adam，支持 NCCL 梯度同步、离线评测和本地快照。不要把不同版本的 `mjlab`、动作接口和权重混用。

- 推荐 Linux x86_64，NVIDIA 驱动、Python 3.13、Git、FFmpeg（libx264）及 EGL。使用单独虚拟环境，锁定 PyTorch 2.14.1+cu126、MuJoCo 和 MuJoCo Warp 3.16.0。已有 Isaac Sim、Isaac Lab、ROS 2 可保留。
- 启动器默认使用单张 L40。双卡训练时每个进程独占一张卡，各自加载动作库和模型，显存需按单卡估算。复现作者在 A100 上记录的 LAFAN1 与 BONES 峰值分别约 20.9、33.7 GB，见[实验记录](https://github.com/Camtrixxx/SuperMimic/blob/main/docs/repro/PROGRESS.md)。L40 需要独立测量。作者仓库[一个较早版本](https://github.com/HybridRobotics/supermimic/commit/726b481b4e679ab0e1fccdf82e791962d5157f13)的全量 GenCoord 峰值达 64,056 MiB，显存需求与代码版本、数据量和批量相关。
- 56 核、480 GiB 内存的主机可把 BONES 解压与转换放到内存临时盘，50 GB 数据盘保留打包结果与快照。开工前分别用 `df -h / /dev/shm .` 检查各个文件系统的余量，并确认容器的可用内存。

## 准备环境和动作

以下命令从当前仓库根目录进入启动目录，后续示例都在该目录执行。建议把项目放到容量充足的数据盘。安装会下载第三方代码与依赖。

```bash
cd G1-L40
PYTHON313=/opt/conda/bin/python bash g1.sh setup
```

### 准备 LAFAN1 跑步样例和完整动作库

使用 [G1 LAFAN1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1) 的 30 Hz CSV。每行依次是根部位置、XYZW 四元数和 29 个关节角。脚本重采样到 50 Hz，计算速度，输出 WXYZ 四元数和具名关节。若服务器无法访问 Hugging Face，可在能访问的电脑上运行下载脚本，再把 `data/csv` 复制到服务器。请遵守[原始数据许可](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)。

```bash
python3 fetch_lafan.py
bash g1.sh convert --out demo data/csv/run1_subject5.csv

# 可选，获取 40 段共约 2.45 小时的动作
python3 fetch_lafan.py --all
.runtime/SuperMimic/.venv/bin/sm-convert --input-glob 'data/csv/*.csv' \
  --output-dir data/lafan40 --input-fps 30 --workers 8
```

如果使用自采人体动作，先重定向到 G1 的 29 个关节，再核对关节顺序、足底接触、髋高、关节极限和根姿态。

## 无训练预检与监控

已部署实例的工作目录为 `/root/gpufree-data/SuperMimic/G1-L40`。以下命令只做独立检查。完整无训练复核步骤、固定种子和求解器对照见[预检记录](docs/环境与预检.md)。

```bash
GPUS=0 bash g1.sh check
GPUS=0,1,2,3 bash g1.sh nccl
BONES=1 GPUS=0 bash g1.sh check
```

[中文看板](http://127.0.0.1:6010)提供硬件资源、跟踪质量、进度、任务比较、检查点和回放。[TensorBoard](http://127.0.0.1:6011)显示中文标量和说明。需要有效的本地 SSH 转发，详见[中文监控](docs/中文监控.md)。已有实例无需重复启动看板。首次预检产生的是参考预览，训练日志在授权后才会出现。

## 全量动作

获得 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed/tree/main) 访问权限后，在空间充足的本机或服务器上进入 `G1-L40`。用同一账号完成 [Hugging Face 命令行登录](https://huggingface.co/docs/hub/datasets-gated#access-gated-datasets-as-a-user)。只下载 [G1 动作压缩包](https://huggingface.co/datasets/bones-studio/seed/blob/2f59b2077b9da34dd4e43618e705c7cb962c9a66/g1.tar.gz)与[筛选用元数据](https://huggingface.co/datasets/bones-studio/seed/blob/2f59b2077b9da34dd4e43618e705c7cb962c9a66/metadata/seed_metadata_v004.parquet)，共 23,504,473,523 字节。使用独立的 Python 环境下载，训练环境可保持不变。

```bash
python -m pip install "huggingface-hub==2.7.0"
hf auth login
python fetch_bones.py --workers 8
# 可选，离线复核两个文件的大小与 SHA-256
python fetch_bones.py --verify-only
```

默认保存到 `data/bones_seed`，也可用 `--out` 指定目录。脚本固定数据版本并逐文件核对 SHA-256。已有同名文件若校验失败会停止，避免覆盖。脚本不解压、不训练。数据与登录凭据不应提交到 Git。

`--workers 8` 通过 8 个连接分段下载压缩包，按 128 MiB 分段保存进度。中断后在同一目录重跑即可续传。合并时临时占用约 47 GB，建议预留 50 GB，目标文件系统需支持硬链接。整包校验通过后会清除分段。省略 `--workers` 时使用 Hugging Face 默认下载方式，适合空间有限的机器。避免同时在同一目录执行两次下载。

用于本机保留源文件的目录和远程的成品目录虽然都叫 `data/bones_seed`，内容不同。已有成品可直接复核，勿重新下载到成品所在目录。新环境按[重建步骤](docs/数据验收.md)准备。使用内存盘时原始备份必须另外保留。

## 获得授权后的阶段

以下只列预案，所有命令均会启动真实训练。用户尚未授权。禁止自动设置授权变量或把它写进环境配置文件。

| 阶段 | 实验设置与停止条件 |
| --- | --- |
| 1 | 一张 L40，单段跑步参考，512 环境，缓存 256。检查首个录像、显存、梯度和损失。发生非有限值、异常梯度或显存不足时停止并记录。 |
| 2 | 全部 40 段 LAFAN1。保持每卡环境数、种子、数据和记录频率一致，单独比较 1、2、4 卡。汇总稳定吞吐、显存、回报和卡时后再选择规模。 |
| 3 | BONES-SEED 全量，先按每卡 2048 规划。若显存有余量，另开 4096 环境的论文规模对照。固定清单，检查晚期退化。 |
| 4 | 独立全量无噪声评测、验证及未见动作、推扰、导出 PyTorch/TorchScript 与 ONNX，并在原生 MuJoCo 回放。 |

```bash
# 仅限获授权后单独执行对应阶段，示例不会串联启动下一阶段
SM_TRAIN_APPROVAL='开始训练' GPUS=0 SOLVER_ITERS=20 bash g1.sh smoke

# 阶段二的单卡示例。单独比较时将 GPUS 改为 0,1 和 0,1,2,3
SM_TRAIN_APPROVAL='开始训练' GPUS=0 ENVS=2048 SOLVER_ITERS=20 \
  MOTION="$PWD/data/lafan40/*.npz" LAST=40000 bash g1.sh train

# 阶段三的双卡示例，最后编号 319999 代表共计 320000 次循环
SM_TRAIN_APPROVAL='开始训练' GPUS=0,1 ENVS=2048 BONES=1 LAST=319999 bash g1.sh train
```

`BONES=1` 自动选取打包库、余弦调度及 32 万次循环。默认每卡 2048 环境，世界模型和策略批量分别为环境数的一半及全部。设 `ENVS=4096` 可恢复论文规模。指定 `LR` 会覆盖按卡数平方根缩放的初值。默认所有环境采集都有探索噪声。将 `CLEAN_ACTION_FRAC` 改为 0.5 只用于额外消融实验。默认求解上限 10，设置 20 是针对初始化警告的工程对照。

[录像](docs/录像.md)默认在第 1000 轮、每逢 4000 的整数倍与末轮生成。评测默认每 4000 轮抽样 64 段，每 40000 轮和末轮全量，小数据集直接全量。只有全量无扰动且通过训练库指纹核验的快照能更新最佳索引。完整状态默认每 5000 轮保存到内存盘，实例重启后可能丢失。

- [断点续训、异常处理和空间预算](G1-L40/docs/断点与可靠性.md)
- [独立评测、未见集核验、扰动、导出和回放](docs/评测与导出.md)
- [单卡与多卡效率和费用比较](docs/效率与成本.md)
