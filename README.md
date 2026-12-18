# SuperMimic 宇树 G1 训练指南

本仓库使用 `SuperMimic-GenCoord-G1` 任务训练宇树 G1 在平地上跟踪全身参考动作。仿真模型有 29 个可控关节，每帧本体观测为 93 维。训练时交替更新世界模型、策略网络和价值网络。

[G1 源码共读](docs/G1源码共读.md) · [开训前验收报告](docs/开训前验收报告.md) · [当前进度](docs/项目进度.md) · [论文与实现对照](docs/算法对照.md) · [环境与预检](docs/环境与预检.md) · [数据验收](docs/数据验收.md)

**[四张 L40 联合训练 60,000 轮的复现实验报告](docs/复现实验报告.md)**　2026 年 12 月 16 日，已完成 129,543 段 BONES-SEED 全量训练及独立评测。成功率优先选出第 40,000 轮，失败 101 段。第 32,000 轮回报最高，为 0.943036。末轮性能退化，未同时达到论文早期回报与失败数目标。两份模型已完成 ONNX 导出和原生 MuJoCo 回放。

本次训练授权已用完，后续训练需要新授权。安装、数据转换、无学习预检和看板均不触发训练。不要重复启动。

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
| 论文主实验 | 32 万轮，多卡平均梯度，评估间隔 4,000 轮 |

[作者实验](https://supermimic.github.io/)用 H100 80 GB。单卡 3 小时是超过 SONIC 的时间点，仍有 25 段失败。双卡 9.8 小时在 129,514 段训练动作上零失败。它衡量训练库覆盖率，不能保证新动作、L40 训练时间或实体机器人表现。论文没有规定最低显存。

## 实现与硬件

[作者开源版](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b)有两种 G1 表示。该版训练入口按单设备创建环境。此处固定使用[第三方多卡复现](https://github.com/Camtrixxx/SuperMimic/tree/a6ae3e2fb5231b0f1b99eb8d70c4cb1e2b8ba6c5)及其锁定的 [MJLab](https://github.com/HybridRobotics/mjlab_research/tree/dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)，另加训练录像和中文监控。复现版使用 Muon 与 Adam，支持 NCCL 梯度同步、离线评测和本地快照。不要把不同版本的 `mjlab`、动作接口和权重混用。

- 推荐 Linux x86_64，NVIDIA 驱动、Python 3.13、Git、FFmpeg（libx264）及 EGL。使用单独虚拟环境，锁定 PyTorch 2.14.1+cu126、MuJoCo 和 MuJoCo Warp 3.16.0。已有 Isaac Sim、Isaac Lab、ROS 2 可保留。
- 正式训练固定使用四张 L40。分布式训练时每个进程独占一张卡，各自加载动作库和模型，显存需按单卡估算。复现作者在 A100 上记录的 LAFAN1 与 BONES 峰值分别约 20.9、33.7 GB，见[实验记录](https://github.com/Camtrixxx/SuperMimic/blob/main/docs/repro/PROGRESS.md)。L40 需要独立测量。作者仓库[一个较早版本](https://github.com/HybridRobotics/supermimic/commit/726b481b4e679ab0e1fccdf82e791962d5157f13)的全量 GenCoord 峰值达 64,056 MiB，显存需求与代码版本、数据量和批量相关。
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

## 获得授权后的四个阶段

本项目只计划累计训练 **60,000 轮**。论文 320,000 轮是文献参考。四个阶段共用一条训练轨迹。下表的目标需要用实际结果核验，达到轮次本身不代表通过验收。

| 阶段 | 累计轮次 | 本段新增 | 目标 | 核验方式 |
| --- | ---: | ---: | --- | --- |
| 一 | 1,000 | 1,000 | 检查训练稳定性 | 检查损失、显存、梯度、断点、录像和异常记录 |
| 二 | 10,000 | 9,000 | 验证动作模仿能力 | 比较相同动作样本的回报、跟踪误差与同步画面 |
| 三 | 40,000 | 30,000 | 评估是否接近 SONIC | 全库无扰动评测，对照归一化回报、失败数并说明数据差异 |
| 四 | 60,000 | 20,000 | 对比论文早期性能 | 终止训练更新，保留末轮模型，再做全量评测和差异分析 |

在 `G1-L40` 下使用 `python schedule_g1.py` 或服务器上的 `bash g1.sh plan` 只读查看计划。启动器和 Python 训练循环均限制累计目标。默认 `LAST=60000`，若使用较小的目标，例如 `LAST=1000`，会在该轮结束。续训时 `LAST` 表示包括已完成轮数的累计目标，不能超过 60,000。

为保持 40,000 与 60,000 轮的可比性，建议全程使用同一份 BONES-SEED、相同卡数、每卡环境数和超参数。默认保留论文 250,000 轮余弦学习率曲线的前 60,000 轮，不压缩衰减周期。原有 LAFAN1 预检保留，不追加独立训练任务。单独的 `smoke` 使用不同数据与缓存，无法充当这条轨迹的第一个断点。

正式任务使用 **4 张 L40 × 每卡 2,048 个环境，共 8,192 个环境**。`bash g1.sh config` 使用与训练相同的参数数组和上游解析器核对配置，不启动训练。下例是单次授权命令。启动前检查已有进程和日志，禁止将它设置为开机任务或重复执行。

```bash
SM_TRAIN_APPROVAL='开始训练' BONES=1 GPUS=0,1,2,3 ENVS=2048 SOLVER_ITERS=20 LAST=60000 bash g1.sh train
```

四个节点均保存模型快照、完整状态和[录像](docs/录像.md)。完整状态滚动保留最近两代，四个模型快照单独保留。大库在前两个节点默认抽样 64 段，后两个节点全量无扰动评测。每 4,000 轮的常规评测和录像保留，重合节点只触发一次。只用通过训练库指纹核验的全量无扰动结果选优。

- [断点续训、异常处理和空间预算](G1-L40/docs/断点与可靠性.md)
- [独立评测、未见集核验、扰动、导出和回放](docs/评测与导出.md)
- [单卡与多卡效率和费用比较](docs/效率与成本.md)
