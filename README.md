# SuperMimic 宇树 G1 训练指南

本仓库使用 `SuperMimic-GenCoord-G1` 任务训练宇树 G1 在平地上跟踪全身参考动作。仿真模型有 29 个可控关节，每帧本体观测为 93 维。训练时交替更新世界模型、策略网络和价值网络。

建议先用单卡和一段 LAFAN1 跑步动作检查流程，再用单卡或双卡训练全部 40 段 LAFAN1。需要扩大动作覆盖范围时，再准备 BONES-SEED。

**训练需要单独启动。** 安装、转换数据、预检和打开看板均不会训练。准备阶段没有训练好的策略。下文的轮次、批量和录像频率是可修改的实验起点。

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

## 无训练预检

```bash
GPUS=0 bash g1.sh check
# 计划使用双卡时，再检查两张卡之间的通信
GPUS=0,1 bash g1.sh nccl
```

预检只创建两个仿真环境、重置、检查观测和网络维度、验证 TensorBoard 事件读写，再把参考姿态渲染为短视频。通信预检只对测试张量求和。无策略优化。自检事件存入 `.runtime/checks`，与实际训练日志隔离。成功时输出 `CHECK OK` 或每卡的 `NCCL OK`。

## 训练和录像

**试训和正式训练命令都会启动训练。** 获得明确的开训指令后再执行。每次启动都从头训练，试训权重不会自动续接到后续实验。设置环境变量 `DRY_RUN=1` 可以只打印命令。

```bash
# 单卡试训跑步样例，共 1,001 轮，按第 0 至 1,000 轮编号
GPUS=0 bash g1.sh smoke

# 试训通过并准备好 40 段动作后，选用单卡或双卡运行一次
GPUS=0 MOTION="$PWD/data/lafan40/*.npz" bash g1.sh train
# 双卡方案建议先做 NCCL 通信预检
# GPUS=0,1 MOTION="$PWD/data/lafan40/*.npz" bash g1.sh train
```

试训每卡 512 环境，缓存 256 步。常规实验默认每卡 2,048 环境，缓存 1,000 步，世界模型批量为环境数的一半，策略批量等于环境数。默认最后一轮 `LAST=40000`，每 `SAVE=4000` 轮保存，编号必须整除。可将 `ENVS` 降到 1,024 或 512 排查显存问题。用稳定期每轮耗时乘剩余轮数估算时间，排除首次编译。

- 默认第 1,000 轮、之后每逢 4,000 整数倍及末轮保存录像。录制此前 10 秒的主进程第一个仿真环境，50 Hz 采集，25 fps 输出 H.264。调节 `VIDEO_FIRST`、`VIDEO_EVERY`、`VIDEO_SECONDS`，设 `VIDEO_EVERY=0` 关闭。录像包含探索噪声和回合重置，反映实际训练过程。
- 只有主进程写日志。运行目录为 `logs/<任务名>/<时间戳与运行名>/`。保留 `actor.pt`、`critic.pt`、`world_model.pt`、`run_config.json`、`snapshots/` 和 `videos/`。录像渲染失败时查看同名日志，用下述命令重渲染保留的状态。监控数据不会上传 W&B。
- 多卡日志检查 `weight checksum spread ... OK`。出现 `DIVERGED`、非有限损失、持续早停或显存溢出时，应先定位原因再增加规模。训练回报不能替代独立评测。

```bash
# RUN 指某个已训练的运行目录。评测使用逐段 G1 NPZ
GPUS=0 MOTION="$PWD/data/lafan40/*.npz" bash g1.sh eval "$RUN"

# 按需重渲染，目标文件必须尚不存在
MUJOCO_GL=egl .runtime/SuperMimic/.venv/bin/python render_video.py \
  "$RUN/videos/model.mjb" "$RUN/videos/G1_it0004000.npz" "$RUN/videos/replay4000.mp4"
```

独立评测从每段首帧开始，摩擦系数固定 1.0，关闭随机化和观测噪声。根高度误差超过 0.25 米或倾斜误差超过 0.8 时记失败。倾斜量是两个坐标系中重力方向 z 分量之差的绝对值。先检查失败段数及归一化回报，再单独报告未训练动作的表现。

## 中文看板与 TensorBoard

```bash
# 服务器上打开两个只读服务，仅监听回环地址
bash g1.sh board

# 本地新开终端，替换自己的 SSH 参数
ssh -N -L 6010:127.0.0.1:6010 -L 6011:127.0.0.1:6011 -p PORT USER@HOST
```

打开[中文看板](http://127.0.0.1:6010)或 [TensorBoard](http://127.0.0.1:6011)。中文看板每 10 秒刷新，可切换不同的 G1 实验、查看曲线和选择录像。训练前只显示已生成的参考预览。TensorBoard 使用中文标签、使用说明和自定义标量布局，原生导航保留软件自带语言。回合统计、采样速度和峰值显存取自主进程。

## G1 全量扩展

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

### 用内存临时盘解压和转换

固定版本的压缩包实测包含 142,220 个 CSV，内容合计 51,527,587,825 字节。压缩包、元数据和全部 CSV 同时保留约需 75.03 GB，尚未计入文件系统开销、转换中间文件及训练数据。系统盘和数据盘分别挂载，不能直接相加作为同一目录的可用容量。

以下方案适用于拥有 240 GiB 可用 `/dev/shm` 和充足内存的服务器。内存临时盘会占用容器内存，实例重启后其中的文件可能丢失。保留本地原始文件。服务器的当前目录应为数据盘中的 `G1-L40`。先在服务器创建私有临时目录，保持这个终端打开。

```bash
umask 077
D=$(mktemp -d /dev/shm/supermimic-g1.XXXXXXXX) && mkdir "$D/metadata"
printf '%s\n' "$D"
df -h "$D" .
```

在本机 `G1-L40` 目录运行 `sftp -P PORT USER@HOST`，将下面的 `REMOTE_DIR` 替换为服务器刚打印的目录。若中途断线，重新进入同一临时目录，对未传完的同版本文件把 `put` 改为 `reput` 即可续传。

```text
cd REMOTE_DIR
put data/bones_seed/metadata/seed_metadata_v004.parquet metadata/seed_metadata_v004.parquet
put data/bones_seed/g1.tar.gz g1.tar.gz
bye
```

回到服务器终端，校验成功后再解压。原始 G1 数据为 120 Hz，使用厘米、欧拉角和角度制，需要专用转换。逐段文件在内存临时盘生成，最终打包结果直接写入数据盘。[多卡复现实验](https://github.com/Camtrixxx/SuperMimic/blob/a6ae3e2fb5231b0f1b99eb8d70c4cb1e2b8ba6c5/docs/repro/PROGRESS.md)的打包库约 13 GB，实际以转换结果为准。下列操作不会启动训练。

```bash
set -eu
test -d "${D:?请先指定临时目录}"
B="$PWD/.runtime/SuperMimic/.venv/bin"
OUT="$PWD/data/bones_seed/packed_final"
test ! -e "$OUT"
"$B/python" fetch_bones.py --verify-only --out "$D"
tar -xzf "$D/g1.tar.gz" -C "$D" --no-same-owner --no-same-permissions
test "$(find "$D/g1/csv" -type f -name '*.csv' | wc -l)" -eq 142220
"$B/sm-bones-name-filter" --metadata "$D/metadata/seed_metadata_v004.parquet" --out-keep "$D/keep_names.txt"
"$B/sm-convert" --input-glob "$D/g1/csv/*/*.csv" --output-dir "$D/npz_name_filtered" \
  --format bones --input-fps 120 --keep-list "$D/keep_names.txt"
"$B/sm-feasibility" --npz-glob "$D/npz_name_filtered/*.npz" --out "$D/feasibility.parquet"
"$B/sm-bones-finalize" --data "$D"
"$B/python" -m mjlab.scripts.pack_motions --input "$D/npz_final/*.npz" --output "$OUT"
du -sh "$OUT"
df -h "$OUT"
```

`npz_final` 使用指向中间文件的符号链接。需要独立评测时，请在释放临时目录前完成评测或另存所需动作的实际文件。训练时使用 `packed_final`，另为快照、日志及录像保留空间。

论文从 142,220 段中按名称排除台阶、道具等，余 129,667 段。再剔除悬高支撑、穿地和静止漂脚，余 129,514 段，约 264.56 小时。[部分筛选细节没有完整公开](https://github.com/HybridRobotics/supermimic/issues/31)，复现版得到 129,543 段。全量训练可把 `MOTION` 指向打包目录，设置 `BONES=1 LAST=320000 SAVE=8000`。该预设启用余弦学习率和复现版的半数无动作噪声采集。独立评测使用 `npz_final/*.npz`。
