# SuperMimic 双机器人训练指南

这套启动工具面向宇树 G1 和众擎 PM01 教育版的平地全身动作跟踪。每台机器人分别训练世界模型、策略网络和价值网络。可以共用代码和 GPU 主机，各自使用匹配的机器人模型、动作和检查点。

| 任务 | 模型与动作 | 推荐 GPU | 每帧本体观测 |
| --- | --- | --- | --- |
| `SuperMimic-GenCoord-G1` | G1 的 29 个关节，先用 LAFAN1 跑步 | 0、1 | 93 维 |
| `SuperMimic-GenCoord-PM01` | PM01 EDU 串联模型的 24 个关节，含头部偏航，先用众擎舞蹈 | 2、3 | 78 维 |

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

[作者开源版](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b)有两种 G1 表示。该版训练入口按单设备创建环境。此处固定使用[第三方多卡复现](https://github.com/Camtrixxx/SuperMimic/tree/a6ae3e2fb5231b0f1b99eb8d70c4cb1e2b8ba6c5)及其锁定的 [MJLab](https://github.com/HybridRobotics/mjlab_research/tree/dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd)，在外层添加 PM01、录像和中文监控。复现版使用 Muon 与 Adam，支持 NCCL 梯度同步、离线评测和本地快照。不要把不同版本的 `mjlab`、动作接口和权重混用。

- 推荐 Linux x86_64，NVIDIA 驱动、Python 3.13、Git、FFmpeg（libx264）及 EGL。使用单独虚拟环境，锁定 PyTorch 2.14.1+cu126、MuJoCo 和 MuJoCo Warp 3.16.0。已有 Isaac Sim、Isaac Lab、ROS 2 可保留。
- 4 张 L40 可分为两组。每个进程各自占用一张卡的显存。复现作者在 A100 上记录的 LAFAN1 与 BONES 峰值分别约 20.9、33.7 GB，见[实验记录](https://github.com/Camtrixxx/SuperMimic/blob/main/docs/repro/PROGRESS.md)。L40 需要独立测量。作者仓库[一个较早版本](https://github.com/HybridRobotics/supermimic/commit/726b481b4e679ab0e1fccdf82e791962d5157f13)的全量 GenCoord 峰值达 64,056 MiB，显存需求与代码版本、数据量和批量相关。
- 56 核、480 GiB 内存适合数据转换和并发实验。50 GB 数据盘优先用于小样本和 LAFAN1。完整 BONES 流程会同时存放 23.5 GB 的 G1 压缩包、解压数据、转换结果、约 13 GB 的打包数组和快照。建议另备约 150–200 GB 可用空间，具体以文件实际大小为准。

## 准备环境和动作

以下命令从当前仓库根目录进入启动目录，后续示例都在该目录执行。建议把项目放到容量充足的数据盘。安装会下载第三方代码与依赖。

```bash
cd G1-L40
PYTHON313=/opt/conda/bin/python bash g1.sh setup
```

### G1

使用 [G1 LAFAN1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1) 的 30 Hz CSV。每行依次是根部位置、XYZW 四元数和 29 个关节角。脚本重采样到 50 Hz，计算速度，输出 WXYZ 四元数和具名关节。若服务器无法访问 Hugging Face，可在能访问的电脑上运行下载脚本，再把 `data/csv` 复制到服务器。请遵守[原始数据许可](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)。

```bash
python3 fetch_lafan.py
bash g1.sh convert --out demo data/csv/run1_subject5.csv

# 可选，获取 40 段共约 2.45 小时的动作
python3 fetch_lafan.py --all
.runtime/SuperMimic/.venv/bin/sm-convert --input-glob 'data/csv/*.csv' \
  --output-dir data/lafan40 --input-fps 30 --workers 8
```

### PM01 教育版

使用[众擎官方 SDK 模型](https://github.com/engineai-robotics/engineai_robotics_native_sdk/tree/6065bb219e3c15cbf93ab240fcfd737d6f007816/assets/resource/robot/pm01_edu)和[官方舞蹈动作](https://github.com/engineai-robotics/engineai_rl_lab/tree/c53f7ec614e34f1ea514cefb935894082f3d4c2a/datasets/tracking/pm01)。适配层以 `LINK_BASE` 为根，配置 13 个跟踪刚体、足部碰撞、IMU 和位置执行器。官方 Isaac Lab 输出按刚体保存，关节顺序也与 MJCF 不同。转换器按名称重新排列 24 个关节。缺少头部关节的版本需要另做适配。

```bash
bash g1.sh pm01
# 已有官方动作时，改用 bash g1.sh pm01 /absolute/path/to/dance.csv
```

两台机器人都要扩充动作时，可从相同的人体原始动作分别做运动重定向。PM01 可参考[众擎 GMR](https://github.com/engineai-robotics/GMR)。检查足底、髋高、关节极限和根姿态，禁止简单截断 G1 的关节列。PM01 适配及控制参数仅供仿真实验，未经实体机验证。

## 无训练预检

```bash
GPUS=0 ROBOT=G1 bash g1.sh check
GPUS=2 ROBOT=PM01 bash g1.sh check
GPUS=0,1 bash g1.sh nccl
GPUS=2,3 bash g1.sh nccl
```

预检只创建两个仿真环境、重置、检查观测和网络维度、验证 TensorBoard 事件读写，再把参考姿态渲染为短视频。通信预检只对测试张量求和。无策略优化。自检事件存入 `.runtime/checks`，与实际训练日志隔离。成功时输出 `CHECK OK` 或每卡的 `NCCL OK`。

## 训练和录像

**本节命令会启动训练。** 获得明确的开训指令后再执行。两个任务在不同终端运行。单次启动都从头训练，试训权重不会自动续接到后续实验。环境变量 `DRY_RUN=1` 可以只打印命令。

```bash
# 每种机型先单卡验证 1,001 轮，按第 0 至 1,000 轮编号
ROBOT=G1 GPUS=0 bash g1.sh smoke
ROBOT=PM01 GPUS=2 bash g1.sh smoke

# 单卡验证通过后，每台机器人各用两张卡。以下是建议的起点
ROBOT=G1 GPUS=0,1 MOTION="$PWD/data/lafan40/*.npz" bash g1.sh train
ROBOT=PM01 GPUS=2,3 bash g1.sh train
```

试训每卡 512 环境，缓存 256 步。常规实验默认每卡 2,048 环境，缓存 1,000 步，世界模型批量为环境数的一半，策略批量等于环境数。默认最后一轮 `LAST=40000`，每 `SAVE=4000` 轮保存，编号必须整除。可将 `ENVS` 降到 1,024 或 512 排查显存问题。用稳定期每轮耗时乘剩余轮数估算时间，排除首次编译。

- 默认第 1,000 轮、之后每逢 4,000 整数倍及末轮保存录像。录制此前 10 秒的主进程第一个仿真环境，50 Hz 采集，25 fps 输出 H.264。调节 `VIDEO_FIRST`、`VIDEO_EVERY`、`VIDEO_SECONDS`，设 `VIDEO_EVERY=0` 关闭。录像包含探索噪声和回合重置，反映实际训练过程。
- 只有主进程写日志。运行目录为 `logs/<任务名>/<时间戳与运行名>/`。保留 `actor.pt`、`critic.pt`、`world_model.pt`、`run_config.json`、`snapshots/` 和 `videos/`。录像渲染失败时查看同名日志，用下述命令重渲染保留的状态。监控数据不会上传 W&B。
- 多卡日志检查 `weight checksum spread ... OK`。出现 `DIVERGED`、非有限损失、持续早停或显存溢出时，应先定位原因再增加规模。训练回报不能替代独立评测。

```bash
# RUN 指某个已训练的运行目录。评测要指定与该机型匹配的逐段 NPZ
ROBOT=G1 GPUS=0 MOTION="$PWD/data/lafan40/*.npz" bash g1.sh eval "$RUN"
ROBOT=PM01 GPUS=2 bash g1.sh eval "$PM_RUN"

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

打开[中文看板](http://127.0.0.1:6010)或 [TensorBoard](http://127.0.0.1:6011)。中文看板每 10 秒刷新，支持切换机型和运行、查看曲线及选择录像。训练前只显示已生成的参考预览。TensorBoard 使用中文标签、使用说明和自定义标量布局，原生导航保留软件自带语言。回合统计、采样速度和峰值显存取自主进程。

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

数据已重定向到 G1。原始 120 Hz CSV 使用厘米、欧拉角和角度制，需专用转换。大盘上解压得到 `g1/csv/*/*.csv`，再按下列流程处理。预留独立工作目录，避免旧数据混入。

```bash
D=/path/to/bones_seed
B="$PWD/.runtime/SuperMimic/.venv/bin"
"$B/sm-bones-name-filter" --metadata "$D/metadata/seed_metadata_v004.parquet" --out-keep "$D/keep_names.txt"
"$B/sm-convert" --input-glob "$D/g1/csv/*/*.csv" --output-dir "$D/npz_name_filtered" \
  --format bones --input-fps 120 --keep-list "$D/keep_names.txt"
"$B/sm-feasibility" --npz-glob "$D/npz_name_filtered/*.npz" --out "$D/feasibility.parquet"
"$B/sm-bones-finalize" --data "$D"
"$B/python" -m mjlab.scripts.pack_motions --input "$D/npz_final/*.npz" --output "$D/packed_final"
```

论文从 142,220 段中按名称排除台阶、道具等，余 129,667 段。再剔除悬高支撑、穿地和静止漂脚，余 129,514 段，约 264.56 小时。[部分筛选细节没有完整公开](https://github.com/HybridRobotics/supermimic/issues/31)，复现版得到 129,543 段。全量训练可把 `MOTION` 指向打包目录，设置 `BONES=1 LAST=320000 SAVE=8000`。该预设启用余弦学习率和复现版的半数无动作噪声采集。独立评测使用 `npz_final/*.npz`。请勿将这些针对 G1 的筛选阈值直接套用到 PM01。
