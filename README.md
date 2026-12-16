# FR3 Global–Local ACT and Diffusion Policy

在同一批 FR3 装配示教上，分别训练 ACT 和 Diffusion Policy 的 16mmbar、gear、16mmpeg 模型。每种策略训练三个独立模型。仓库包含从 HDF5 审计、LeRobot 转换、训练与续训，到验证、导出和离线推理的代码。

## 实验配置

| 项目 | ACT | Diffusion Policy |
| --- | --- | --- |
| 单任务预算 | 250,000 次 optimizer update | 250,000 次 optimizer update |
| 数据 | 各 90 条训练、10 条验证，seed 42 | 直接复用 ACT 的划分、缓存和无效帧标记 |
| 观测与动作 | 1 帧观测，预测 30 步 | 2 帧观测，预测 32 步 |
| 推理动作队列 | 默认消费当前起 5 步 | 默认消费当前起 5 步 |
| 状态和动作归一化 | 训练集 Mean–Std | 训练集 Min–Max |
| 优化器 | AdamW，主学习率 `1e-5` | Adam，动作网络和视觉投影 `1e-4`，腕部 ResNet `1e-5` |
| 批量 | 有效 batch 16 | 有效 batch 16 |
| 验证和保存 | 每 5k 验证，每 50k 正式保存 | 每 5k 验证，每 50k 正式保存 |

每帧输入四路 RGB 和 15 维关节／夹爪状态。动作输出为 7 个绝对关节目标及 GELLO 夹爪张开比例。两种策略使用相同的视觉结构、ROI 和缩放配置。动作核心固定到 LeFlexiTac `6e59779ac4a711155474477e7ab6997d7160ead0`。[上游代码](https://github.com/TNA001-AI/lerobot_tactile/tree/6e59779ac4a711155474477e7ab6997d7160ead0)

## 1. 安装和路径

按原训练环境使用 Linux x86-64、Python 3.12、PyTorch 2.7.1 CUDA 12.6。需要 NVIDIA 驱动、Conda、Git、Bash 和 `patch`。DP 训练需要原生 BF16，原实验使用 RTX A6000。依赖脚本会安装 FFmpeg 7，并为 ACT 和 DP 创建独立环境。首次安装会下载固定版本的公开 DINOv2 和 ImageNet ResNet18 初始化权重。

从仓库根目录运行。修改这三个绝对路径以匹配目标电脑。ACT 转换与 DP 训练需要预留较多 SSD 空间，DP 预检要求目标存储区至少 110 GiB 可用。

```bash
git clone https://github.com/zmy513/fr3_train.git
cd fr3_train
export FR3_RAW_ROOT=/path/to/private/hdf5/lerobot
export FR3_ACT_STORE=/path/to/ssd/fr3-act
export FR3_DP_STORE=/path/to/ssd/fr3-dp
./scripts/setup_env.sh
```

未指定时，原始数据根目录为 `raw_data/`，运行目录为 `.work/act/` 与 `.work/dp/`。也可分别设置 `FR3_SOURCE_16MMBAR`、`FR3_SOURCE_GEAR`、`FR3_SOURCE_16MMPEG`。建议在训练和续训时沿用相同的环境变量。

## 2. 准备数据

从保持原文件名和原始 HDF5 字段的示教开始。保留采集端生成的 `*.build_report.json`，以复现无效帧标记。固定的 90／10 轨迹划分由 ACT 审计生成。原始示教、原实验的私有清单、缓存视频、训练权重和日志需通过自己的存储另外转移。

```bash
./scripts/run_act.sh -m scripts.prepare_datasets 16mmbar gear 16mmpeg
```

已有原实验缓存时也可整体复制每个任务的 ACT 数据目录，包括 `lerobot/`、三个数据清单、`conversion_report.json` 和 `normalization_stats.json`，放在 `$FR3_ACT_STORE/datasets/<任务>/`。这些文件应从同一次数据准备中复制，保持审计指纹一致。完成复制后直接进入训练。需要复现原实验的逐条轨迹划分时使用这套原缓存和清单。[字段、缓存和目录说明](docs/data.md)

生成或复制清单后，可运行 `./scripts/run_act.sh -m scripts.verify_original_split`，用汇总 SHA-256 核对三个任务是否与原实验的 episode 顺序和划分一致。

## 3. 训练和恢复

```bash
# ACT 自动运行三任务。中断后重新运行，已有 latest 时会恢复。
./scripts/run_act.sh -u -m scripts.auto_train_scheduler

# DP 先做 CPU 数据与源码预检，再启动后台调度。
./fr3_dp1/scripts/run.sh -u -m dp_baseline.preflight
./fr3_dp1/scripts/start.sh
./fr3_dp1/scripts/status.sh
./fr3_dp1/scripts/tensorboard.sh
```

DP 在三个 ACT 任务完成并释放 GPU 后进入冒烟测试与正式训练。当前版本沿用单卡优先保证 ACT 的调度规则。没有用户级 systemd 的环境，可以用 `./fr3_dp1/scripts/run.sh -u -m dp_baseline.scheduler` 前台运行。TensorBoard 在本机回环地址监听，默认优先使用 6007。换机续训时复制完整的 `latest` 训练状态、相应的任务输出元数据及同版数据。

```bash
# 手动启动或续训单任务时，从对应调度器之外运行。
./scripts/run_act.sh -u -m scripts.train 16mmbar --resume
./fr3_dp1/scripts/resume.sh 16mmbar
```

## 4. 验证、导出和推理

```bash
./scripts/run_act.sh -m scripts.evaluate outputs/16mmbar/checkpoints/best
./scripts/run_act.sh -m scripts.export_models outputs/16mmbar/checkpoints/best ./act-16mmbar-export
./scripts/run_act.sh -m deployment.infer outputs/16mmbar/checkpoints/best obs-act.npz act-actions.npy --split

./fr3_dp1/scripts/export.sh "$PWD/fr3_dp1/outputs/16mmbar/checkpoints/best" "$PWD/dp-16mmbar-export"
./fr3_dp1/scripts/infer.sh "$PWD/dp-16mmbar-export" "$PWD/obs-dp.npz" --mode split --output "$PWD/dp-actions.npy"
```

ACT 接受一帧观测，DP 接受时间顺序为 `t-1, t` 的两帧观测。NPZ 键为 `top`、`side`、`wrist_left`、`wrist_right` 和 `state`，RGB 原始尺寸为 `480×640×3`。推理保存动作数组。

## 5. 检查

```bash
./fr3_dp1/scripts/run.sh -m unittest discover -s tests -v
```

数据合约测试在本机生成 DP 预检报告后运行。其余测试可用独立环境检查采样、恢复和 ACT 放行逻辑。上游许可文件保留在 [third_party](third_party/LeFlexiTac-LICENSE)。
