# 数据字段、缓存和运行目录

## HDF5 布局

```text
FR3_RAW_ROOT/
├── demo_*.h5                         # 16mmbar 只检查直属 HDF5
└── dataset/
    ├── gear-insert-big2small/        # gear
    └── 16mm-peg-in-hole/             # 16mmpeg
```

支持 `.hdf5`、`.h5` 和 `.hd5`。三个任务可分别覆盖数据目录。每条示教需要有正确定义的 `task_name`、`success`、`total_steps` 和 `nominal_hz`。原始数据按只读方式打开。

| 模态 | 字段及顺序 |
| --- | --- |
| 视觉 | `observations/rgb/top`、`observations/rgb/side`、`observations/rgb/wrist`，wrist 轴顺序为 wrist1、wrist2 |
| 状态 | `observations/robot_state/q` 7 维、`observations/robot_state/dq` 7 维、`observations/gripper/gPO` 1 维 |
| 动作 | `actions/gello_q` 7 维 FR3 关节目标、`actions/gello_gripper_cmd` 1 维开合比例 |

GELLO 夹爪指令为 0 闭合、1 张开。机器人实测 gPO 随闭合增大。动作和观测保持采集 HDF5 的原有行对齐。缺少真实时间戳时，使用明确标记的标称 30 Hz。

## 本地生成的文件

ACT 对示教按采集时间排序，拒绝损坏、未成功或重复轨迹，并记录递补。无效帧保留原始索引并在训练窗口中屏蔽。审计及转换后，各任务目录包含如下文件。

```text
FR3_ACT_STORE/
├── datasets/<task>/
│   ├── inventory.csv
│   ├── selected_episodes.csv
│   ├── dataset_report.json
│   ├── dataset_split.json
│   ├── conversion_report.json
│   ├── normalization_stats.json
│   └── lerobot/{data,meta,videos}/
├── logs/<task>/
└── outputs/<task>/{checkpoints,tensorboard}/
FR3_DP_STORE/
├── reports/<task>/validation_windows.json
├── logs/<task>/
├── outputs/<task>/checkpoints/
└── tensorboard/
```

ACT 审计可暂存 Zstd 无损裁剪图像，随后转换为 LeRobot 格式。长期缓存使用 H.264 MP4 保存四路已经裁好的 RGB，使用 Parquet 保存状态、动作、时间戳和原始帧索引。DP 的数据目录指向 ACT 的同一份缓存。两种策略按需解码、缩放到 `224×406`，并在训练时计算视觉特征。

将已有缓存迁移到另一台机器时，清单和转换报告需来自同一次审计。缓存包含训练和验证轨迹。复用同一批示教时应保留全部无效帧范围和轨迹索引，验证集不参加归一化拟合。
