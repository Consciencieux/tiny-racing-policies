# 仓库结构

```text
tiny-racing-policies/
├── train.cmd / train.sh    训练启动器
├── experiment.toml         默认配置
├── peak_racing/            Python 源码
├── simulator/              训练场景、协议定义和上游补丁
├── tests/                  Python 回归测试
├── docs/                   训练架构、配置参考、本文件
├── TODO.md
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── requirements.txt
└── LICENSE
```

## 源码位置

| 要修改的内容 | 入口 |
| --- | --- |
| 命令参数、新训与续训的选择 | [__main__.py](../peak_racing/__main__.py) · [launch.py](../peak_racing/launch.py) |
| 面板选项、按键、续训询问 | [panel.py](../peak_racing/panel.py) |
| 每个车手的进度行与日志 | [terminal.py](../peak_racing/terminal.py) |
| 车手组合、并行预算、批次锁、导出位置 | [batch.py](../peak_racing/batch.py) |
| 上游版本、构建副本、补丁应用 | [prepare.py](../peak_racing/prepare.py) · [simulator/](../simulator/) |
| 训练场景入口、Godot 通信、玩家输入 | [TrainingEntry.cs](../simulator/TrainingEntry.cs) · [TrainingEntry.tscn](../simulator/TrainingEntry.tscn) · [env.py](../peak_racing/env.py) · [player-input.patch](../simulator/player-input.patch) |
| 数值观测、追尾画面及帧格式 | [Observation.cs](../simulator/Observation.cs) · [observation.json](../simulator/observation.json) · [DriverView.cs](../simulator/DriverView.cs) · [vision.json](../simulator/vision.json) · [chase-camera.patch](../simulator/chase-camera.patch) |
| 赛道划分、场景采样、轻量赛道生成 | [courses.json](../simulator/courses.json) · [scenarios.py](../peak_racing/scenarios.py) · [TrainingCourse.cs](../simulator/TrainingCourse.cs) |
| 合法距离、奖励、回合结束条件 | [RouteProgress.cs](../simulator/RouteProgress.cs) · [EpisodeScore.cs](../simulator/EpisodeScore.cs) |
| 示范采集、留出集、视觉样本读取 | [demos.py](../peak_racing/demos.py) |
| 行为克隆、PPO 更新、恢复训练 | [train.py](../peak_racing/train.py) · [checkpoints.py](../peak_racing/checkpoints.py) |
| 回放、配速、慢弯分析、并行验证 | [evaluate.py](../peak_racing/evaluate.py) |
| 验证分层、晋级、选模 | [validation.py](../peak_racing/validation.py) |
| 策略网络、动作头、ONNX 导出与校验 | [models.py](../peak_racing/models.py) |
| 模拟器检查、单元测试 | [check.py](../peak_racing/check.py) · [tests/](../tests/) |

## 运行产物

批次目录由面板和 `start`/`batch` 产生：

```text
runs/<批次编号>/                 例：2026-12-04_m1_ppo_seed7_<随机后缀>
  experiment.json
  training.log
  <车手键>/                      keyboard、gamepad；observation = both 时为 state/keyboard 等
    checkpoints/                latest、selected、final、time_trial
    evaluation/
    metrics.csv
    checkpoint_times.csv
    complete.json
    comparison.json
```

`train`、`pilot`、`run-matrix`、`resume`、`branch` 按观测、设备、方法和种子各建一个目录：

```text
runs/main/<state 或 vision>/<keyboard 或 gamepad>/<方法>/seed_<种子>/
runs/pilot/<state 或 vision>/<keyboard 或 gamepad>/<方法>/seed_<种子>/
runs/main/.../seed_<种子>/branches/<fixed 或 history>/
```

模型包：

```text
models/<批次编号>/<批次编号>_<state 或 vision>_<keyboard 或 gamepad>/
  policy.onnx
  model.json
  observation.json
  capability.json
  reference.npz
```

## 本地生成目录

`.racing/`、`data/demos/`、`runs/`、`models/` 由 [.gitignore](../.gitignore) 排除。`.racing/player-world-v3/` 是 `prepare` 默认构建的工程副本，`simulation.json` 记录上游版本。
