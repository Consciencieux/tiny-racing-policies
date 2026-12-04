# 仓库结构

```text
tiny-racing-policies/
├── train.cmd / train.sh     Windows、Linux 和 macOS 的训练启动器
├── experiment.toml         默认训练预算、课程配比、配速和验证参数
├── peak_racing/            Python 命令行、批次调度、训练与模型导出
├── simulator/              加入 Peak Racing 构建副本的训练场景、协议定义和补丁
├── tests/                  Python 回归测试
├── docs/
│   ├── ARCHITECTURE.md     训练数据流与模块职责
│   ├── STRUCTURE.md        目录与源码索引
│   └── superpowers/plans/  已记录的设计与实施计划
├── pyproject.toml          Python 依赖、uv 和 Pyright 配置
├── uv.lock                 锁定的依赖版本
├── requirements.txt        供 pip 安装的依赖清单
├── AGENTS.md               开发约定与验证入口
├── README.md               环境准备、训练、续训和游戏导入步骤
└── LICENSE                 项目许可证
```

## 源码位置

| 要修改的内容 | 入口 |
| --- | --- |
| 命令参数、新训与续训的选择 | [__main__.py](../peak_racing/__main__.py) · [launch.py](../peak_racing/launch.py) |
| 面板选项、按键、续训询问 | [panel.py](../peak_racing/panel.py) |
| 每个车手的进度行与日志 | [terminal.py](../peak_racing/terminal.py) |
| 车手组合、并行预算、批次锁、自动导出位置 | [batch.py](../peak_racing/batch.py) |
| 上游游戏版本、构建副本、补丁应用 | [prepare.py](../peak_racing/prepare.py) · [模拟器源文件与补丁](../simulator/) |
| 训练场景入口、Godot 通信和玩家输入 | [TrainingEntry.tscn](../simulator/TrainingEntry.tscn) · [TrainingEntry.cs](../simulator/TrainingEntry.cs) · [env.py](../peak_racing/env.py) · [player-input.patch](../simulator/player-input.patch) |
| 数值观测、追尾画面及帧格式 | [Observation.cs](../simulator/Observation.cs) · [observation.json](../simulator/observation.json) · [DriverView.cs](../simulator/DriverView.cs) · [vision.json](../simulator/vision.json) |
| 赛道划分、场景采样、轻量赛道生成 | [courses.json](../simulator/courses.json) · [scenarios.py](../peak_racing/scenarios.py) · [TrainingCourse.cs](../simulator/TrainingCourse.cs) |
| 合法行驶距离、奖励和回合结束条件 | [RouteProgress.cs](../simulator/RouteProgress.cs) · [EpisodeScore.cs](../simulator/EpisodeScore.cs) |
| 示范采集、留出集与视觉样本读取 | [demos.py](../peak_racing/demos.py) |
| 行为克隆、PPO 更新和恢复训练 | [train.py](../peak_racing/train.py) · [checkpoints.py](../peak_racing/checkpoints.py) |
| 固定场景回放、配速、慢弯分析和选模 | [evaluate.py](../peak_racing/evaluate.py) · [validation.py](../peak_racing/validation.py) |
| 策略网络、键盘与手柄动作头、ONNX 导出和校验 | [models.py](../peak_racing/models.py) |
| Godot 模拟器检查、Python 单元测试 | [check.py](../peak_racing/check.py) · [tests/](../tests/) |

## 本地生成目录

| 目录 | 查什么 |
| --- | --- |
| `.racing/player-world-v3/` | `prepare` 默认构建的 Godot 工程副本，含 `game/` 和记录上游版本的 `simulation.json` |
| `data/demos/` | 独立采集的专家示范和清单，可供匹配的训练批次复用 |
| `runs/<批次编号>/` | 续训使用的批次目录。含配置、日志和各车手的检查点、指标和验证报告。批次自行采集的示范也在这里 |
| `models/<批次编号>/<批次编号>_<观测>_<设备>/` | 游戏导入的车手文件夹，观测为 `state` 或 `vision`，设备为 `keyboard` 或 `gamepad` |

这些目录由 [.gitignore](../.gitignore) 排除。单观测、多观测批次的目录示例见 [README](../README.md#启动训练批次)。
