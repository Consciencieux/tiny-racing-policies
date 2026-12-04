# Tiny Racing Policies

用 Peak Racing 的 Road GT、赛道碰撞和计圈规则训练本地车手。每个环境有一辆学习车，Godot 以 120 Hz 推进物理，策略每四个物理步决定一次转向和油门或制动。一次动作持续期间若比赛结束，环境立即返回终止帧。

| 训练方法 | 输入 | 初始化与动作 |
| --- | --- | --- |
| `m0_bc` | 256 维 | 从正常风格 T0 的实际转向和踏板请求学习 |
| `m1_ppo` | 256 维 | 从随机初始化开始，用 PPO 学习完整动作 |
| `m2_bc_ppo` | 256 维 | 从同种子 M0 复制动作网络，重新初始化价值网络、探索方差和优化器 |
| `m3_residual_ppo` | 264 维 | 读取所选设备的 T0 输入并修正转向与踏板，初始确定性输出保持专家建议 |

## 玩家输入

键盘和手柄从第一个回合起分别训练。游戏发布版中的玩家输入代码在每个物理帧把按键或摇杆、踏板强度转换为车辆指令。模型每四帧更新一次输入。键盘选择左、松开、右以及刹车、松开、油门。手柄使用连续转向和有符号踏板强度。手柄值表示完成键位绑定与死区处理后的玩家操作强度，半油门产生 0.25 的油门指令。两种设备均使用玩家的自动挡刹车与倒车逻辑。训练场景使用车辆辅助，不叠加菜单中的弯前自动刹车。

示范保存实际送入玩家接口的输入。键盘示范让传统车手根据当前转向选择按键，手柄示范将目标油门还原成踏板强度。M3 的手柄残差范围为转向 0.35、踏板 0.50，键盘残差在每个轴上选减少一档、保持或增加一档。训练、示范、评估和历史对手按输入设备匹配。旧版直接车辆指令的运行记录保留在原目录。

导出包的 `model.json` 记录 `input_mode`。键盘 ONNX 的两列输出都是 -1、0、1，手柄输出为连续值。游戏接入时按该字段选择按键或手柄路径，键盘按住期间每个物理帧更新转向。残差模型还需要同帧专家建议。

## 准备环境

训练基于 Peak Racing **v0.1.0**（`766674bf53ca46adeb944fc57acec41b3004532e`）。需要 Git、uv、Python 3.12 或 3.13、Godot 4.7.2 .NET 和 .NET SDK 11.0.100。把游戏源码克隆到相邻目录，或在已有克隆中执行 `git fetch --tags`。若 Godot 未加入 PATH，用环境变量 `GODOT_BIN` 指定 .NET 版编辑器的可执行文件。

在 NVIDIA 训练机上，Python 调用 PyTorch 完成行为克隆及 PPO 的网络计算，Godot 在 CPU 上运行每辆车的物理与赛道规则。Windows x64 的锁文件选择 PyTorch 官方 CUDA 13.0 构建，需要兼容的 NVIDIA 驱动。下列命令在训练仓库根目录运行，最后一行检查显卡、策略前向计算与模拟器采样。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

```sh
uv sync --locked
uv run python -m peak_racing prepare --peak-racing ../Peak-Racing
uv run python -m peak_racing check --device cuda
```

`prepare` 从本地 Git 对象库读取发布提交，在新目录 `.racing/player-world` 中构建训练用工程。游戏仓库可以停在开发分支。训练场景直接调用游戏的车辆执行器、电脑车手和比赛规则。Python 通过本机 TCP 向每个独立 Godot 进程发送动作。若已有其他版本的工程，可用 `prepare --output` 指定新目录，并在采集、训练或检查时用 `--project` 选择它。示范集须用本版本重新采集。

`check` 在正式赛道和轻量赛道检查车辆步进、历史观测、残差动作、终止与截断。模型初始化、检查点读写与 ONNX 批量推理可单独检查。

```sh
uv run python -m unittest discover -s tests
```

## 启动训练批次

双击 [train.cmd](train.cmd)，选择键盘车手、手柄车手或两个车手。默认方法为 `m1_ppo`，种子为 11。也可从 PowerShell 指定训练参数。

```powershell
.\train.ps1 -InputMode keyboard -Method m1_ppo -Seed 11
.\train.ps1 -InputMode both -Method m1_ppo -Seed 11
```

每次新训在 `runs/` 下创建一个带唯一编号的目录，并把共用的算法、种子、课程和预算保存到 `experiment.json`。选两个车手时，先完成键盘车手及其导出，再开始手柄车手。每个车手都有自己的检查点、验证结果和日志。

```text
runs/<批次编号>/
  experiment.json
  keyboard/
    checkpoints/
    evaluation/
    metrics.csv
    training.log
    model/
  gamepad/
    ...
```

训练完成后，在游戏里选对应车手的 `model/` 文件夹。包内的文件名固定，`model.json` 记录批次编号和车手名称。

继续训练时，把脚本打印的批次路径传给 `-ResumeBatch`。省略 `-InputMode` 会接续该批次内的所有车手。已完成的车手会跳过训练，已有模型包会保留。可传 `-Check` 单独检查模拟器。试训用 `-Pilot` 生成独立批次。

```powershell
.\train.ps1 -ResumeBatch '<批次路径>'
.\train.ps1 -ResumeBatch '<批次路径>' -InputMode gamepad
.\train.ps1 -Check -InputMode both -Device cpu
```

也可以调用同一个批次入口。

```sh
uv run python -m peak_racing batch --input-mode both --method m1_ppo --seed 11
uv run python -m peak_racing batch --resume "<批次路径>"
```

训练 M0 或 M2 前，先为需要的车手用 `demos --input-mode keyboard` 或 `demos --input-mode gamepad` 采集示范。训练 M2 时，用 `-BcBatch '<M0 批次路径>'`（或 `batch --bc-batch`）选定同种子、同设备和同示范集的 M0 权重。

## 示范与训练

先采集一份冻结专家的示范集。默认目标为 20 万决策帧，最后一个回合会完整写出。每个回合单独保存，清单记录场景、步数、结束原因和训练或留出分组。同一输入设备的训练种子及 M0、M2 共用其示范集。下列研究命令可分别运行单设备与正式实验矩阵。

```sh
uv run python -m peak_racing demos
uv run python -m peak_racing train --method m0_bc --seed 11
uv run python -m peak_racing train --method m1_ppo --seed 11
uv run python -m peak_racing train --method m2_bc_ppo --seed 11
uv run python -m peak_racing train --method m3_residual_ppo --seed 11
```

M1、M3 可在环境准备好后直接训练。M0 在 PyTorch 中优化专家输入的负对数似然（手柄为高斯分布，键盘为两个分类分布），使用与 SB3 PPO 相同的双层 256 单元 Tanh 策略。每轮记录留出动作误差，并在独立验证赛道按闭环驾驶表现选择模型。M2 从 M0 的 `selected.zip` 开始。M3 的 rollout 保存策略采样的残差及其对数概率，车辆收到的合成动作另行记录。

预算、网络优化参数、专家风格与课程配比见 [experiment.toml](experiment.toml)。正式 PPO 默认用 4 个并行环境，每次更新采集 4,096 个决策步。基础驾驶、单车提速和交通阶段分别在第 245、733 和 1,465 次更新结束，共 6,000,640 步。课程按各场景实际采到的决策帧分配。训练使用 Street 1 和四条轻量路线；两条独立路线用于验证，Pinabashi 与另两条路线用于终测。

```sh
uv run python -m peak_racing pilot --seed 7
uv run python -m peak_racing run-matrix --seeds 11 23 37
uv run python -m peak_racing resume --run runs/main/gamepad/m1_ppo/seed_11
```

`pilot` 的 PPO 预算为 122 次更新，输出在 `runs/pilot`。`run-matrix` 串行执行正式组，跳过同配置的完整运行。每次验证的逐回合结果、训练指标和可恢复检查点保存在对应运行目录。重启从最近一次保存的完整更新和新的物理回合开始。训练默认使用 `--device auto`，优先选择 CUDA，未检测到 CUDA 时使用 CPU。传入 `--device cuda` 会在 CUDA 不可用时直接报错。可用 `--device cpu` 在本机检查或比较吞吐量。

## 固定与历史对手

选定正式 PPO 路线后，可以从同一个预算终点创建两个分支。各分支继续训练 977 次更新，共 4,001,792 个决策步。

```sh
uv run python -m peak_racing branch --run runs/main/gamepad/m2_bc_ppo/seed_11 --opponents fixed
uv run python -m peak_racing branch --run runs/main/gamepad/m2_bc_ppo/seed_11 --opponents history
```

历史分支使用第一轮各阶段的动作网络作为初始对手，按区块更新对手池。历史车手在 Python 环境进程中用 ONNX Runtime CPU 批量推理，残差合成和车辆物理在 Godot 中执行。采样弱对手只使用训练对局。

## 评价与导出

评价使用固定场景种子和确定性动作。加上 `--paired-t0` 会在相同场景重跑传统车手，并记录双方都有有效圈速的配对数与圈速差。训练与评价均可分别使用 `--config`、`--project` 指定配置和模拟器。对已有运行使用其保存的实验参数。

```sh
uv run python -m peak_racing evaluate --run runs/main/gamepad/m2_bc_ppo/seed_11 --split validation --paired-t0 --output runs/validation.json
uv run python -m peak_racing export --run runs/main/gamepad/m2_bc_ppo/seed_11 --output models/m2_seed11
uv run python -m peak_racing verify-export --model models/m2_seed11
uv run python -m peak_racing evaluate --model models/m2_seed11 --split test --output runs/test.json
```

模型包包含动作网络、观测字段与尺度、方法说明、相应的验证摘要和用于复查的输入输出样本。ONNX 输入为 `float32[batch, 256]` 或 `float32[batch, 264]`，输出为 `float32[batch, 2]`。M3 输出的两个值需与同一决策帧的 T0 基础动作合成。完整字段定义见 [observation.json](simulator/observation.json)。

## 上游源码

训练场景复用发布版的 GEVP 车辆与基于 Speed Dreams Simplix 的车手。构建副本保留游戏、插件与素材的许可证及署名。`simulator/expert.patch` 为训练开放前进竞速模式、驾驶风格、专家状态、赛道起点与有效圈数。PPO 由 Stable-Baselines3 实现。[Peak Racing v0.1.0 源码](https://github.com/Consciencieux/Peak-Racing/tree/v0.1.0) · [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html)
