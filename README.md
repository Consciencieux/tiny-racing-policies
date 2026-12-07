# Tiny Racing Policies

本仓库是 [Peak Racing](https://github.com/Consciencieux/Peak-Racing) 的本地 AI 车手训练代码。Python 用 PyTorch 和 Stable-Baselines3 学习策略，Godot 在 CPU 上推进车辆物理、赛道和比赛规则，导出的 ONNX 模型由游戏加载。

| 方法 | 可选观测 | 训练方式 |
| --- | --- | --- |
| `m0_bc` | 数值、画面 | 模仿内置车手 T0 的转向和踏板请求 |
| `m1_ppo` | 数值、画面 | 从零开始用 PPO 学习驾驶 |
| `m2_bc_ppo` | 数值、画面 | 接着同种子的 M0 车手用 PPO 微调 |
| `m3_residual_ppo` | 数值 | 学习修正 T0 的转向和踏板 |

键盘和手柄从第一个回合起分开训练。示范、训练、评估和历史对手都按输入设备匹配。

各方法如何使用示范、如何晋级，见[示范、课程与配速](docs/ARCHITECTURE.md#示范课程与配速)。修改训练代码前请读[开发约定](AGENTS.md)。

## 准备环境

需要 Git、Python 3.12 或 3.13、Godot 4.7.2 .NET 和 .NET SDK 11.0.100。把游戏源码克隆到相邻目录，或在已有克隆中执行 `git fetch --tags`。若 Godot 未加入 PATH，用环境变量 `GODOT_BIN` 指定 .NET 版编辑器的可执行文件。

训练使用的车辆和赛道来自固定提交的 Peak Racing，构建副本保留游戏、插件和素材的许可证及署名。

启动器优先使用 [uv](https://docs.astral.sh/uv/) 按 `uv.lock` 准备环境。没有 uv 时，使用已安装依赖的虚拟环境或 PATH 中受支持的 Python。

设置面板只列出这台机器上可用的训练设备：有 NVIDIA 显卡时显示 CUDA，Apple 芯片上显示 Metal，两者都没有时只用 CPU。Windows x64 的锁文件选择 PyTorch 官方 CUDA 13.0 构建，需要兼容的 NVIDIA 驱动。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

使用 uv 安装并检查模拟器：

```sh
uv sync --locked
uv run python -m peak_racing prepare --peak-racing ../Peak-Racing
uv run python -m peak_racing check --device auto
```

使用 pip 时，在虚拟环境中安装锁定的依赖：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m peak_racing prepare --peak-racing ../Peak-Racing
.venv/bin/python -m peak_racing check --device auto
```

Windows 把 `.venv/bin/python` 换成 `.venv\Scripts\python`。后面的 `uv run python -m` 也可以换成虚拟环境中的解释器。

`prepare` 从本地游戏仓库读取发布提交，在 `.racing/player-world-v3` 中构建训练工程。`check` 在构建好的工程中检查车辆步进、观测、残差动作与终止条件。若用 `prepare --output` 指定新目录，运行 `check` 时用 `--project` 指向同一目录。

要用同一数值观测分别检查键盘和手柄车手，可以运行：

```sh
uv run python -m peak_racing start --check --input-mode both --device cpu
```

## 启动训练

Windows 双击 `train.cmd`，Linux 和 macOS 运行 `./train.sh` 打开设置面板。用方向键选择观测方式、控制方式、训练方法、并行数量和计算设备，回车开始训练。最近一次训练还没完成时，面板先询问是接着训练还是重新开始。默认选中 256 维数值、手柄、示范预训练后 PPO 微调（`m2_bc_ppo`）和种子 11。

带参数运行会直接采用所给选项，加 `--choose` 可先在面板中调整。用 `--pilot` 创建独立的试训批次。

```sh
uv run python -m peak_racing start --observation state --input-mode keyboard --pilot --seed 7
uv run python -m peak_racing start --observation vision --input-mode gamepad --pilot --seed 7
uv run python -m peak_racing start --input-mode both --method m1_ppo --seed 11
uv run python -m peak_racing start --observation both --input-mode both --jobs 4
```

新批次保存在 `runs/` 下。选择多种观测和输入设备时，每种组合训练一名车手。`--jobs` 可取 1、2 或 4，省略时按车手数并行。要调整采样预算、课程配比或配速门槛，用 `--config` 指定实验配置，参数见[配置参考](docs/CONFIG.md)。

训练默认使用 `--device auto`，传入 `--device cuda` 时 CUDA 不可用会直接报错，`--device cpu` 在本机检查或比较吞吐时使用。

### 复用 M0 或加入 M1 对照

M2 批次自动复用设备、观测和单车课程配比相符的示范集，缺少时在批次内采集，并训练 M0。`--bc-batch '<M0 批次路径>'` 可以指定同种子、同设备和同示范集的 M0 权重。`--baseline-batch` 指定已完成的同设备、同观测和同种子 M1 批次，从原策略和优化器继续训练。两组如何按相同的新增步数比较，见 [M2 对照与提前提速](docs/ARCHITECTURE.md#m2-对照与提前提速)。

```sh
uv run python -m peak_racing start --observation state --input-mode keyboard --baseline-batch '<同种子 M1 批次路径>' --pilot --seed 7
```

## 续训

把脚本打印的批次路径传给 `--resume`。省略观测和车手选项会接续整个批次，也可以只接续指定车手。续训沿用创建批次时分配的采样环境数。可用 `--jobs` 降低车手并发数，最高为创建批次时的档位。没有记录并发档的旧批次按串行继续。已完成的车手和已导出的模型会保留。

```sh
uv run python -m peak_racing start --resume '<批次路径>'
uv run python -m peak_racing start --resume '<批次路径>' --input-mode gamepad
```

也可用 `batch` 从命令行新建或接续批次。

## 示范与研究命令

下列命令按观测、输入设备、方法和种子组织独立运行，用于正式实验矩阵和历史对手。日常训练用 `start`。

```sh
uv run python -m peak_racing demos
uv run python -m peak_racing train --method m0_bc --seed 11
uv run python -m peak_racing train --method m1_ppo --seed 11
uv run python -m peak_racing train --method m2_bc_ppo --seed 11
uv run python -m peak_racing train --method m3_residual_ppo --seed 11
uv run python -m peak_racing pilot --seed 7
uv run python -m peak_racing run-matrix --seeds 11 23 37
uv run python -m peak_racing resume --run runs/main/state/gamepad/m1_ppo/seed_11
```

`demos` 按输入设备采集冻结专家的示范集。`pilot` 使用配置中的试训预算，输出在 `runs/pilot`。`run-matrix` 串行执行正式组，跳过已完成的同配置运行。

选定正式 PPO 路线后，可以从同一个预算终点创建两个分支：

```sh
uv run python -m peak_racing branch --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --opponents fixed
uv run python -m peak_racing branch --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --opponents history
```

## 评价与导出

评价使用固定场景种子和确定性动作。`--paired-t0` 会在相同场景重跑传统车手，并记录双方都有效完成的配对数与圈速差。对已有运行使用其保存的实验参数，`--workers` 指定并行验证环境数。解读配对覆盖率和圈速差、比较候选检查点时，见[验证分层与选模](docs/ARCHITECTURE.md#验证分层与选模)。

```sh
uv run python -m peak_racing evaluate --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --split validation --paired-t0 --output runs/validation.json
uv run python -m peak_racing export --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --output models/m2_seed11/m2_seed11_state_gamepad
uv run python -m peak_racing verify-export --model models/m2_seed11/m2_seed11_state_gamepad
uv run python -m peak_racing evaluate --model models/m2_seed11/m2_seed11_state_gamepad --split test --output runs/test.json
```

`--checkpoint` 可取 `selected`、`final`、`latest` 或 `time_trial`，默认导出完整验证选出的 `selected`。批次训练自动将模型导出到 `models/<批次编号>/`。选中该批次下的[车手文件夹](docs/STRUCTURE.md#模型包)，即可在 Peak Racing 的[比赛设置](https://github.com/Consciencieux/Peak-Racing/blob/dev/docs/FEATURES.md#比赛)中导入并开始展示。
