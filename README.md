# Tiny Racing Policies

本仓库是 [Peak Racing](https://github.com/Consciencieux/Peak-Racing) 的本地 AI 车手训练代码。Python 用 PyTorch 和 Stable-Baselines3 学习策略，Godot 在 CPU 上推进车辆物理、赛道和比赛规则，导出的 ONNX 模型由游戏加载。

| 训练方法 | 输入 | 初始化与动作 |
| --- | --- | --- |
| `m0_bc` | 256 维或画面 | 从正常风格 T0 的实际转向和踏板请求学习 |
| `m1_ppo` | 256 维或画面 | 从随机初始化开始，用 PPO 学习完整动作 |
| `m2_bc_ppo` | 256 维或画面 | 从同种子 M0 复制动作网络，重新初始化价值网络、探索方差和优化器 |
| `m3_residual_ppo` | 264 维 | 读取所选设备的 T0 输入并修正转向与踏板，初始确定性输出保持专家建议 |

键盘和手柄从第一个回合起分开训练。示范、训练、评估和历史对手都按输入设备匹配。

开发文档见[开发约定](AGENTS.md)、[训练架构](docs/ARCHITECTURE.md)、[仓库结构](docs/STRUCTURE.md)和[待办](TODO.md)。

## 准备环境

需要 Git、Python 3.12 或 3.13、Godot 4.7.2 .NET 和 .NET SDK 11.0.100。把游戏源码克隆到相邻目录，或在已有克隆中执行 `git fetch --tags`。若 Godot 未加入 PATH，用环境变量 `GODOT_BIN` 指定 .NET 版编辑器的可执行文件。

Windows 双击 `train.cmd`，Linux 和 macOS 运行 `./train.sh`。两边都打开同一个设置面板。机器上有 [uv](https://docs.astral.sh/uv/) 时，启动器按 `uv.lock` 准备环境；没有 uv 时，使用 `.venv` 或 PATH 里的 Python 3.12。

设置面板只列出这台机器上可用的训练设备：有 NVIDIA 显卡时显示 CUDA，Apple 芯片上显示 Metal，两者都没有时只用 CPU。Windows x64 的锁文件选择 PyTorch 官方 CUDA 13.0 构建，需要兼容的 NVIDIA 驱动。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

推荐用 uv：

```sh
uv sync --locked
uv run python -m peak_racing prepare --peak-racing ../Peak-Racing
uv run python -m peak_racing check --device auto
```

也可以用 pip。[requirements.txt](requirements.txt) 从锁文件导出，并指向 PyTorch 的 CUDA 13.0 索引，这样 Windows 不会装到 CPU 版 torch。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m peak_racing prepare --peak-racing ../Peak-Racing
.venv/bin/python -m peak_racing check --device auto
```

Windows 把 `.venv/bin/python` 换成 `.venv\Scripts\python`。后面的 `uv run python -m` 也可以换成这个解释器。更新依赖后重新导出 [requirements.txt](requirements.txt)，并保留文件开头的 `--extra-index-url`。

`prepare` 从本地 Git 对象库读取发布提交，在 `.racing/player-world-v3` 中构建训练用工程。游戏仓库可以停在开发分支。训练场景直接调用游戏的车辆执行器、电脑车手和比赛规则。Python 通过本机 TCP 向每个独立 Godot 进程发送动作。若已有其他版本的工程，可用 `prepare --output` 指定新目录，并在采集、训练或检查时用 `--project` 选择它。示范集须用同一版本重新采集。

`check` 在正式赛道和轻量赛道上检查车辆步进、历史观测、残差动作、终止与截断。模型初始化、检查点读写与 ONNX 批量推理由单元测试覆盖。

```sh
uv run python -m unittest discover -s tests
```

## 启动训练

双击 [train.cmd](train.cmd)（Linux 和 macOS 用 `./train.sh`）打开设置面板，用方向键选择观测、车手、训练方法、同时训练的车手数和计算设备，回车开始训练。最近一次训练已经完成并导出模型时，直接开始新的一批；最近一次还没完成时，先询问是接着训练还是重新开始。面板默认选中 256 维数值、手柄、示范预训练后 PPO 微调（`m2_bc_ppo`）和种子 11。

带参数运行直接按参数训练；再加 `--choose` 会先打开面板，把这些参数当成初始选中值。

```sh
uv run python -m peak_racing start --observation state --input-mode keyboard --pilot --seed 7
uv run python -m peak_racing start --observation vision --input-mode gamepad --pilot --seed 7
uv run python -m peak_racing start --observation state --input-mode keyboard --baseline-batch '<同种子 M1 批次路径>' --pilot --seed 7
uv run python -m peak_racing start --input-mode both --method m1_ppo --seed 11
uv run python -m peak_racing start --observation both --input-mode both --jobs 4
```

每次新训在 `runs/` 下创建一个带日期、方法和种子的批次目录，把共用的算法、种子、课程和预算写入 `experiment.json`。面板选择“数值 + 纯视觉”和“键盘 + 手柄”即可训练四个车手。并行档默认选“自动”，按选中的车手数最多启动四个独立训练进程；选择 2 时最多两名车手同时训练，空出位置后接着训练下一名；选择 1 时依次训练。每个车手单独采集示范、预训练、验证、保存检查点并导出。

同一批次共享采样环境上限 `sampling_env_budget`（默认 8）。四名车手同时训练时每名分到 2 个采样环境，每次 PPO 更新仍各采集 4096 步。每个车手的完整验证依次执行，其他车手可以继续采样；验证环境数由 `validation_workers` 控制。批次目录、运行目录和模型包的布局见[仓库结构](docs/STRUCTURE.md#运行目录)，调度与验证机制见[训练架构](docs/ARCHITECTURE.md)。

## 续训

把脚本打印的批次路径传给 `--resume`。省略观测和车手选项会接续整个批次，也可以只接续指定的车手。续训沿用创建批次时分配的环境数，可用 `--jobs 1` 或 `--jobs 2` 降低并发，但不能高于创建批次时的档位；没有记录并发档的旧批次按串行继续。已完成的车手会跳过训练，已有模型包会保留。`--check` 只检查模拟器，不训练。试训用 `--pilot` 生成独立批次。

```sh
uv run python -m peak_racing start --resume '<批次路径>'
uv run python -m peak_racing start --resume '<批次路径>' --input-mode gamepad
uv run python -m peak_racing start --check --input-mode both --device cpu
```

也可以调用同一个批次入口：

```sh
uv run python -m peak_racing batch --input-mode both --method m1_ppo --seed 11
uv run python -m peak_racing batch --resume "<批次路径>"
```

M2 批次自动复用设备、观测和单车课程配比相符的示范集，缺少时在批次内采集，并训练 M0。也可以用 `--bc-batch '<M0 批次路径>'` 选定同种子、同设备和同示范集的 M0 权重。`--baseline-batch` 指定已完成的同设备、同观测和同种子 M1 批次，从原策略和优化器继续训练，两组结果写入同一批次的 `comparison.json`，比较口径见[训练架构](docs/ARCHITECTURE.md#m2-对照与提前提速)。

## 示范与研究命令

下列命令不经批次调度，按「观测 / 输入设备 / 方法 / 种子」各建一个运行目录，目录布局见[仓库结构](docs/STRUCTURE.md#研究运行目录)。它们用于正式实验矩阵和历史对手，日常训练用上面的 `start`。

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

`demos` 按输入设备采集冻结专家的示范集，默认目标为 20 万决策帧。每个回合单独保存，清单记录场景、步数、结束原因和训练或留出分组。同一设备的训练种子及 M0、M2 共用其示范集。

`pilot` 的 PPO 预算为 122 次更新，输出在 `runs/pilot`。`run-matrix` 串行执行正式组，跳过同配置的完整运行。预算、课程配比、网络参数和阈值都在 [experiment.toml](experiment.toml)。训练默认使用 `--device auto`，传入 `--device cuda` 时 CUDA 不可用会直接报错，`--device cpu` 在本机检查或比较吞吐时使用。

选定正式 PPO 路线后，可以从同一个预算终点创建两个分支，各继续训练 977 次更新。历史分支使用第一轮各阶段的动作网络作为初始对手，按区块更新对手池；历史车手在 Python 环境进程中用 ONNX Runtime CPU 批量推理。

```sh
uv run python -m peak_racing branch --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --opponents fixed
uv run python -m peak_racing branch --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --opponents history
```

## 评价与导出

评价使用固定场景种子和确定性动作。`--paired-t0` 会在相同场景重跑传统车手，并记录双方都有有效圈速的配对数与圈速差。训练与评价均可分别使用 `--config`、`--project` 指定配置和模拟器；对已有运行使用其保存的实验参数。`--workers` 指定并行验证环境数。

```sh
uv run python -m peak_racing evaluate --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --split validation --paired-t0 --output runs/validation.json
uv run python -m peak_racing export --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --output models/m2_seed11/m2_seed11_state_gamepad
uv run python -m peak_racing verify-export --model models/m2_seed11/m2_seed11_state_gamepad
uv run python -m peak_racing evaluate --model models/m2_seed11/m2_seed11_state_gamepad --split test --output runs/test.json
```

导出器把策略的动作网络写成 `policy.onnx`，与模型说明、观测定义、验证摘要和参考样本一起打包，并用 ONNX Runtime 核对单样本及批量推理。`--checkpoint` 可取 `selected`、`final`、`latest` 或 `time_trial`，默认导出完整验证选出的 `selected`。批次训练会自动把选中的模型导出到 `models/<批次编号>/`。

模型包包含动作网络、观测定义、方法说明、验证摘要和用于复查的输入输出样本。数值模型的 ONNX 输入为 `float32[batch, 256]` 或 `float32[batch, 264]`，纯视觉模型为 `float32[batch, 12, 90, 160]`。输出均为 `float32[batch, 2]`。M3 输出的两个值需与同一决策帧的 T0 基础动作合成。游戏导入的是 `models/` 中对应的车手文件夹。[数值观测](simulator/observation.json) · [视觉帧格式](simulator/vision.json)

## 上游源码

训练场景复用发布版的 GEVP 车辆与基于 Speed Dreams Simplix 的车手。构建副本保留游戏、插件与素材的许可证及署名。`simulator/` 下的补丁为训练开放前进竞速模式、驾驶风格、专家状态、赛道起点与有效圈数。PPO 由 Stable-Baselines3 实现。[Peak Racing 源码](https://github.com/Consciencieux/Peak-Racing) · [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html)
