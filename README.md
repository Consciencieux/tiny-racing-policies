# Tiny Racing Policies

本仓库是 [Peak Racing](https://github.com/Consciencieux/Peak-Racing) 的本地 AI 车手训练代码仓库。

开发文档见[开发约定](AGENTS.md)、[仓库结构](docs/STRUCTURE.md)和[训练架构](docs/ARCHITECTURE.md)。

| 训练方法 | 输入 | 初始化与动作 |
| --- | --- | --- |
| `m0_bc` | 256 维或画面 | 从正常风格 T0 的实际转向和踏板请求学习 |
| `m1_ppo` | 256 维或画面 | 从随机初始化开始，用 PPO 学习完整动作 |
| `m2_bc_ppo` | 256 维或画面 | 从同种子 M0 复制动作网络，重新初始化价值网络、探索方差和优化器 |
| `m3_residual_ppo` | 264 维 | 读取所选设备的 T0 输入并修正转向与踏板，初始确定性输出保持专家建议 |

键盘和手柄从第一个回合起分开训练。示范、训练、评估和历史对手都按输入设备匹配。

## 准备环境

需要 Git、Python 3.12 或 3.13、Godot 4.7.2 .NET 和 .NET SDK 11.0.100。把游戏源码克隆到相邻目录，或在已有克隆中执行 `git fetch --tags`。若 Godot 未加入 PATH，用环境变量 `GODOT_BIN` 指定 .NET 版编辑器的可执行文件。

Windows 双击 `train.cmd`，Linux 和 macOS 运行 `./train.sh`。两边都打开同一个设置面板。机器上有 [uv](https://docs.astral.sh/uv/) 时，启动器按 `uv.lock` 准备环境；没有 uv 时，使用 `.venv` 或 PATH 里的 Python 3.12。

Python 调用 PyTorch 完成行为克隆及 PPO 的网络计算，Godot 在 CPU 上运行每辆车的物理与赛道规则。设置面板只列出这台机器上可用的训练设备：有 NVIDIA 显卡时显示 CUDA，Apple 芯片上显示 Metal，两者都没有时只用 CPU，面板里不会出现用不了的选项。Windows x64 的锁文件选择 PyTorch 官方 CUDA 13.0 构建，需要兼容的 NVIDIA 驱动。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

推荐用 uv，版本和本仓库的锁文件一致：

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

`prepare` 从本地 Git 对象库读取发布提交，在新目录 `.racing/player-world-v3` 中构建训练用工程。游戏仓库可以停在开发分支。训练场景直接调用游戏的车辆执行器、电脑车手和比赛规则。Python 通过本机 TCP 向每个独立 Godot 进程发送动作。若已有其他版本的工程，可用 `prepare --output` 指定新目录，并在采集、训练或检查时用 `--project` 选择它。示范集须用本版本重新采集。

`check` 在正式赛道和轻量赛道检查车辆步进、历史观测、残差动作、终止与截断。模型初始化、检查点读写与 ONNX 批量推理可单独检查。

```sh
uv run python -m unittest discover -s tests
```

## 启动训练批次

双击 [train.cmd](train.cmd)（Linux 和 macOS 用 `./train.sh`）打开设置面板，用方向键选择观测、车手、训练方法、同时训练的车手数和计算设备，回车开始训练。最近一次训练已经完成并导出模型时，直接开始新的一批。最近一次还没完成时，先询问是接着训练，还是开始新的。面板默认选中 256 维数值、手柄和示范预训练后 PPO 微调（`m2_bc_ppo`），种子为 11。带参数运行直接按参数训练；再加 `--choose` 会先打开面板，把这些参数当成初始选中值。

```sh
uv run python -m peak_racing start --observation state --input-mode keyboard --pilot --seed 7
uv run python -m peak_racing start --observation vision --input-mode gamepad --pilot --seed 7
uv run python -m peak_racing start --observation state --input-mode keyboard --baseline-batch '<同种子 M1 批次路径>' --pilot --seed 7
uv run python -m peak_racing start --input-mode both --method m1_ppo --seed 11
uv run python -m peak_racing start --observation both --input-mode both --jobs 4
```

每次新训在 `runs/` 下创建一个带唯一编号的目录，并把共用的算法、种子、课程和预算保存到 `experiment.json`。面板选择“数值 + 纯视觉”和“键盘 + 手柄”即可训练四个模型。并行档默认选“自动”，按选中的车手数最多启动四个独立训练进程。选择 2 时最多两名车手同时训练，空出位置后接着训练下一名；选择 1 时依次训练。每个车手单独采集示范、预训练、验证、保存检查点并导出。

```text
runs/<批次编号>/
  experiment.json
  training.log
  keyboard/
    checkpoints/
    evaluation/
    metrics.csv
  gamepad/
    ...
```

交互终端为每个车手保留一行，显示示范采集、训练、验证和导出的当前阶段。批次的 `training.log` 按车手记录这些阶段与日志。上例为单观测批次。混合观测批次的运行目录为 `runs/<批次编号>/<state 或 vision>/<keyboard 或 gamepad>/`。同一批次共享采样环境上限 `sampling_env_budget`（默认 8）。四名车手同时训练时每名分到 2 个采样环境，每次 PPO 更新仍各采集 4096 步。每个车手的完整验证（含快检触发的补充验证）依次执行，其他车手可以继续采样。验证环境另由 `validation_workers` 控制。验证报告的 `timing.wait_seconds` 单独记录等待完整验证的时间。

最终模型按批次导出到 `models/<批次编号>/`。里面每个车手文件夹以批次编号开头，后缀依次表示观测方式和输入方式。四个车手全部选中时，同一批次包含四个模型包。

```text
models/<批次编号>/
  <批次编号>_state_keyboard/
  <批次编号>_state_gamepad/
  <批次编号>_vision_keyboard/
  <批次编号>_vision_gamepad/
```

游戏里打开批次目录，选择对应的车手文件夹。文件夹中包含 `policy.onnx` 和配套说明，`model.json` 中的车手名称与自动导出的文件夹同名。续训也会识别原先直接放在 `models/` 下或按观测方式归档的模型包。

继续训练时，把脚本打印的批次路径传给 `--resume`。省略观测和车手选项会接续整个批次。可用 `--observation vision --input-mode gamepad` 只接续视觉手柄车手。续训使用创建批次时分配的采样宽度，可用 `--jobs 1` 或 `--jobs 2` 降低并发。旧批次按原配置串行续训。已完成的车手会跳过训练，已有模型包会保留。可加 `--check` 单独检查模拟器。试训用 `--pilot` 生成独立批次。

```sh
uv run python -m peak_racing start --resume '<批次路径>'
uv run python -m peak_racing start --resume '<批次路径>' --input-mode gamepad
uv run python -m peak_racing start --check --input-mode both --device cpu
```

也可以调用同一个批次入口。

```sh
uv run python -m peak_racing batch --input-mode both --method m1_ppo --seed 11
uv run python -m peak_racing batch --resume "<批次路径>"
```

M2 批次自动复用设备、观测和单车课程配比相符的示范集，缺少时在批次内采集，并训练 M0。也可以用 `--bc-batch '<M0 批次路径>'` 选定同种子、同设备和同示范集的 M0 权重。

### 单车计时与配速验证

训练在 Street 1 的三个直道起点分别检查自主起步及约 56 km/h 接管。每个检查窗口为 3 秒，要求起步至少合法前进 3 米、接管至少 20 米，同时无接触和越界。M0 通过六项检查并在单车验证中取得有效完圈后才进入微调。每次验证的 JSON 保存首次油门时间、按键序列、最大横向偏移与接触数。M2 保存第零次更新作为选模候选。行为克隆默认用 20% 的抽样学习静止起步的前三秒，剩余样本覆盖后续驾驶。训练用示范量以 manifest 的实际步数为准。

256 维和纯视觉使用相同课程、奖励和配速标准，键盘和手柄各自与同设备的内置车手比较。单车提速阶段按决策帧分配为静止起步整圈 30%、飞驰圈 35%、慢弯 25%、纠偏 10%。静止起步整圈从发车计时。飞驰圈由内置车手助跑，在起点线前交给模型，过线才计时。助跑期间的动作和奖励均不计入训练。

每圈记录四段用时。慢弯从入弯前带速接管，沿程在 30、65、100 米记录分段时间、首次刹车位置和入段、最低、出段速度。PPO 每次完整验证轮换检查训练赛道的弯道。反复失败或比教师慢的弯道最多选三个，后续慢弯练习一半优先从中抽取。验证赛道和终测赛道独立于专项采样。

两条验证赛道都要通过。每条赛道的起步前三秒合法进度中位数至少为教师的 85%。静止起步整圈和飞驰圈分别要求至少 80% 的回合干净完圈，配对用时中位数不超过教师的 110%。同时通过直道检查，才会在交通阶段练习跟车和超车。模型退化时，后续新回合恢复单车练习。逐组成绩和相对教师的分段差值见验证报告的 `pace.tracks`，阈值见 [experiment.toml](experiment.toml)。

当两条验证赛道的两种整圈都有干净成绩时，训练额外保留单车计时检查点 `checkpoints/time_trial.zip`。选取时先比较最低干净完圈率，达到门槛后优先改善最慢一组的相对圈时。可用 `export --checkpoint time_trial` 导出这一版。

`--baseline-batch` 指定已完成的同设备、同观测和同种子 M1 批次。程序从原策略和优化器继续，按当前 M2 的学习率安排、场景种子和新增 PPO 预算训练，对照回放结果写入同批次的 `baseline/<设备>/evaluation/`，两组完成后可在 `<设备>/comparison.json` 对照相同新增步数的成绩。比较各自确定性回放和分任务成功率，另计示范量与 M1 原有训练步数。

### 验证频率与训练耗时

新批次在 M0 的第一轮、每五轮和预算末进行完整验证。PPO 每 61 次更新检查一次，每四个间隔及各阶段末做完整验证。周期检查紧邻阶段末时合并到阶段末。其余检查用六项直道和两条验证赛道各一个静止起步圈、一个飞驰圈。快检首次提示可以晋级、提示配速退化或 M0 即将耗尽耐心时，当前权重接受完整验证。交通放行和模型选择都以 `evaluation/validation_*.json` 为准，`quick_*.json` 记录快检趋势。

`validation_workers` 控制同时运行的验证环境数，独立评估也可使用 `evaluate --workers 4`。新批次按固定场景组启动 Godot，让每个回合在不同并行度下保留相同的物理前序。快检和同一权重的补充回放沿用相同分组。训练采样的环境数由 `envs` 单独控制，可以按 `state`、`vision` 分别设置，也可以给两者指定同一个整数。M2 可以复用同版本、同场景和同输入配置的 M0 教师参考成绩，第零次仍实际回放刚复制的车手。

| 记录 | 可查的耗时或成绩 |
| --- | --- |
| 示范集的 `manifest.json` | 采集秒数及实际决策数 |
| 车手的 `metrics.csv` | M0 拟合、留出集评估、闭环验证。PPO 整次更新、采样、环境往返、网络优化及决策吞吐量。环境往返已计入采样 |
| `checkpoint_times.csv` | 每次写盘的检查点名称和秒数 |
| `evaluation/validation_*.json` | 用例、决策数、实际并行数、快检复用数、验证墙钟时间及包含直道、慢弯和新跑教师回放的总工作量 |
| `complete.json` | 停止原因、训练有效用时、首次完整验证确认配速的时间与步数。M2 另记示范与预训练成本，复用旧权重时可以分开核算 |

`adaptive_m2 = true` 允许 M2 在已选 M0 和第零次完整验证匹配且都通过基础驾驶时提前进入提速课程。两条赛道的配速门槛仍由完整验证确认。单独的 M2 批次可以在配置中设置 `stop_clean_pass_rate`（0 到 1 之间且大于 0）。连续两次完整验证同时达到配速和干净超车率才会提前结束。干净超车率按直道和弯道中有移动对手的超车机会计算。等预算对照和历史对手实验跑满预算。

`vision_shared_encoder = true` 可用于对照纯视觉 PPO 的策略和价值网络共用卷积特征的效果。两组使用 `--bc-batch` 指向同一 M0 批次即可从同一车手起步。默认配置与模型导出入口见 [experiment.toml](experiment.toml)。

## 示范与训练

先采集一份冻结专家的示范集。默认目标为 20 万决策帧，最后一个回合会完整写出。每个回合单独保存，清单记录场景、步数、结束原因和训练或留出分组。同一输入设备的训练种子及 M0、M2 共用其示范集。下列研究命令可分别运行单设备与正式实验矩阵。

```sh
uv run python -m peak_racing demos
uv run python -m peak_racing train --method m0_bc --seed 11
uv run python -m peak_racing train --method m1_ppo --seed 11
uv run python -m peak_racing train --method m2_bc_ppo --seed 11
uv run python -m peak_racing train --method m3_residual_ppo --seed 11
```

视觉用玩家追尾画面的最近 4 帧 RGB（160×90），卷积网络从像素预测操作。M3 仅用于数值观测。M1、M3 可在环境准备好后直接训练。M0 在 PyTorch 中优化专家输入的负对数似然（手柄为高斯分布，键盘为两个分类分布），使用与 SB3 PPO 相同的双层 256 单元 Tanh 策略。每轮记录留出动作误差，并在独立验证赛道按闭环驾驶表现选择模型。M2 从 M0 的 `selected.zip` 开始。M3 的 rollout 保存策略采样的残差及其对数概率，车辆收到的合成动作另行记录。

预算、网络优化参数、专家风格与课程配比见 [experiment.toml](experiment.toml)。新的正式 PPO 批次数值默认用 8 个采样环境，纯视觉用 4 个，每次更新均采集 4,096 个决策步。恢复批次沿用其保存的环境数。使用 `--baseline-batch` 且未指定自定义配置时，两个对照组沿用原 M1 的采样环境数。基础驾驶、单车提速和交通阶段分别在第 245、733 和 1,465 次更新结束，共 6,000,640 步。课程按各场景实际采到的决策帧分配。训练使用 Street 1 和四条轻量路线；两条独立路线用于验证，Pinabashi 与另两条路线用于终测。

```sh
uv run python -m peak_racing pilot --seed 7
uv run python -m peak_racing run-matrix --seeds 11 23 37
uv run python -m peak_racing resume --run runs/main/state/gamepad/m1_ppo/seed_11
```

`pilot` 的 PPO 预算为 122 次更新，输出在 `runs/pilot`。`run-matrix` 串行执行正式组，跳过同配置的完整运行。每次验证的逐回合结果、训练指标和可恢复检查点保存在对应运行目录。重启从最近一次保存的完整更新和新的物理回合开始。训练默认使用 `--device auto`，优先选择 CUDA，未检测到 CUDA 时使用 CPU。传入 `--device cuda` 会在 CUDA 不可用时直接报错。可用 `--device cpu` 在本机检查或比较吞吐量。

## 固定与历史对手

选定正式 PPO 路线后，可以从同一个预算终点创建两个分支。各分支继续训练 977 次更新，共 4,001,792 个决策步。

```sh
uv run python -m peak_racing branch --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --opponents fixed
uv run python -m peak_racing branch --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --opponents history
```

历史分支使用第一轮各阶段的动作网络作为初始对手，按区块更新对手池。历史车手在 Python 环境进程中用 ONNX Runtime CPU 批量推理，残差合成和车辆物理在 Godot 中执行。采样弱对手只使用训练对局。

## 评价与导出

评价使用固定场景种子和确定性动作。加上 `--paired-t0` 会在相同场景重跑传统车手，并记录双方都有有效圈速的配对数与圈速差。训练与评价均可分别使用 `--config`、`--project` 指定配置和模拟器。对已有运行使用其保存的实验参数。

```sh
uv run python -m peak_racing evaluate --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --split validation --paired-t0 --output runs/validation.json
uv run python -m peak_racing export --run runs/main/state/gamepad/m2_bc_ppo/seed_11 --output models/m2_seed11/m2_seed11_state_gamepad
uv run python -m peak_racing verify-export --model models/m2_seed11/m2_seed11_state_gamepad
uv run python -m peak_racing evaluate --model models/m2_seed11/m2_seed11_state_gamepad --split test --output runs/test.json
```

模型包包含动作网络、观测定义、方法说明、验证摘要和用于复查的输入输出样本。数值模型的 ONNX 输入为 `float32[batch, 256]` 或 `float32[batch, 264]`，纯视觉模型为 `float32[batch, 12, 90, 160]`。输出均为 `float32[batch, 2]`。M3 输出的两个值需与同一决策帧的 T0 基础动作合成。游戏导入的是 `models/` 中对应的车手文件夹。[数值观测](simulator/observation.json) · [视觉帧格式](simulator/vision.json)

## 上游源码

训练场景复用发布版的 GEVP 车辆与基于 Speed Dreams Simplix 的车手。构建副本保留游戏、插件与素材的许可证及署名。`simulator/expert.patch` 为训练开放前进竞速模式、驾驶风格、专家状态、赛道起点与有效圈数。PPO 由 Stable-Baselines3 实现。[Peak Racing v0.1.0 源码](https://github.com/Consciencieux/Peak-Racing/tree/v0.1.0) · [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/stable/modules/ppo.html)
