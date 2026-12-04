# 训练架构

一次训练批次共享算法、课程和种子。批次里每个「观测方式 × 输入设备」组合是一个车手，各自采样、更新权重、接受验证并导出。游戏负责车辆和赛道物理，Python 负责安排场景和学习驾驶策略。[批次调度](../peak_racing/batch.py) · [源码索引](STRUCTURE.md)

## 启动与并行

`train.cmd` 和 `train.sh` 共用 Python 的 `start` 入口。面板把选择交给 `launch.py`，由 `batch.py` 创建或打开批次的 `experiment.json`。新建时写入共用配置、模拟器路径和各车手的采样环境数。续训从这份清单读取配置，可以继续整个批次，也可以指定其中的车手。[启动流程](../peak_racing/launch.py) · [批次清单与调度](../peak_racing/batch.py)

车手并行和环境并行是两层。前者让不同模型同时训练，后者让同一个 PPO 模型从多个 Godot 环境收集一次更新所需的样本。调度器在批次的采样环境预算内为车手分配环境。并行车手通过事件队列把进度和日志交给主进程，各自可以继续采样，同一批次的完整验证依次进行。[采样环境](../peak_racing/train.py) · [进度与日志](../peak_racing/terminal.py) · [验证调度](../peak_racing/validation.py)

## 一次驾驶决策

`prepare` 从本地游戏仓库导出固定提交，在训练副本应用专家、玩家输入和追尾相机补丁，加入训练场景并构建。每个 `RacingEnv` 启动一个 Godot 进程，并通过本机 TCP 与它通信。`reset` 指定赛道、起步方式和对手，`step` 发送动作。Godot 在多个物理帧内保持该输入，返回下一次观测、奖励、终止标志和比赛指标。[构建](../peak_racing/prepare.py) · [Gymnasium 环境](../peak_racing/env.py) · [Godot 训练场景](../simulator/TrainingEntry.cs)

| 观测 | 策略实际看到的内容 |
| --- | --- |
| `state` | 自车历史状态、前方道路、附近车辆和任务信息，共 256 维。M3 残差策略另读 8 个专家字段，共 264 维。[数值定义](../simulator/observation.json) |
| `vision` | 玩家追尾视角的最近 4 帧 RGB 画面，每帧 160 × 90。Python 按从旧到新的顺序堆叠颜色通道。圈速、位置和碰撞信息供环境评分与验证使用，策略输入只有像素。[画面定义](../simulator/vision.json) · [取帧](../simulator/DriverView.cs) |

两种策略都输出转向和纵向踏板请求。键盘的每个轴有三个选择，手柄输出两个连续值。训练场景在每个物理帧将请求交给游戏的 `PlayerDrivingInput.ReadControls`，再由 `VehicleHandle.ApplyInput` 驱动车辆。这样，键盘持续按住方向键会逐渐打方向，示范也能记录映射前的按键，而实际轮角和踏板响应仍由游戏决定。[玩家输入接口](../simulator/player-input.patch) · [动作执行与示范记录](../simulator/TrainingEntry.cs)

## 示范、课程与选模

默认的 M2 先训练 M0。内置车手跑完整回合，示范集按回合分出训练集和留出集。M0 学习预测该设备的专家输入。M2 从匹配观测、设备、种子和示范集的 M0 检查点复制策略网络，再用 Stable-Baselines3 的 PPO 微调。M1 从随机策略直接训练，M3 在数值观测下学习修正专家动作。[示范数据](../peak_racing/demos.py) · [训练循环](../peak_racing/train.py) · [网络与动作](../peak_racing/models.py)

课程先练基础驾驶，再练静止起步整圈、飞驰圈和慢弯。采样器按实际决策帧分配练习。验证在固定场景中用确定性动作回放，与同设备的内置车手比较。快检提示配速变化时，完整验证负责确认。达到配速标准后才开放交通训练，退化后恢复单车练习。慢弯专项使用训练赛道上的探测结果。配速门槛与课程比例集中在实验配置中。[采样器](../peak_racing/scenarios.py) · [回放与配速计算](../peak_racing/evaluate.py) · [晋级与选模](../peak_racing/validation.py) · [实验配置](../experiment.toml)

## 续训与游戏导出

同一车手有三种常用检查点。`latest.zip` 用来续训，`selected.zip` 是完整验证选出的策略，也是批次默认导出的版本，`final.zip` 记录训练结束时的权重。有可比的干净圈速时还会保存单车计时用的 `time_trial.zip`。检查点先写临时文件再替换。PPO 中断后从最近落盘的更新恢复策略、优化器、随机状态和各环境采样器，在新的物理回合继续。日志中晚于检查点的更新可能需要重跑。[保存与恢复](../peak_racing/checkpoints.py) · [训练循环](../peak_racing/train.py)

导出器把策略的动作网络写成 `policy.onnx`，与模型说明、观测定义、验证摘要和参考样本一起打包。它用 ONNX Runtime 核对单样本及批量推理后发布模型包。游戏选择车手文件夹导入，训练脚本用批次目录续训。具体目录示例见 [README](../README.md#启动训练批次)。[模型导出与校验](../peak_racing/models.py)
