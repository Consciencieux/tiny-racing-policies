# 开发约定

开始修改前，先读[训练架构](docs/ARCHITECTURE.md)，了解车手如何采样、训练和选模，再用[仓库结构](docs/STRUCTURE.md)定位相关源码和运行产物。安装、启动、续训和模型导入见 [README](README.md)。调整 `experiment.toml` 时查[配置参考](docs/CONFIG.md)，确认参数的含义和取值约束。

## 开发与训练数据

- 本仓库在 `main` 开发。训练模拟器从固定的 Peak Racing 发布提交构建。修改训练场景或上游补丁时改 `simulator/` 中的源文件，再用 `prepare --output` 构建到新目录。
- 正式训练按用户指定的批次启动或停止。开发验证使用单元测试或模拟器检查，保留正在运行的批次、已有检查点和已导出的模型。
- 调整批次调度、续训或导出时，沿用已有批次保存的配置和检查点，跳过已经完成且成功导出的车手。
- 更新依赖后，从 `uv.lock` 重新导出 `requirements.txt`，保留文件开头的 `--extra-index-url`，使 Windows 的 pip 安装也能找到 CUDA 版 PyTorch。

## 驾驶与训练

- 策略输出玩家的转向和踏板输入，由游戏的玩家输入映射驱动车辆。键盘保留按住、松开和回正的行为，手柄保留连续轴。专家示范记录同设备的输入请求。
- 数值与纯视觉共用课程、奖励和配速标准。纯视觉策略只接收游戏画面。按观测方式和输入设备区分示范、权重及导出包。
- 用训练赛道采样和安排慢弯专项，用验证赛道确认配速并选模，终测赛道留给最终评价。示范按完整回合划分训练集和留出集。
- 批次进度和日志由主进程统一显示。采集、训练或验证新增进度时，通过现有的 `console.progress`、`console.status` 或 `console.log` 上报。
- 重构时删除已被替代的分支和重复测试，优先保留能验证用户操作结果的用例。

## 验证

| 改动范围 | 对应检查 |
| --- | --- |
| Python 训练、调度、面板和导出 | `uv run python -m unittest discover -s tests` |
| Godot 桥接、玩家输入或数值观测 | 在已构建的训练工程上运行 `uv run python -m peak_racing start --check --observation state --input-mode both` |
| 追尾画面或视觉帧堆叠 | 在已构建的训练工程上运行 `uv run python -m peak_racing check --observation vision` |
| 已导出的 ONNX 模型包 | 用 `verify-export --model` 检查包内参考样本，命令示例见 [README](README.md#评价与导出) |

检查新构建的模拟器时，给检查命令加上 `--project` 指向新目录。优先用现有测试验证可观察的行为，新增用例针对现有测试覆盖不到的回归。

## 文档同步

代码或配置有变时，在同一次改动中更新受影响的文档，核对相关命令、示例和链接。每项事实在负责该主题的文档中维护。开发约定和验证命令维护在本文件，新增或完成的工程待办记入 [TODO.md](TODO.md)。
