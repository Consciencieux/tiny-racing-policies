# 配置参考

新训练默认读取 [experiment.toml](../experiment.toml)，也可以用 `--config` 指定另一份配置。续训沿用批次保存的配置。

## 批次与采样

| 键 | 含义 |
| --- | --- |
| `input_mode` | 新批次默认的输入设备，`gamepad` 或 `keyboard`。面板和 `--input-mode` 会覆盖它 |
| `env_seed` | 环境随机数种子的基数。与训练种子、环境序号一起决定每个环境的场景 |
| `envs` | 每种观测的采样环境数，可写 `{ state = 8, vision = 4 }` 或一个整数。`rollout` 必须能被它整除 |
| `sampling_env_budget` | 同一批次所有车手共用的采样环境上限。并行车手平分这份预算 |
| `rollout` | 每次 PPO 更新采集的学习者决策步。`rollout` 必须能被 `envs` 和 `ppo.batch_size` 整除 |
| `updates` | 三个课程阶段的结束更新号，均为正整数且严格递增。最终预算为最后一个更新号乘以 `rollout` |
| `pilot_updates` | 试训的三个边界，规则同上 |
| `branch_updates` | 历史对手分支在预算终点之后追加的更新数 |

## 验证

| 键 | 含义 |
| --- | --- |
| `straight_validation` | 是否启用六项直道检查。关闭后配速门槛只看圈速和完圈率 |
| `validation_interval` | PPO 每隔多少次更新检查一次 |
| `validation_workers` | 并行运行的验证环境数 |
| `validation_block_size` | 每个 Godot 世界连续回放的场景数。增大此值可减少重建世界的次数 |
| `ppo_full_every` | 每多少个验证间隔做一次完整验证，其余为快检 |
| `bc_full_every` | M0 每多少轮做一次完整验证 |
| `validation_episodes` | 完整验证的回合数 |
| `validation_seed` | 验证场景的种子 |
| `test_seed` | 终测场景的种子 |

## M2 与视觉策略

| 键 | 含义 |
| --- | --- |
| `adaptive_m2` | 允许 M2 在已选 M0 和第零次完整验证都通过基础驾驶时提前进入提速课程 |
| `vision_shared_encoder` | 纯视觉策略和价值网络共用卷积编码器 |
| `stop_clean_pass_rate` | 可选。大于 0 且不超过 1 时，M2 连续两次完整验证达到配速和干净超车率就提前结束。需要配置 `pace_gate`，批次中的对照车手不生效 |

## 配速门槛

以下键写在 `[pace_gate]` 表内。

| 键 | 含义 |
| --- | --- |
| `min_launch_ratio` | 起步前三秒合法进度相对教师的下限，大于 0 且不超过 1 |
| `max_lap_ratio` | 静止起步整圈的配对圈时相对教师的上限，不小于 1 |
| `max_flying_ratio` | 飞驰圈的配对圈时上限，不小于 1。存在此键才启用飞驰圈 |
| `min_clean_lap_fraction` | 每个赛道任务组的干净完圈比例下限，大于 0 且不超过 1 |

配置 `pace_gate` 且含 `max_flying_ratio` 时，`mix.basic`、`mix.speed` 和 `mix.demos` 只能包含 `solo`、`flying`、`corner` 和 `recovery`。

## 训练与学习率

| 键 | 含义 |
| --- | --- |
| `save_interval` | 每多少次更新保存一次可恢复检查点。阶段末和验证选中的检查点另存 |
| `lr_start`、`lr_end` | PPO 学习率的起止值，在全部更新上线性下降 |
| `branch_lr_end` | 历史对手分支追加训练的学习率终值 |
| `bc_epochs`、`bc_patience` | 行为克隆的最大轮数，以及连续多少轮无改善后提前结束 |
| `bc_launch_fraction` | 行为克隆训练样本中静止起步前三秒的抽样比例，大于等于 0 且小于 1 |
| `bc_batch`、`bc_lr` | 行为克隆的小批量与学习率 |

## 示范采集

| 键 | 含义 |
| --- | --- |
| `demo_steps` | 示范采集的目标决策帧数。最后一个回合会完整写出，实际帧数可能略多 |
| `pilot_demo_steps` | 试训批次的示范目标帧数 |
| `demo_seed` | 示范场景的选择种子，以及按回合划分训练集和留出集的随机源 |

## PPO

以下键写在 `[ppo]` 表内。

| 键 | 含义 |
| --- | --- |
| `batch_size` | 每次优化的小批量大小 |
| `n_epochs` | 每批 rollout 的优化遍数 |
| `gamma`、`gae_lambda` | 折扣因子与广义优势估计的平滑系数 |
| `clip_range` | 策略比率的裁剪范围 |
| `ent_coef` | 熵奖励系数 |
| `vf_coef` | 价值损失的权重 |
| `max_grad_norm` | 梯度裁剪的范数上限 |
| `target_kl` | 近似 KL 超过此值时提前结束本轮优化 |

## 课程配比

课程按学习者实际采到的决策帧分配比例，不按回合数。每组比例之和必须为 1，键取自 `solo`、`flying`、`corner`、`recovery`、`duel`、`four`、`eight`、`start_obstacle`。

| 组 | 用途 |
| --- | --- |
| `mix.basic` | 基础驾驶阶段 |
| `mix.speed` | 单车提速阶段，含静止起步整圈、飞驰圈和慢弯 |
| `mix.traffic` | 交通阶段，含一对一和四车 |
| `mix.branch` | 历史对手与固定对手分支追加训练 |
| `mix.demos` | 示范采集的场景构成 |

`duel` 展开为四种一对一任务：直道超车、弯道超车、应当跟随和并排入弯。`start_obstacle` 包含发车和停驶车绕行。

## 陪练风格

`[styles]` 的每个条目是 `[目标速度比例, 跟车裕度, 横向响应速率]`。`normal` 是主基线，另外两个风格只用于陪练池。
