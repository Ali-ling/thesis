# decision_hold 开发实验协议 v1

> 冻结日期：2026-11-26  
> 状态：开发实验，不属于确认性结果  
> 目的：检验“低影响证据时暂停 PPO 更新”是否比只降低优化轮数更有效

## 1. 研究问题

现有 `decision` 方法在低影响证据下仍执行 3 个 PPO epoch，在不确定证据下
执行 6 个 epoch，在高影响证据下执行 9 个 epoch。正式实验显示它可以减少
无效加强更新，但没有提高最终策略价值。

本实验新增：

```text
decision_hold:
  low       -> 0 PPO epochs
  uncertain -> 6 PPO epochs
  high      -> 9 PPO epochs
```

所有 rollout 仍完整进入监测缓冲区。暂停更新不等于减少环境采样，也不等于
删除监测数据。

## 2. 固定的实验设置

沿用 `实验协议_v3.md` 的环境、PPO、窗口和统计参数：

```text
pretrain_timesteps = 12000
online_timesteps = 16000
change_step = 2000
monitor_window = 1500
monitor_interval = 256
monitor_min_visits = 2
bootstrap_samples = 200
base_epochs = 3
standard_epochs = 6
strong_epochs = 9
```

开发种子：

```text
20271601–20271610
```

这些种子没有参与过历史实验，只用于开发阶段。

场景：

```text
stable
reward_shift
transition_shift
global_flip
local_flip
gradual_flip
```

方法：

```text
fixed
periodic
drift
decision
decision_hold
```

## 3. 评价指标

- 最终精确策略价值；
- 变化后的最低策略价值；
- 恢复延迟；
- 高影响触发次数和触发延迟；
- 平均 PPO 更新轮数；
- 暂停更新轮数；
- 稳定和无关变化中的高影响误报；
- 局部翻转中的漏报。

不得只根据最终价值选择一个最有利的种子或场景。

## 4. 开发阶段判定

只有满足以下条件，才把 `decision_hold` 冻结为确认性候选：

1. 在稳定、奖励平移和无关转移变化中保持低误触发；
2. 相比 `decision` 明显减少 PPO 更新轮数；
3. 没有出现普遍性的恢复延迟恶化；
4. 最终价值没有表现出明显、一致的严重退化；
5. 全局和渐变翻转仍保留高影响触发能力。

开发结果即使正向，也不能直接作为论文最终确认性证据。

## 5. 独立确认阶段

只有开发阶段通过后，才使用新种子：

```text
20271701–20271730
```

进行确认实验。确认阶段冻结代码、窗口、阈值和评价标准，不再修改。
