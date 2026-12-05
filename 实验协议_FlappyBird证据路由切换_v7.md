# 实验协议：Flappy Bird 证据路由切换（v7）

> 冻结日期：2026-12-02  
> 实验性质：v6 之后的独立开发实验  
> 结论状态：尚未运行

## 1. 目的

v6 证明“冻结 baseline + 共享 task policy”可以在不损失任务成绩的情况下
精确保留原环境能力；但把局部梯度用于拟合决策目标没有稳定收益。v7 因此
把证据作用位置从“选择局部目标动作”改为“决定何时切换策略头”。

## 2. 独立种子

```text
base seeds       = 20280401-20280403
adaptation seeds = 20280501-20280503
```

## 3. 非平稳流

使用同一个 12-block 流：

```text
blocks 0-3   : baseline
blocks 4-7   : strong_a
blocks 8-11  : baseline
```

每个 block 为 2048 步。证据路由使用上一 block 的证据决定下一 block
使用哪个策略，因此不会读取当前 block 的未来信息。

## 4. 方法

### base_only

始终使用冻结的 base policy，不执行 PPO 更新。

### fixed_shared

使用单个 PPO policy，在每个 block 对当前环境继续更新全部参数。

### isolated_oracle

维护冻结 base policy 和可训练 task policy。使用已知环境阶段直接路由：

```text
baseline blocks -> base policy
strong_a blocks -> task policy
```

task policy 仅在 `strong_a` block 中执行 PPO。

### isolated_decision

与 isolated_oracle 相同，但路由由上一 block 的决策证据决定：

```text
decision_impact >= 0.025 -> task policy
otherwise                -> base policy
```

证据使用当前实际阶段对应的教师规则计算。本实验检验路由与安全隔离，
不等同于未知变化类型的在线检测；在线检测证据由其余 CUSUM/KuaiRand 实验承担。

## 5. 冻结参数

```text
blocks = 12
block steps = 2048
PPO epochs per block = 6
PPO learning rate = 0.0003
PPO entropy coefficient = 0.01
teacher horizon = 12
teacher margin = 0.02
decision evidence threshold = 0.025
snapshot record interval = 16
max snapshots per block = 128
evaluation episodes = 50
```

## 6. 指标

- 最终 `strong_a` 平均 score；
- 最终 baseline 平均 score 与保留率；
- decision routing 的 false alarm、miss、switch count；
- decision 与 oracle 的切换延迟；
- decision 与 fixed 的任务得分差；
- PPO 更新 block 数。

## 7. 冻结开发门槛

只有同时满足以下条件，才允许进入全新 10-seed 确认：

1. fixed 在最终 baseline 上出现实际遗忘，平均保留率低于 `0.90`；
2. isolated_oracle 的 baseline 保留率平均不低于 `0.99`；
3. isolated_decision 的 baseline 保留率平均不低于 `0.99`；
4. isolated_decision 与 isolated_oracle 的 `strong_a` 得分差不超过 `0.10`；
5. isolated_decision 相对 fixed 的 `strong_a` 得分下降不超过 `0.10`；
6. isolated_decision 在第一次真实变化之前的 baseline blocks 0-3 中从不
   切换到 task；
7. isolated_decision 对进入 task 和切回 base 的延迟均不超过 1 block。

## 8. 停止规则

若门槛失败：

- 不调整证据阈值、block 长度、PPO 学习率或路由逻辑；
- 不扩大确认；
- 保留为独立开发结果；
- 继续修改同一机制的其余参数需要新建协议。

## 9. 解释边界

- 证据使用受控阶段对应的教师规则，不是未知环境下的完整在线检测器；
- fixed 和 isolated 的计算预算不同，必须同时报告 PPO block 数；
- 任务策略隔离需要额外模型参数；
- score 是受控开源游戏变体结果，不代表业务收益。
