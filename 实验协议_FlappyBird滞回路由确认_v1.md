# 实验协议：Flappy Bird 滞回证据路由独立确认（v1）

> 冻结日期：2026-12-02  
> 实验性质：v8 三种子开发实验之后的独立确认  
> 结论状态：尚未运行

## 1. 目的

在不改变 v8 方法参数的前提下，使用全新种子确认以下结论：

> 决策证据驱动的滞回路由可以在多个环境版本间稳定切换 base/task policy，
> 保持 baseline 能力，并在固定 PPO 预算下保留变化环境适应能力。

## 2. 确认种子

```text
base seeds       = 20280801-20280810
adaptation seeds = 20280901-20280910
```

不复用 v1-v8 的任何基础或适应种子。

## 3. 冻结实验配置

```text
blocks = 12
block steps = 2048
schedule:
  blocks 0-3   baseline
  blocks 4-7   strong_a
  blocks 8-11  baseline

PPO epochs per block = 6
PPO learning rate = 0.0003
PPO entropy coefficient = 0.01

entry_threshold = 0.025
exit_threshold = 0.015
minimum_dwell_blocks = 2

teacher horizon = 12
teacher margin = 0.02
snapshot record interval = 16
max snapshots per block = 128
evaluation episodes = 50
```

## 4. 对比方法

- `base_only`
- `fixed_shared`
- `isolated_oracle`
- `isolated_hysteresis`

所有方法共享对应种子的 base checkpoint。

## 5. 主要确认指标

1. hysteresis baseline 保留率；
2. hysteresis 最终 `strong_a` 得分；
3. hysteresis 与 fixed shared 的配对差；
4. hysteresis 与 base only 的配对差；
5. hysteresis 与 isolated oracle 的配对差；
6. 路由切换位置、进入/退出延迟；
7. 变化前误切换到 task 的种子数；
8. 每 seed switch count。

## 6. 冻结确认门槛

以下条件必须全部满足：

1. hysteresis baseline 保留率平均值不低于 `0.99`；
2. hysteresis 相对 base only 的最终 `strong_a` 平均提升至少 `0.10`；
3. hysteresis 相对 fixed shared 的平均得分下降不超过 `0.05`；
4. 至少 `8/10` 个种子的 hysteresis 得分高于 base only；
5. 至少 `8/10` 个种子的 hysteresis 得分不低于 fixed shared；
6. 所有种子在 blocks 0-3 中没有 task route；
7. 至少 `9/10` 个种子的首次 task switch 位于 block 5；
8. 至少 `9/10` 个种子的切回 base 位于 block 9；
9. 至少 `9/10` 个种子恰好切换 2 次。

## 7. 停止规则

若确认失败：

- 不调整阈值、dwell、block 长度、学习率或种子；
- 不把 v8 的三种子开发结果提升为主确认结论；
- 保留为游戏环境中的边界结果。

若确认通过：

- 只报告确认结果；
- 不继续在同一机制上追加版本；
- 将该结果作为论文正文中的补充算法验证，并明确它不是未知变化类型的
  完整在线部署。

## 8. 解释边界

- 证据使用受控阶段对应的教师规则；
- 这不是未知变化检测器在真实平台上的部署；
- base/task policy 隔离需要额外模型参数；
- game score 不代表业务收益。
