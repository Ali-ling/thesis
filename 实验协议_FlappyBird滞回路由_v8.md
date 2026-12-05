# 实验协议：Flappy Bird 滞回证据路由（v8）

> 冻结日期：2026-12-02  
> 实验性质：v7 之后的独立开发实验  
> 结论状态：尚未运行

## 1. 目的

v7 中证据路由的进入和退出延迟合格，但一个种子因证据短暂跌破单阈值而
发生 `[5,7,8,9]` 路由抖动。v8 只修改路由状态机：

- 高阈值进入；
- 低阈值退出；
- 最少保持时间；
- task policy 只在真实 `strong_a` block 中更新。

PPO 网络、学习率、block 长度、环境和评价指标保持不变。

## 2. 独立种子

```text
base seeds       = 20280601-20280603
adaptation seeds = 20280701-20280703
```

不复用 v1-v7 的基础或适应种子。

## 3. 非平稳流

```text
blocks 0-3   baseline
blocks 4-7   strong_a
blocks 8-11  baseline
```

每个 block 为 2048 步。

## 4. 方法

- `base_only`：始终使用冻结 base policy；
- `fixed_shared`：单一 PPO policy 持续更新；
- `isolated_oracle`：已知阶段直接切换 base/task policy；
- `isolated_hysteresis`：根据上一 block 证据更新路由状态。

## 5. 冻结路由参数

```text
entry_threshold = 0.025
exit_threshold  = 0.015
minimum_dwell_blocks = 2
```

状态机：

```text
base -> task:
    previous-block decision impact >= entry_threshold

task -> base:
    previous-block decision impact < exit_threshold
    AND task dwell >= minimum_dwell_blocks
```

路由切换在 block 边界执行。task policy 只在当前 actual phase 为
`strong_a` 时执行 PPO；在切换延迟期间不更新 task policy。

## 6. 冻结训练参数

```text
block steps = 2048
PPO epochs per block = 6
PPO learning rate = 0.0003
PPO entropy coefficient = 0.01
teacher horizon = 12
teacher margin = 0.02
snapshot record interval = 16
max snapshots per block = 128
evaluation episodes = 50
```

## 7. 冻结开发门槛

只有同时满足以下条件，才进入全新 10-seed 确认：

1. isolated_hysteresis baseline 保留率平均不低于 `0.99`；
2. isolated_hysteresis 最终 `strong_a` 平均得分不低于 fixed shared；
3. isolated_hysteresis 最终 `strong_a` 得分至少比 base_only 高 `0.10`；
4. blocks 0-3 中 task route 次数为 0；
5. 两次真实变化的进入/退出延迟均不超过 1 block；
6. 每个 seed 的切换次数恰为 2；
7. isolated_oracle baseline 保留率平均不低于 `0.99`。

## 8. 停止规则

若任一门槛失败：

- 不再调整进入阈值、退出阈值、dwell、block 长度或学习率；
- 不扩大确认；
- 保留 v8 为独立开发结果；
- 停止继续用游戏环境冲击算法正向结论，转入论文结果整合。

## 9. 解释边界

- 证据使用受控阶段对应的教师规则；
- 不是未知变化类型的在线检测器；
- isolated 方法的计算和模型存储预算必须单独报告；
- score 不代表业务收益；
- v8 完成后，无论成败都不再在同一机制上继续追加参数版本。
